"""Throwaway feasibility check for research ticket 02: polygon + fillet loop generator with a Fork.

Builds two toycar Routes (lines + arcs) per seed, runs the proposed validity checks, reports the
acceptance rate, timing and stats, and writes a 64x64 contact sheet. Not project code.
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np

from toycar.track import Route

WORLD = 40.0
REACH = 2.8  # road half-width + kerb
MARGIN = 0.7  # kerb edge to frame edge
R_MIN_GEN = 4.5
D_SEP = 8.0  # min centerline distance between non-adjacent road parts
ISLAND_MIN = 4.4  # min off-road width of the Island at the apex


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def fork_geom(c: float, b: float) -> tuple[float, float]:
    alpha = 2.0 * math.atan(2.0 * b / c)
    rho = c / (4.0 * math.sin(alpha))
    return alpha, rho


class Reject(Exception):
    pass


def generate(seed: int, cfg: dict) -> dict:
    rng = np.random.default_rng(seed)
    K = int(rng.integers(cfg["K"][0], cfg["K"][1] + 1))
    phi0 = rng.uniform(0, 2 * math.pi)
    ang = np.sort(phi0 + 2 * math.pi * (np.arange(K) + rng.uniform(-0.3, 0.3, K)) / K)
    rad = rng.uniform(*cfg["r"], K)
    P = np.stack([20 + rad * np.cos(ang), 20 + rad * np.sin(ang)], axis=1)
    E = np.roll(P, -1, axis=0) - P  # edge i: P_i -> P_{i+1}
    elen = np.hypot(E[:, 0], E[:, 1])
    head = np.arctan2(E[:, 1], E[:, 0])
    # deflection at vertex i (between edge i-1 and edge i); + = right turn (cw on screen, y down)
    defl = np.array([wrap(head[i] - head[i - 1]) for i in range(K)])
    if abs(defl.sum() - 2 * math.pi) > 1e-6:
        raise Reject("turning")
    if np.any(np.abs(defl) > math.radians(cfg["max_defl_deg"])):
        raise Reject("defl")
    R = rng.uniform(*cfg["R"], K)
    T = R * np.tan(np.abs(defl) / 2)
    straight = elen - T - np.roll(T, -1)  # straight left on edge i
    if np.any(straight < cfg["min_straight"]):
        raise Reject("fillet")
    # Fork on the edge with the longest straight
    f = int(np.argmax(straight))
    c = rng.uniform(*cfg["c"])
    b = rng.uniform(*cfg["b"])
    alpha, rho = fork_geom(c, b)
    if rho < R_MIN_GEN:
        raise Reject("fork_radius")
    lead_total = straight[f] - c
    if lead_total < cfg["min_lead"] * 2:
        raise Reject("fork_fit")
    lead_before = rng.uniform(cfg["min_lead"], lead_total - cfg["min_lead"])
    lead_after = lead_total - lead_before
    # start pose = the Fork
    t0 = T[f] + lead_before
    start = (P[f, 0] + t0 * math.cos(head[f]), P[f, 1] + t0 * math.sin(head[f]), head[f])
    tail: list[tuple] = []
    if lead_after > 1e-9:
        tail.append(("line", lead_after))
    for j in range(1, K + 1):
        i = (f + j) % K  # vertex i joins edge i-1 -> edge i
        tail.append(("arc", R[i], float(defl[i])))
        if i == f:
            if lead_before > 1e-9:
                tail.append(("line", lead_before))
        elif straight[i] > 1e-9:
            tail.append(("line", float(straight[i])))
    outer = Route("outer", start, [("arc", rho, -alpha), ("arc", rho, 2 * alpha), ("arc", rho, -alpha), *tail])
    inner = Route("inner", start, [("arc", rho, alpha), ("arc", rho, -2 * alpha), ("arc", rho, alpha), *tail])
    return dict(outer=outer, inner=inner, K=K, R=R, defl=defl, c=c, b=b, rho=rho, alpha=alpha,
                merge=4 * rho * alpha, length=outer.length_m)


def sample(route: Route, ds: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    s = np.arange(0.0, route.length_m, ds)
    xy = np.array([route.pose_at(float(si))[:2] for si in s])
    return s, xy


def check(tr: dict, cfg: dict) -> None:
    island = 2 * tr["b"] - 2 * REACH
    if island < ISLAND_MIN:
        raise Reject("island")
    if not (cfg["L"][0] <= tr["length"] <= cfg["L"][1]):
        raise Reject("length")
    lo, hi = REACH + MARGIN, WORLD - REACH - MARGIN
    s_gap = math.pi * D_SEP / 2
    for name in ("outer", "inner"):
        s, xy = sample(tr[name])
        if xy.min() < lo or xy.max() > hi:
            raise Reject("bounds")
        d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
        L = tr[name].length_m
        sep = np.abs(s[:, None] - s[None, :])
        sep = np.minimum(sep, L - sep)
        if np.any(d[sep >= s_gap] < D_SEP):
            raise Reject("clearance")


CFG = dict(K=(4, 7), r=(9.0, 17.0), R=(4.5, 10.0), max_defl_deg=150.0, min_straight=0.0, c=(16.0, 22.0),
           b=(5.0, 7.0), min_lead=1.0, L=(60.0, 140.0))


def raster(tr: dict, n: int = 256, out: int = 64) -> np.ndarray:
    cc = (np.arange(n) + 0.5) * WORLD / n
    px, py = np.meshgrid(cc, cc)
    d = np.minimum(tr["outer"].distance_grid(px, py), tr["inner"].distance_grid(px, py))
    lab = np.zeros((n, n), dtype=np.int8)
    lab[d < REACH] = 1
    lab[d < 2.5] = 2
    pal = np.array([(46, 110, 52), (200, 200, 200), (70, 70, 76)], dtype=np.float64)
    img = pal[lab].reshape(out, n // out, out, n // out, 3).mean(axis=(1, 3))
    return np.round(img).astype(np.uint8)


def main(n_seeds: int = 1000) -> None:
    rej: dict[str, int] = {}
    ok: list[dict] = []
    t_all = time.perf_counter()
    seed = 0
    while len(ok) < n_seeds:
        try:
            tr = generate(seed, CFG)
            check(tr, CFG)
            tr["seed"] = seed
            ok.append(tr)
        except Reject as e:
            rej[str(e)] = rej.get(str(e), 0) + 1
        except AssertionError:
            rej["closure"] = rej.get("closure", 0) + 1
        seed += 1
    dt = time.perf_counter() - t_all
    print(f"accepted {len(ok)} of {seed} draws ({len(ok) / seed:.1%}); {dt / len(ok) * 1e3:.1f} ms per accepted Track")
    print("rejections:", dict(sorted(rej.items(), key=lambda kv: -kv[1])))
    L = np.array([t["length"] for t in ok])
    rmin = np.array([min(t["R"].min(), t["rho"]) for t in ok])
    nleft = np.array([(t["defl"] < 0).sum() for t in ok])
    Ks = np.array([t["K"] for t in ok])
    print(f"route length m: p5 {np.percentile(L, 5):.1f} median {np.median(L):.1f} p95 {np.percentile(L, 95):.1f}")
    print(f"min radius m: p5 {np.percentile(rmin, 5):.2f} median {np.median(rmin):.2f}")
    print(f"tracks with >=1 left-hand (concave) corner: {(nleft > 0).mean():.1%}")
    print("K distribution:", {k: int((Ks == k).sum()) for k in range(4, 8)})
    rho = np.array([t["rho"] for t in ok])
    print(f"fork rho m: min {rho.min():.2f} median {np.median(rho):.2f}; island m: min {min(2*t['b']-5.6 for t in ok):.2f}")
    # contact sheet 10x6 of 64x64
    import pygame

    cols, rows = 10, 6
    sheet = np.full((rows * 66, cols * 66, 3), 255, dtype=np.uint8)
    for k in range(cols * rows):
        img = raster(ok[k])
        r, c = divmod(k, cols)
        sheet[r * 66 + 1 : r * 66 + 65, c * 66 + 1 : c * 66 + 65] = img
    big = np.kron(sheet, np.ones((3, 3, 1), dtype=np.uint8))
    surf = pygame.surfarray.make_surface(big.transpose(1, 0, 2))
    pygame.image.save(surf, sys.argv[2] if len(sys.argv) > 2 else "sheet.png")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
