"""World v2 ticket 04: a Look sampler and renderer (throwaway prototype).

    uv run python .scratch/world-v2/prototypes/04-appearance/looks.py [--n 48] [--out sheet.png]

Starts from research 02 Deliverable 2: colours sampled wide in HSV with ΔE76 contrast rules, per-episode lighting
(brightness, white balance, linear gradient), static grass / road texture, visual-only car shape. Renders the
random Tracks of ticket 03 at 64 × 64 (4× supersampled) and writes a contact sheet of sampled Looks plus the
proposed held-out Look Probes. Measures the contrast-rule rejection rate and the render cost.
"""

from __future__ import annotations

import argparse
import colorsys
import math
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "03-track-family"))
sys.path.insert(0, str(HERE.parent / "02-track-gen"))
import family as FAM  # noqa: E402
import polyfillet as P  # noqa: E402

WORLD, RES, SS = 40.0, 64, 4
N = RES * SS
CAR_L, CAR_W = 4.4, 2.5
HW, KERB = 2.5, 0.3
RGB = tuple[float, float, float]


# -- colour helpers ---------------------------------------------------------------------------------------------
def hsv(h: float, s: float, v: float) -> RGB:
    return tuple(255.0 * c for c in colorsys.hsv_to_rgb((h % 360) / 360, s, v))


def lab(rgb) -> np.ndarray:
    c = np.asarray(rgb, float) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = M @ c / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def dE(a, b) -> float:
    return float(np.linalg.norm(lab(a) - lab(b)))


# -- the Look ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Look:
    grass: RGB
    road: RGB
    kerb: RGB
    body: RGB
    nose: RGB
    grass_tex: str = "flat"          # flat | noise | gradient | checker
    grass_tex_amp: float = 0.0       # levels (noise) or second colour (gradient / checker)
    grass_tex_scale_m: float = 4.0
    grass2: RGB | None = None
    road_tex: str = "flat"           # flat | fine
    road_tex_amp: float = 0.0
    brightness: float = 1.0
    wb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    grad_levels: float = 0.0
    grad_dir: float = 0.0
    car_len: float = 1.0             # drawn length / physical length
    car_wid: float = 1.0
    nose_frac: float = 0.35
    nose_shape: str = "rect"         # rect | wedge
    decor: tuple = ()                # ((x, y, r, rgb), ...)
    probe: str | None = None
    seed: int = 0


GRASS_HOLD = (270.0, 330.0)   # held-out grass hue wedge
BODY_HOLD = (165.0, 205.0)    # held-out body hue wedge
DE_GR, DE_CAR, DE_NB = 20.0, 25.0, 30.0


def lit(c, brightness: float, wb) -> RGB:
    """A colour after the Look's global lighting (brightness × white balance; the gradient is ignored)."""
    return tuple(float(np.clip(v * brightness * w, 0, 255)) for v, w in zip(c, wb))


def contrast_ok(grass, road, body, nose, brightness=1.0, wb=(1.0, 1.0, 1.0)) -> bool:
    """Decided contrast rules (ticket 04 Q2), on the lit colours."""
    g, r, b, n = (lit(c, brightness, wb) for c in (grass, road, body, nose))
    return (dE(g, r) >= DE_GR and min(dE(b, r), dE(b, g)) >= DE_CAR and min(dE(n, r), dE(n, g)) >= DE_CAR
            and dE(n, b) >= DE_NB)


def _hue_outside(rng, wedge) -> float:
    lo, hi = wedge
    h = rng.uniform(0, 360 - (hi - lo))
    return h if h < lo else h + (hi - lo)


def sample_look(seed: int, stats: dict | None = None) -> Look:
    rng = np.random.default_rng([seed, 4])
    tries = 0
    while True:
        tries += 1
        grass = hsv(_hue_outside(rng, GRASS_HOLD), rng.uniform(0.15, 0.8), rng.uniform(0.2, 0.75))
        road = hsv(rng.uniform(0, 360), rng.uniform(0, 0.25), rng.uniform(0.12, 0.75))
        kerb = road if rng.random() < 0.15 else hsv(rng.uniform(0, 360), rng.uniform(0, 1), rng.uniform(0.3, 1))
        body = hsv(_hue_outside(rng, BODY_HOLD), rng.uniform(0.5, 1), rng.uniform(0.45, 1))
        nose = hsv(rng.uniform(0, 360), rng.uniform(0.3, 1), rng.uniform(0.3, 1))
        brightness, wb = rng.uniform(0.8, 1.2), tuple(rng.uniform(0.93, 1.07, 3))
        if contrast_ok(grass, road, body, nose, brightness, wb):
            break
    if stats is not None:
        stats.setdefault("tries", []).append(tries)
    u = rng.random()
    gt = "flat" if u < 0.5 else ("noise" if u < 0.85 else "gradient")
    g2 = None
    if gt == "gradient":
        h, s, v = colorsys.rgb_to_hsv(*(c / 255 for c in grass))
        g2 = hsv(h * 360 + rng.uniform(-30, 30), np.clip(s + rng.uniform(-0.2, 0.2), 0.1, 0.9),
                 np.clip(v + rng.uniform(-0.15, 0.15), 0.15, 0.8))
    rt = "flat" if rng.random() < 0.7 else "fine"
    return Look(
        grass, road, kerb, body, nose,
        grass_tex=gt, grass_tex_amp=rng.uniform(4, 12), grass_tex_scale_m=rng.uniform(2, 6), grass2=g2,
        road_tex=rt, road_tex_amp=rng.uniform(2, 6),
        brightness=brightness, wb=wb,
        grad_levels=rng.uniform(0, 15), grad_dir=rng.uniform(0, 2 * math.pi),
        car_len=rng.uniform(0.9, 1.1), car_wid=rng.uniform(0.9, 1.1), nose_frac=rng.uniform(0.25, 0.45),
        seed=seed,
    )


# -- rendering --------------------------------------------------------------------------------------------------
_C = (np.arange(N) + 0.5) * WORLD / N
_PX, _PY = np.meshgrid(_C, _C)


def labels_for(routes) -> np.ndarray:
    d = np.minimum(routes[0].distance_grid(_PX, _PY), routes[1].distance_grid(_PX, _PY))
    lab_ = np.zeros((N, N), np.int8)
    lab_[d < HW + KERB] = 1
    lab_[d < HW] = 2
    return lab_


def _value_noise(rng, scale_m: float) -> np.ndarray:
    g = max(2, int(round(WORLD / scale_m)) + 2)
    coarse = rng.uniform(-1, 1, (g, g))
    t = _C / WORLD * (g - 1)
    i = np.clip(t.astype(int), 0, g - 2)
    f = t - i
    f = f * f * (3 - 2 * f)
    row = coarse[i] * (1 - f)[:, None] + coarse[i + 1] * f[:, None]          # (N, g)
    return row[:, i] * (1 - f)[None, :] + row[:, i + 1] * f[None, :]           # (N, N)


def background(lab_: np.ndarray, lk: Look) -> np.ndarray:
    """Sub-pixel background (N, N, 3) float, before lighting."""
    rng = np.random.default_rng([lk.seed, 5])
    img = np.empty((N, N, 3))
    grass = np.broadcast_to(np.array(lk.grass), (N, N, 3)).copy()
    if lk.grass_tex == "noise":
        grass += lk.grass_tex_amp * _value_noise(rng, lk.grass_tex_scale_m)[..., None]
    elif lk.grass_tex == "gradient":
        a = rng.uniform(0, 2 * math.pi)
        t = ((_PX - 20) * math.cos(a) + (_PY - 20) * math.sin(a)) / 40 + 0.5
        t = np.clip(t, 0, 1)[..., None]
        grass = (1 - t) * np.array(lk.grass) + t * np.array(lk.grass2)
    elif lk.grass_tex == "checker":
        sq = ((_PX // lk.grass_tex_scale_m + _PY // lk.grass_tex_scale_m) % 2).astype(bool)
        grass[sq] = lk.grass2
    road = np.broadcast_to(np.array(lk.road), (N, N, 3)).copy()
    if lk.road_tex == "fine":
        road += lk.road_tex_amp * rng.uniform(-1, 1, (N // 2, N // 2)).repeat(2, 0).repeat(2, 1)[..., None]
    img[:] = grass
    img[lab_ == 1] = lk.kerb
    img[lab_ == 2] = road[lab_ == 2]
    for (x, y, r, c) in lk.decor:
        img[(_PX - x) ** 2 + (_PY - y) ** 2 < r * r] = c
    return img


def draw_car(sub: np.ndarray, pose, lk: Look) -> None:
    x, y, th = pose
    L, W = CAR_L * lk.car_len, CAR_W * lk.car_wid
    fx, fy = math.cos(th), math.sin(th)
    dx, dy = _PX - x, _PY - y
    fwd = dx * fx + dy * fy
    lat = -dx * fy + dy * fx
    car = (np.abs(fwd) < L / 2) & (np.abs(lat) < W / 2)
    nl = lk.nose_frac * L
    nose = car & (fwd > L / 2 - nl)
    if lk.nose_shape == "wedge":
        # triangular nose: full width at the back of the nose, a point at the front
        nose &= np.abs(lat) < (W / 2) * (L / 2 - fwd) / nl
        car &= (fwd < L / 2 - nl) | nose
    sub[car] = lk.body
    sub[nose] = lk.nose


def light(img: np.ndarray, lk: Look) -> np.ndarray:
    n = img.shape[0]
    c = (np.arange(n) + 0.5) / n - 0.5
    gx, gy = np.meshgrid(c, c)
    g = lk.grad_levels * 2 * (gx * math.cos(lk.grad_dir) + gy * math.sin(lk.grad_dir))
    out = img * lk.brightness * np.array(lk.wb) + g[..., None]
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def render(bg_sub: np.ndarray, pose, lk: Look) -> np.ndarray:
    sub = bg_sub.copy()
    draw_car(sub, pose, lk)
    down = sub.reshape(RES, SS, RES, SS, 3).mean(axis=(1, 3))
    return light(down, lk)


# -- held-out Look Probes ---------------------------------------------------------------------------------------
def _decor(rng, lk: Look, routes) -> tuple:
    out = []
    while len(out) < rng.integers(1, 5):
        x, y, r = rng.uniform(2, 38), rng.uniform(2, 38), rng.uniform(1.0, 2.0)
        if min(rt.distance_grid(np.array([x]), np.array([y]))[0] for rt in routes) < HW + KERB + r + 0.3:
            continue
        c = hsv(rng.uniform(0, 360), rng.uniform(0.3, 1), rng.uniform(0.3, 1))
        if min(dE(c, lk.body), dE(c, lk.nose)) < 25:
            continue
        out.append((x, y, r, c))
    return tuple(out)


def _ok(lk: Look) -> bool:
    return contrast_ok(lk.grass, lk.road, lk.body, lk.nose, lk.brightness, lk.wb)


def probe(name: str, lk: Look, routes) -> Look:
    """Apply one held-out Look Probe. The Probe's knob is redrawn inside its held-out range; if the contrast rules
    then fail, the knob is redrawn again, and after 50 tries the other colours of the Look are redrawn too."""
    rng = np.random.default_rng([lk.seed, 77])
    colour_probes = {
        "cyan_car": lambda b: replace(b, body=hsv(rng.uniform(*BODY_HOLD), rng.uniform(0.5, 1), rng.uniform(0.45, 1))),
        "magenta_grass": lambda b: replace(b, grass=hsv(rng.uniform(*GRASS_HOLD), rng.uniform(0.15, 0.8),
                                                        rng.uniform(0.2, 0.75)), grass_tex="flat"),
        "white_road": lambda b: replace(b, road=hsv(rng.uniform(0, 360), rng.uniform(0, 0.1), rng.uniform(0.82, 0.95))),
    }
    if name in colour_probes:
        base = lk
        for k in range(10_000):
            if k and k % 50 == 0:
                base = replace(sample_look(int(rng.integers(1 << 30))), seed=lk.seed)
            out = colour_probes[name](base)
            if _ok(out):
                return replace(out, probe=name)
        raise RuntimeError(name)
    return replace(_probe_other(name, lk, routes, rng), probe=name)


def _probe_other(name: str, lk: Look, routes, rng) -> Look:
    if name == "checker_grass":
        h, s, v = colorsys.rgb_to_hsv(*(c / 255 for c in lk.grass))
        return replace(lk, grass_tex="checker", grass_tex_scale_m=2.0, grass2=hsv(h * 360 + 20, s, min(0.8, v + 0.2)))
    if name == "dim":
        return replace(lk, brightness=0.6)
    if name == "bright":
        return replace(lk, brightness=1.4)
    if name == "wedge_nose":
        return replace(lk, nose_shape="wedge", nose_frac=0.45)
    if name == "decor":
        return replace(lk, decor=_decor(rng, lk, routes))
    raise ValueError(name)


PROBES = ["cyan_car", "magenta_grass", "white_road", "checker_grass", "dim", "bright", "wedge_nose", "decor"]


def held_out_look(seed: int, routes) -> Look:
    """Held-out-Look set (ticket 04 Q5): a training Look plus one Probe, uniform over PROBES, chosen by the seed."""
    lk = sample_look(seed)
    return probe(PROBES[int(np.random.default_rng([seed, 78]).integers(len(PROBES)))], lk, routes)

# v1 colour Probes, now meant to be in-distribution
V1 = {"brown_grass": dict(grass=(120, 100, 50)), "light_road": dict(road=(140, 140, 145)),
      "blue_car": dict(body=(40, 80, 220)), "no_kerb": "kerb=road"}
V1_DEFAULT = dict(grass=(46, 110, 52), road=(70, 70, 76), kerb=(200, 200, 200), body=(220, 40, 40), nose=(255, 235, 60))


def in_training_range(lk: Look) -> dict:
    """Is each colour inside the training sampler's box and contrast rules?"""
    def box(rgb, hr, sr, vr, hold=None):
        h, s, v = colorsys.rgb_to_hsv(*(c / 255 for c in rgb))
        h *= 360
        ok = sr[0] <= s <= sr[1] and vr[0] <= v <= vr[1]
        if hold:
            ok &= not (hold[0] <= h <= hold[1])
        return ok
    return {
        "grass": box(lk.grass, None, (0.15, 0.8), (0.2, 0.75), GRASS_HOLD),
        "road": box(lk.road, None, (0, 0.25), (0.12, 0.75)),
        "body": box(lk.body, None, (0.5, 1), (0.45, 1), BODY_HOLD),
        "nose": box(lk.nose, None, (0.3, 1), (0.3, 1)),
        "contrast rules": contrast_ok(lk.grass, lk.road, lk.body, lk.nose),
    }


# -- contact sheet ----------------------------------------------------------------------------------------------
def tracks(n: int, start: int = 0):
    out, seed = [], start
    while len(out) < n:
        seed += 1
        try:
            spec, _ = FAM.track_spec(seed)
        except (P.Reject, AssertionError):
            continue
        out.append(FAM.build(spec))
    return out


def car_pose(routes, rng):
    rt = routes[rng.integers(2)]
    s = rng.uniform(0, rt.length_m)
    return rt.pose_at(float(s))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--out", default=str(HERE / "out" / "sheet.png"))
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Path(args.out).parent.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    trs = tracks(args.n + 4, start=10_000)
    print(f"{len(trs)} Tracks in {time.perf_counter() - t0:.1f} s")

    stats: dict = {}
    t0 = time.perf_counter()
    looks = [sample_look(1000 + i, stats) for i in range(2000)]
    tries = np.array(stats["tries"])
    print(f"2000 Looks in {time.perf_counter() - t0:.2f} s; draws per Look mean {tries.mean():.1f}, p95 {np.percentile(tries, 95):.0f}")
    print("grass tex", {k: sum(l.grass_tex == k for l in looks) for k in ("flat", "noise", "gradient")},
          "kerb=road", sum(l.kerb == l.road for l in looks))

    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    bgs = [background(labels_for(r), lk) for r, lk in zip(trs, looks)]
    tb = (time.perf_counter() - t0) / len(bgs)
    t0 = time.perf_counter()
    for _ in range(200):
        render(bgs[0], car_pose(trs[0], rng), looks[0])
    tr = (time.perf_counter() - t0) / 200
    print(f"background (labels + texture) {tb * 1e3:.1f} ms per episode; Frame {tr * 1e3:.2f} ms (naive full-grid car)")

    # v1 Probes: inside the training range?
    for name, ch in V1.items():
        base = dict(V1_DEFAULT)
        if ch == "kerb=road":
            base["kerb"] = base["road"]
        else:
            base.update(ch)
        lk = Look(**base)
        print(f"v1 {name:12s}", {k: v for k, v in in_training_range(lk).items() if not v} or "all inside")
    print("v1 default  ", {k: v for k, v in in_training_range(Look(**V1_DEFAULT)).items() if not v} or "all inside")

    # sampled sheet
    cols = 8
    rows = math.ceil(args.n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2.15))
    for k, ax in enumerate(axes.flat):
        ax.axis("off")
        if k >= args.n:
            continue
        lk = looks[k]
        img = render(bgs[k], car_pose(trs[k], rng), lk)
        ax.imshow(img, interpolation="nearest")
        ax.set_title(f"{lk.grass_tex[:5]}/{lk.road_tex[:4]} b{lk.brightness:.2f}", fontsize=7)
    fig.suptitle("Sampled Looks on random Tracks (64 × 64 Frames, decided ranges)", fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print("wrote", args.out)

    # probes sheet: each probe applied to 3 base looks, with the same pose
    fig, axes = plt.subplots(3, len(PROBES) + 1, figsize=((len(PROBES) + 1) * 1.9, 3 * 2.1))
    for r in range(3):
        k = args.n + r
        routes, base = trs[k], looks[k]
        pose = car_pose(routes, rng)
        for c, name in enumerate(["(base)"] + PROBES):
            lk = base if name == "(base)" else probe(name, base, routes)
            bg = bgs[k] if name in ("(base)", "cyan_car", "dim", "bright", "long_car", "wedge_nose") else background(labels_for(routes), lk)
            axes[r, c].imshow(render(bg, pose, lk), interpolation="nearest")
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(name, fontsize=8)
    fig.suptitle("Proposed held-out Look Probes (each column = one Probe on the base Look at left)", fontsize=10)
    fig.tight_layout()
    p2 = str(Path(args.out).with_name("probes.png"))
    fig.savefig(p2, dpi=110)
    print("wrote", p2)

    # car close-ups: 16 cars, 4x nearest upscale crops, to judge nose/body readability
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.4))
    for k, ax in enumerate(axes.flat):
        lk = looks[100 + k]
        routes = trs[k % len(trs)]
        pose = car_pose(routes, rng)
        img = render(background(labels_for(routes), lk), pose, lk)
        cx, cy = int(pose[0] / WORLD * RES), int(pose[1] / WORLD * RES)
        y0, x0 = np.clip(cy - 8, 0, RES - 16), np.clip(cx - 8, 0, RES - 16)
        ax.imshow(img[y0:y0 + 16, x0:x0 + 16], interpolation="nearest")
        ax.set_title(f"ΔE n/b {dE(lk.nose, lk.body):.0f}, L{lk.car_len:.2f} nf{lk.nose_frac:.2f}", fontsize=7)
        ax.axis("off")
    fig.suptitle("Car close-ups (16 × 16 px crops of 64 × 64 Frames)", fontsize=10)
    fig.tight_layout()
    p3 = str(Path(args.out).with_name("cars.png"))
    fig.savefig(p3, dpi=110)
    print("wrote", p3)


if __name__ == "__main__":
    main()
