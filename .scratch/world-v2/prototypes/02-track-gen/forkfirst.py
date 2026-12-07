"""Fork-first variant: place the Fork edge, close the polygon on its interior side, fillet, rotate, place."""
from __future__ import annotations
import math, sys, time
import numpy as np
import polyfillet as P
from toycar.track import Route

CFG = dict(K=(4, 7), c=(16.0, 22.0), b=(5.0, 7.0), lead=(1.0, 3.0), R=(4.5, 10.0), max_defl_deg=120.0,
           h=(10.0, 20.0), spread=(0.35, 1.0), L=(60.0, 140.0))

def generate(seed: int, cfg=CFG) -> dict:
    rng = np.random.default_rng(seed)
    b = rng.uniform(*cfg["b"])
    cmin = next(cc for cc in np.arange(10.0, 40.0, 0.05) if P.fork_geom(cc, b)[1] >= P.R_MIN_GEN)
    c = rng.uniform(max(cmin, cfg["c"][0]), max(cmin, cfg["c"][0]) + (cfg["c"][1] - cfg["c"][0]))
    alpha, rho = P.fork_geom(c, b)
    if rho < P.R_MIN_GEN: raise P.Reject("fork_radius")
    lead_b, lead_a = rng.uniform(*cfg["lead"], 2)
    tA, tB = rng.uniform(3.0, 8.0, 2)  # straight budget reserved for the fillets at the fork edge's ends
    Ef = tA + lead_b + c + lead_a + tB
    # local frame: fork edge A->B along +x at y=0; interior is +y (right of travel in y-down coords)
    K = int(rng.integers(cfg["K"][0], cfg["K"][1] + 1))
    h = rng.uniform(*cfg["h"])
    C = np.array([0.0, h])
    A = np.array([-Ef / 2, 0.0]); B = np.array([Ef / 2, 0.0])
    aB = math.atan2(B[1] - C[1], B[0] - C[0]); aA = math.atan2(A[1] - C[1], A[0] - C[0])
    # other K-2 vertices at increasing angle from aB round to aA (+ direction = cw on screen)
    span = (aA - aB) % (2 * math.pi)
    m = K - 2
    u = np.sort((np.arange(m) + 0.5 + rng.uniform(-0.35, 0.35, m)) / m)
    angs = aB + span * u
    rB = np.hypot(*(B - C)); rA = np.hypot(*(A - C))
    rad = rng.uniform(*cfg["spread"], m) * rng.uniform(0.8 * min(rA, rB), 1.2 * max(rA, rB))
    Q = np.stack([C[0] + rad * np.cos(angs), C[1] + rad * np.sin(angs)], axis=1)
    Pts = np.vstack([A, B, Q])  # order A, B, Q... ; edge 0 = fork edge
    n = len(Pts)
    E = np.roll(Pts, -1, axis=0) - Pts
    elen = np.hypot(E[:, 0], E[:, 1]); head = np.arctan2(E[:, 1], E[:, 0])
    defl = np.array([P.wrap(head[i] - head[i - 1]) for i in range(n)])
    if abs(defl.sum() - 2 * math.pi) > 1e-6: raise P.Reject("turning")
    if np.any(np.abs(defl) > math.radians(cfg["max_defl_deg"])): raise P.Reject("defl")
    # tangent budget per (vertex, side): half of each non-fork edge; fork edge gives tA at A (vertex 0), tB at B (vertex 1)
    budget_in = 0.5 * np.roll(elen, 1)   # edge i-1 ends at vertex i
    budget_out = 0.5 * elen               # edge i starts at vertex i
    budget_out[0] = tA; budget_in[1] = tB
    Tmax = np.minimum(budget_in, budget_out)
    Rmax = Tmax / np.tan(np.abs(defl) / 2)
    R = np.minimum(rng.uniform(*cfg["R"], n), Rmax)
    if np.any(R < P.R_MIN_GEN): raise P.Reject("fillet")
    T = R * np.tan(np.abs(defl) / 2)
    straight = elen - T - np.roll(T, -1)
    straight[0] = Ef - T[0] - T[1]
    # random rotation, then translate to a random feasible position (checked later on the sampled curve)
    rot = rng.uniform(0, 2 * math.pi)
    def tf(p):
        x, y = p; cr, sr = math.cos(rot), math.sin(rot)
        return (cr * x - sr * y, sr * x + cr * y)
    fork0 = tf((A[0] + T[0] + (straight[0] - c - lead_a) - 0 if False else A[0] + tA + lead_b, 0.0))
    start = (fork0[0], fork0[1], P.wrap(head[0] + rot))
    lead_after = Ef - tA - lead_b - c - T[1]
    lead_before = tA + lead_b - T[0]
    tail = []
    if lead_after > 1e-9: tail.append(("line", lead_after))
    for j in range(1, n + 1):
        i = j % n
        tail.append(("arc", float(R[i]), float(defl[i])))
        if i == 0:
            if lead_before > 1e-9: tail.append(("line", lead_before))
        elif straight[i] > 1e-9:
            tail.append(("line", float(straight[i])))
    outer = Route("outer", start, [("arc", rho, -alpha), ("arc", rho, 2 * alpha), ("arc", rho, -alpha), *tail])
    # place: shift so the sampled bbox sits at a random spot inside the allowed box
    s, xy = P.sample(outer, 0.5)
    lo, hi = P.REACH + P.MARGIN, P.WORLD - P.REACH - P.MARGIN
    ext = xy.max(0) - xy.min(0)
    if np.any(ext > hi - lo): raise P.Reject("too_big")
    off = lo + rng.uniform(0, 1, 2) * (hi - lo - ext) - xy.min(0)
    start = (start[0] + off[0], start[1] + off[1], start[2])
    outer = Route("outer", start, [("arc", rho, -alpha), ("arc", rho, 2 * alpha), ("arc", rho, -alpha), *tail])
    inner = Route("inner", start, [("arc", rho, alpha), ("arc", rho, -2 * alpha), ("arc", rho, alpha), *tail])
    return dict(outer=outer, inner=inner, K=n, R=R, defl=defl, c=c, b=b, rho=rho, alpha=alpha, length=outer.length_m)

if __name__ == "__main__":
    N = int(sys.argv[1]); rej = {}; ok = []; t = time.perf_counter(); seed = 0
    while len(ok) < N:
        try:
            tr = generate(seed); P.check(tr, CFG); tr["seed"] = seed; ok.append(tr)
        except P.Reject as e: rej[str(e)] = rej.get(str(e), 0) + 1
        except AssertionError: rej["closure"] = rej.get("closure", 0) + 1
        seed += 1
        if seed > 200 * N: break
    dt = time.perf_counter() - t
    print(f"accepted {len(ok)} of {seed} draws ({len(ok)/seed:.1%}); {dt/max(len(ok),1)*1e3:.1f} ms per accepted Track (incl. rejections)")
    print("rejections:", dict(sorted(rej.items(), key=lambda kv: -kv[1])))
    if not ok: sys.exit()
    L = np.array([t["length"] for t in ok]); rmin = np.array([t["R"].min() for t in ok])
    print(f"route length m: p5 {np.percentile(L,5):.1f} median {np.median(L):.1f} p95 {np.percentile(L,95):.1f}")
    print(f"min corner radius m: p5 {np.percentile(rmin,5):.2f} median {np.median(rmin):.2f}")
    print(f"tracks with >=1 left-hand corner: {np.mean([(t['defl']<0).any() for t in ok]):.1%}")
    print("K:", {k: int(sum(t['K']==k for t in ok)) for k in range(4, 8)})
    print(f"fork c {np.median([t['c'] for t in ok]):.1f} b {np.median([t['b'] for t in ok]):.1f} rho min {min(t['rho'] for t in ok):.2f}")
    if len(sys.argv) > 2:
        import pygame
        cols, rows = 10, 6
        sheet = np.full((rows*66, cols*66, 3), 255, dtype=np.uint8)
        for k in range(min(cols*rows, len(ok))):
            r, cc = divmod(k, cols)
            sheet[r*66+1:r*66+65, cc*66+1:cc*66+65] = P.raster(ok[k])
        big = np.kron(sheet, np.ones((3, 3, 1), dtype=np.uint8))
        pygame.image.save(pygame.surfarray.make_surface(big.transpose(1, 0, 2)), sys.argv[2])
