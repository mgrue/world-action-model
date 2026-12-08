"""World v2 ticket 03: the decided random Track family (throwaway prototype on top of research 02's generator).

    uv run python .scratch/world-v2/prototypes/03-track-family/family.py N [--spread LO] [--sheet out.png]

Decided settings: Fork-first tangent polygon; symmetric 3-arc Fork, b ∈ [5.5, 7] m, c ∈ [c_min(b), c_min(b) + 6] m;
K ∈ 4–8 corners; fillet R ~ U(4.5, 12) m (capped by the available tangent length); fixed road 2.5 m + 0.3 m kerb.
Checks (all from the ticket): radii ≥ 4.5 m, centreline in [3.5, 36.5]², clearance 8 m between points > 12.6 m
apart along the Route, Island ≥ 5.4 m, Route length ∈ [60, 140] m. Batch targets: ≥ 25 % of Tracks with a concave
corner. Each accepted Track is reduced to a **Track spec** (Fork start pose, c, b, primitive tail) and rebuilt from
its JSON to prove the spec alone defines the Track.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "02-track-gen"))
import forkfirst as FF  # noqa: E402
import polyfillet as P  # noqa: E402
from toycar.track import Route  # noqa: E402

GEN_VERSION = "ff-0.1"
CFG = dict(FF.CFG, K=(4, 8), c=(0.0, 6.0), b=(5.5, 7.0), R=(4.5, 12.0), spread=(0.35, 1.0))
P.ISLAND_MIN = 5.4

_last: dict = {}


def _recording_route(name, start, spec):
    _last[name] = (tuple(float(v) for v in start), [tuple(float(v) if i else v for i, v in enumerate(p)) for p in spec])
    return Route(name, start, spec)


FF.Route = _recording_route  # capture the spec forkfirst hands to Route


def track_spec(seed: int, cfg=CFG) -> tuple[dict, dict]:
    """seed → (Track spec, generator stats). Raises P.Reject / AssertionError on rejection."""
    tr = FF.generate(seed, cfg)
    P.check(tr, cfg)
    start, outer = _last["outer"]
    tail = outer[3:]  # after the 3 Fork arcs; identical on both Routes
    spec = {"generator": GEN_VERSION, "seed": seed, "start": start, "chord_m": tr["c"], "bulge_m": tr["b"],
            "tail": [list(p) for p in tail]}
    return spec, tr


def build(spec: dict) -> tuple[Route, Route]:
    """Track spec → (outer, inner); the Fork geometry follows from chord and bulge, as in `toycar.track`."""
    alpha, rho = P.fork_geom(spec["chord_m"], spec["bulge_m"])
    tail = [tuple(p) for p in spec["tail"]]
    start = tuple(spec["start"])
    return (Route("outer", start, [("arc", rho, -alpha), ("arc", rho, 2 * alpha), ("arc", rho, -alpha), *tail]),
            Route("inner", start, [("arc", rho, alpha), ("arc", rho, -2 * alpha), ("arc", rho, alpha), *tail]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("--spread", type=float, default=None, help="lower bound of the vertex-distance factor")
    ap.add_argument("--sheet")
    ap.add_argument("--keep-convex", type=float, default=1.0,
                    help="keep a Track with no concave corner with this probability (seeded per Track seed)")
    ap.add_argument("--set", action="append", default=[], help="cfg override, e.g. h=10,30 or max_defl_deg=135")
    a = ap.parse_args()
    cfg = dict(CFG)
    if a.spread is not None:
        cfg["spread"] = (a.spread, 1.0)
    for kv in a.set:
        k, v_ = kv.split("=")
        vals = tuple(float(x) for x in v_.split(","))
        cfg[k] = vals if len(vals) > 1 else vals[0]
    ok, rej, seed = [], {}, 0
    t0 = time.perf_counter()
    while len(ok) < a.n and seed < 500 * a.n:
        try:
            spec, tr = track_spec(seed, cfg)
            if not (tr["defl"] < 0).any() and np.random.default_rng([seed, 99]).random() >= a.keep_convex:
                raise P.Reject("convex_thinned")
            ok.append((spec, tr))
        except P.Reject as e:
            rej[str(e)] = rej.get(str(e), 0) + 1
        except AssertionError:
            rej["closure"] = rej.get("closure", 0) + 1
        seed += 1
    dt = time.perf_counter() - t0
    n = len(ok)
    # the spec alone rebuilds the Track (JSON round trip)
    t1 = time.perf_counter()
    for spec, tr in ok:
        o, i = build(json.loads(json.dumps(spec)))
        assert abs(o.length_m - tr["length"]) < 1e-9 and abs(i.length_m - o.length_m) < 1e-9
        for s in np.linspace(0, o.length_m, 7)[:-1]:
            assert np.allclose(o.pose_at(s), tr["outer"].pose_at(s), atol=1e-9)
    t_build = (time.perf_counter() - t1) / max(n, 1)
    spec_bytes = np.mean([len(json.dumps(s)) for s, _ in ok])

    L = np.array([t["length"] for _, t in ok])
    rmin = np.array([min(t["R"].min(), t["rho"]) for _, t in ok])
    Rall = np.concatenate([t["R"] for _, t in ok])
    concave = np.mean([(t["defl"] < 0).any() for _, t in ok])
    K = {k: int(sum(t["K"] == k for _, t in ok)) for k in range(4, 9)}
    v = lambda R: math.sqrt(5.0 * R)  # Expert's planned curve speed at a_lat_plan 5 m/s², capped later by V_MAX
    res = {
        "cfg": {k: list(v_) if isinstance(v_, tuple) else v_ for k, v_ in cfg.items()},
        "accepted": n, "draws": seed, "acceptance": n / seed, "ms_per_track": dt / max(n, 1) * 1e3,
        "build_ms": t_build * 1e3, "spec_bytes": float(spec_bytes),
        "rejections": dict(sorted(rej.items(), key=lambda kv: -kv[1])),
        "length_m": {"p5": float(np.percentile(L, 5)), "p50": float(np.median(L)), "p95": float(np.percentile(L, 95))},
        "tightest_corner_m": {"p5": float(np.percentile(rmin, 5)), "p50": float(np.median(rmin)),
                              "p95": float(np.percentile(rmin, 95))},
        "corner_R_m": {"p10": float(np.percentile(Rall, 10)), "p50": float(np.median(Rall)),
                       "p90": float(np.percentile(Rall, 90)), "frac_ge_8": float(np.mean(Rall >= 8))},
        "planned_speed_tightest_mps_p50": v(float(np.median(rmin))),
        "concave_frac": float(concave), "K": K,
        "b_p50": float(np.median([t["b"] for _, t in ok])), "c_p50": float(np.median([t["c"] for _, t in ok])),
    }
    print(json.dumps(res, indent=1))
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    tag = f"n{a.n}_spread{cfg['spread'][0]}_keep{a.keep_convex}" + "".join("_" + kv.replace(",", "-") for kv in a.set)
    (out / f"stats_{tag}.json").write_text(json.dumps(res, indent=1))
    (out / f"specs_{tag}.jsonl").write_text("".join(json.dumps(s) + "\n" for s, _ in ok))
    if a.sheet:
        import pygame
        cols, rows = 10, 6
        sheet = np.full((rows * 66, cols * 66, 3), 255, dtype=np.uint8)
        for k in range(min(cols * rows, n)):
            r, cc = divmod(k, cols)
            sheet[r * 66 + 1:r * 66 + 65, cc * 66 + 1:cc * 66 + 65] = P.raster(ok[k][1])
        big = np.kron(sheet, np.ones((3, 3, 1), dtype=np.uint8))
        pygame.image.save(pygame.surfarray.make_surface(big.transpose(1, 0, 2)), str(HERE / a.sheet))


if __name__ == "__main__":
    main()
