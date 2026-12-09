"""Ticket 05: worst-case start sweep. Which corners of the reset start box can the clean expert not recover?

    uv run python .scratch/world-v2/prototypes/05-expert/starts.py SPECS.jsonl [--tracks N] [--r-max 6] [--ticks 30]

For every arc with R < r_max on both Routes: Stations every 0.5 m; lateral ±1 m, heading ±10°, speed 6 m/s, both
Directions. Each start (valid under env.reset's is_crash rule) runs the clean expert for `ticks` ticks. Records the
start's worst car-corner distance from the centrelines (`reach`) so a reset-side margin rule can be read off.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from run import GenTrack  # noqa: E402

from toycar.env import CarEnv  # noqa: E402
from toycar.expert import Expert, ExpertParams  # noqa: E402
from toycar.state import StartSpec  # noqa: E402
from toycar.track import Track  # noqa: E402

CLEAN = ExpertParams(burst_peak=0.0)


def _job(job):
    spec, r_max, ticks, speeds = job
    track = Track.default() if spec is None else GenTrack(spec)
    env = CarEnv(track=track, max_steps=ticks)
    out = []
    for route_name in ("outer", "inner"):
        route = track.route(route_name)
        for p in route._prims:
            if p.sign == 0 or p.radius >= r_max:
                continue
            if route_name == "inner" and p.s0 >= track.merge_station_m:
                continue  # tail is shared; sweep it once
            for s in np.arange(p.s0 + 0.25, p.s0 + p.length, 0.5):
                for d in ("cw", "ccw"):
                    for lat in (-1.0, 1.0):
                        for hd in (-10.0, 10.0):
                            for v in speeds:
                                st = StartSpec(direction=d, route=route_name, station_m=float(s), lateral_m=lat,
                                               heading_offset=math.radians(hd), speed=v)
                                try:
                                    state, info = env.reset(0, st)
                                except ValueError:
                                    continue  # start itself is a crash: reset would redraw
                                reach = max(track.distance_to_centerline(x, y) for x, y in track.car_corners(state))
                                ex = Expert(track, "outer" if route_name == "outer" else "inner", CLEAN)
                                ex.reset(0, state, info)
                                crash_at = None
                                for k in range(ticks):
                                    r = env.step(ex.act(state, info).executed)
                                    state, info = r.state, r.info
                                    if r.terminated:
                                        crash_at = k + 1
                                        break
                                # turn sense of the arc in the travel Direction: + = right turn
                                turn = p.sign * (1 if d == "cw" else -1)
                                out.append((spec["seed"] if spec else -1, route_name, round(p.radius, 3), turn,
                                            float(s), d, lat, hd, v, round(reach, 3), crash_at))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="?")
    ap.add_argument("--tracks", type=int, default=1000)
    ap.add_argument("--r-max", type=float, default=6.0)
    ap.add_argument("--ticks", type=int, default=30)
    ap.add_argument("--speeds", default="6")
    ap.add_argument("--v1", action="store_true")
    ap.add_argument("--tag", default="starts_sweep")
    a = ap.parse_args()
    speeds = [float(v) for v in a.speeds.split(",")]
    if a.v1:
        specs = [None]
    else:
        specs = [json.loads(l) for l in Path(a.specs).read_text().splitlines()][: a.tracks]
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        for k, rr in enumerate(pool.map(_job, [(s, a.r_max, a.ticks, speeds) for s in specs], chunksize=1), 1):
            rows += rr
            el = time.time() - t0
            if k % 10 == 0 or k == len(specs):
                print(f"  {k}/{len(specs)} Tracks, {len(rows)} starts, {el / 60:.1f} min, "
                      f"ETA {el / k * (len(specs) - k) / 60:.1f} min", flush=True)
    cols = ["track", "route", "R", "turn", "s", "dir", "lat", "hd", "v", "reach", "crash_at"]
    (HERE / "out" / f"{a.tag}.jsonl").write_text("".join(json.dumps(dict(zip(cols, r))) + "\n" for r in rows))
    n = len(rows)
    cr = [r for r in rows if r[-1] is not None]
    print(f"{n} starts on {len(specs)} Tracks; crashes {len(cr)} ({len(cr) / max(n, 1):.3%}) on "
          f"{len({r[0] for r in cr})} Tracks")
    if cr:
        R = np.array([r[2] for r in cr]); reach = np.array([r[9] for r in cr])
        print(f"crashing starts: R {R.min():.2f}–{R.max():.2f} m; start reach {reach.min():.2f}–{reach.max():.2f} m; "
              f"crash tick max {max(r[-1] for r in cr)}")
        print("by (turn, lat, hd):", {k: sum(1 for r in cr if (r[3], r[6], r[7]) == k)
                                    for k in sorted({(r[3], r[6], r[7]) for r in cr})})
        ok_reach = np.array([r[9] for r in rows if r[-1] is None])
        for m in (2.4, 2.5, 2.55, 2.6, 2.65, 2.7):
            print(f"  reset margin reach ≤ {m}: removes {np.mean(np.array([r[9] for r in rows]) > m):.2%} of swept starts, "
                  f"crashes left {int(np.sum(reach <= m))}; non-crashing reach max {ok_reach.max():.2f}")


if __name__ == "__main__":
    main()
