"""World v2 ticket 05: the unchanged Step 2 expert on generated Tracks (throwaway prototype).

    uv run python .scratch/world-v2/prototypes/05-expert/run.py SPECS.jsonl [--tracks N] [--seeds S]
        [--max-steps 900] [--clean] [--param KEY=VALUE ...] [--v1] [--tag NAME]

Each Track spec (from ticket 03's family.py) becomes a `GenTrack` that quacks like `toycar.track.Track`, so
`CarEnv`, `Expert` and `score_episode` run unmodified. For each Track: every (Instruction, Direction) combination ×
S episode seeds, under the Step 2/3 recording rule (`start_spec`). Writes per-episode rows to out/<tag>.jsonl and
prints a summary.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "03-track-family"))
sys.path.insert(0, str(HERE.parent / "02-track-gen"))

from toycar import expert as X  # noqa: E402
from toycar.env import CarEnv  # noqa: E402
from toycar.expert import INSTRUCTIONS, Expert, ExpertParams, score_episode, start_spec  # noqa: E402
from toycar.physics import step_state  # noqa: E402
from toycar.track import Track  # noqa: E402

import polyfillet as P  # noqa: E402
from family import build  # noqa: E402


@dataclass(frozen=True)
class GenParams:
    """Stands in for TrackParams: hashable (expert profile cache key) and carries the road width."""

    generator: str
    seed: int
    road_half_width_m: float = 2.5
    kerb_width_m: float = 0.3


class GenTrack(Track):
    def __init__(self, spec: dict) -> None:  # noqa: D107 — bypass Track.__init__ (v1 stadium only)
        self.params = GenParams(spec["generator"], int(spec["seed"]))
        self.outer, self.inner = build(spec)
        alpha, rho = P.fork_geom(spec["chord_m"], spec["bulge_m"])
        self.length_m = self.outer.length_m
        self.fork_station_m = 0.0
        self.merge_station_m = 4.0 * rho * alpha
        self.rho = rho
        tail_R = [p[1] for p in spec["tail"] if p[0] == "arc"]
        self.r_min = min([rho, *tail_R])


_CLEAN = ExpertParams(burst_peak=0.0)


class CheckedEnv(CarEnv):
    """Expert-checked starts (decided): a drawn start is redrawn, from the same seeded stream, unless the Step 2
    feasibility rollout (3 s, clean control law, no Crash, within WRONG_BRANCH_M of the Route) succeeds on at least
    one Route. Independent of the Instruction; reuses `Expert._feasible`, so no new constants."""

    redraws = 0

    def _sample_start(self, rng, start):
        law = Expert(self.track, "any", _CLEAN)
        for _ in range(1000):
            state, direction = super()._sample_start(rng, start)
            if self.track.is_crash(state):
                return state, direction  # env.reset's own loop redraws these
            if law._feasible(state, "outer", direction) or law._feasible(state, "inner", direction):
                return state, direction
            self.redraws += 1
        raise ValueError("no recoverable start")


def _job(job):
    spec, seeds, max_steps, params, record_speed, checked = job
    track = Track.default() if spec is None else GenTrack(spec)
    env = (CheckedEnv if checked else CarEnv)(track=track, max_steps=max_steps)
    rows = []
    for instr in INSTRUCTIONS:
        for d in ("cw", "ccw"):
            for sd in seeds:
                state, info = env.reset(sd, start_spec(instr, d))
                ex = Expert(track, instr, params)
                ex.reset(sd, state, info)
                infos, vs, worst = [info], [], 0.0
                while True:
                    a = ex.act(state, info)
                    r = env.step(a.executed)
                    state, info = r.state, r.info
                    infos.append(info)
                    vs.append(state.v)
                    if record_speed:
                        worst = max(worst, track.distance_to_centerline(state.x, state.y))
                    if r.terminated or r.truncated:
                        break
                sc = score_episode(track, instr, infos)
                redraws, env.redraws = getattr(env, "redraws", 0), 0
                rows.append(dict(
                    track=-1 if spec is None else spec["seed"], instr=instr, dir=d, seed=sd, steps=sc.steps,
                    crash=sc.crashed, laps=sc.laps, progress=round(sc.progress_m, 2), scored=sc.scored,
                    wrong=sc.scored - sc.correct, wrong_way=sc.wrong_way_ticks, passages=list(sc.passages),
                    safety=ex.safety_switches, redraws=redraws, v_mean=round(float(np.mean(vs)), 3), max_dev=round(worst, 3),
                    crash_xy=[round(state.x, 2), round(state.y, 2), round(state.theta, 3), round(state.v, 2)]
                    if sc.crashed else None,
                    length=round(track.length_m, 2), r_min=round(getattr(track, "r_min", 4.875), 3),
                ))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="?")
    ap.add_argument("--tracks", type=int, default=1000)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=900)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--param", action="append", default=[])
    ap.add_argument("--v1", action="store_true", help="run on the v1 Track instead (spec ignored)")
    ap.add_argument("--only", help="comma-separated Track seeds to run")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--checked", action="store_true", help="expert-checked starts")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()

    kv = {}
    for item in a.param:
        k, v = item.split("=")
        kv[k] = float(v)
    if a.clean:
        kv["burst_peak"] = 0.0
    params = dataclasses.replace(ExpertParams(), **kv)
    seeds = list(range(a.seed0, a.seed0 + a.seeds))

    if a.v1:
        specs = [None] * 1
        # v1: spread the seeds across jobs instead
        per = max(1, a.seeds // (a.workers * 4))
        jobs = [(None, list(range(a.seed0 + k, a.seed0 + min(k + per, a.seeds))), a.max_steps, params, False, a.checked)
                for k in range(0, a.seeds, per)]
    else:
        specs = [json.loads(line) for line in Path(a.specs).read_text().splitlines()]
        if a.only:
            want = {int(s) for s in a.only.split(",")}
            specs = [s for s in specs if s["seed"] in want]
        specs = specs[: a.tracks]
        jobs = [(s, seeds, a.max_steps, params, True, a.checked) for s in specs]

    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for k, rr in enumerate(pool.map(_job, jobs, chunksize=1), 1):
            rows += rr
            el = time.time() - t0
            if k % 20 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} jobs, {len(rows)} episodes, {el / 60:.1f} min, "
                      f"ETA {el / k * (len(jobs) - k) / 60:.1f} min", flush=True)
    dt = time.time() - t0
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    (out / f"{a.tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    n = len(rows)
    crashes = [r for r in rows if r["crash"]]
    wrong = sum(r["wrong"] for r in rows)
    scored = sum(r["scored"] for r in rows)
    bad_tracks = sorted({r["track"] for r in rows if r["crash"] or r["wrong"]})
    print(f"{n} episodes on {len({r['track'] for r in rows})} Tracks in {dt:.0f} s  ({params}, max_steps {a.max_steps})")
    print(f"crashes {len(crashes)} ({len(crashes) / n:.3%}); wrong-branch passages {wrong} / {scored}; "
          f"Tracks with any failure {len(bad_tracks)}")
    print(f"laps/ep mean {np.mean([r['laps'] for r in rows]):.2f}; v mean {np.mean([r['v_mean'] for r in rows]):.2f} m/s; "
          f"safety switches {sum(r['safety'] > 0 for r in rows)} eps; wrong-way eps {sum(r['wrong_way'] > 0 for r in rows)}")
    for instr in INSTRUCTIONS:
        for d in ("cw", "ccw"):
            sub = [r for r in rows if r["instr"] == instr and r["dir"] == d]
            print(f"  {instr:5s} {d:3s} crash {sum(r['crash'] for r in sub):4d}  wrong {sum(r['wrong'] for r in sub):4d}"
                  f"  laps {np.mean([r['laps'] for r in sub]):.2f}")
    print(f"start redraws {sum(r.get('redraws', 0) for r in rows)} in {n} episodes "
          f"({sum(r.get('redraws', 0) > 0 for r in rows)} episodes affected)")
    if bad_tracks:
        print("failing Tracks:", bad_tracks[:40], "..." if len(bad_tracks) > 40 else "")


if __name__ == "__main__":
    main()
