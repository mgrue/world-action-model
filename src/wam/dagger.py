"""DAgger for the WAM (world v2 WAM gap, "DAgger on sup16"; Ross, Gordon & Bagnell 2011).

A round lets a WAM drive fresh training-distribution episodes, keeps every visited State the clean Expert can
still recover from, and labels each with the clean Expert law rolled out 16 Ticks from it: the Action Chunk and
the States after each action, whose Frames are the video target. Training then mixes these DAgger Windows into
Dataset v2 batches (`wam.policy train --dagger DIR ... --dagger-frac 0.25 --init RUN`).

    uv run python -m wam.dagger collect <policy run> --round 1 --episodes 240 --out data/dagger-sup16/round-1
                                        [--device cuda] [--batch 240] [--workers K]
    uv run python -m wam.dagger info data/dagger-sup16/round-1 [...]

A round's store (`<out>/`): `manifest.json`; `episodes.jsonl`, one line per rollout with its EpisodeSpec (Track
spec and Look as drawn, so another platform renders it bit for bit); `rollouts.npz` with per-episode `seed`,
`instruction`, `direction`, `steps`, `crash_tick` (−1: none), `states` (E, S + 1, 4) and `expert_branch` (E, S)
padded with NaN / −1, and per kept Tick `keep` (N, 2) = (episode, t), `actions` (N, H, 2) float32,
`future` (N, H, 4) the States after each action, `branch` (N,) the Branch the label drives (0 outer / 1 inner).
Dataset v2 and its hashes are never touched.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from toycar.dataset import COMBINATIONS, DIRECTIONS, LOOK_SEED_OFFSET, _sub_job
from toycar.expert import INSTRUCTIONS, Expert, ExpertParams, recoverable
from toycar.look import sample_look
from toycar.observe import OBS_OFFSETS, pre_history, speed_reading
from toycar.physics import step_state
from toycar.render import SUPERSAMPLE, Background, draw
from toycar.state import Branch, Direction, State
from toycar.track import Track, TrackSpec, draw_track, relative_labels

from .drive import (DEFAULT_SCHEME, MAX_STEPS, EpisodeRecord, EpisodeSpec, Scheme, run_episodes, spec_from_json,
                    spec_json)
from .runs import CHECKPOINTS, _git_info, _now, _rel, _sha256, usable_cpus

FORMAT = 1
HORIZON = 16
SEED_BLOCK = 5_000_000  # rollout seeds: SEED_BLOCK + round · ROUND_SEEDS + k (free: SPLITS 1–3 M, probes 4 M, sets 9 M)
ROUND_SEEDS = 1_000  # episodes per round at most
TRACK_BLOCK = 5_000_000_000  # Tracks: draw_track(TRACK_BLOCK + round · ROUND_TRACKS, k) (free: splits 1–3e9, sets 9e9)
ROUND_TRACKS = 100_000_000  # ≥ ROUND_SEEDS · TRACK_STRIDE
MAX_ROUND = 30  # TRACK_BLOCK + 30 · ROUND_TRACKS stays below the closed-loop Track block
BRANCHES: tuple[Branch, Branch] = ("outer", "inner")
_CLEAN = ExpertParams(burst_peak=0.0)


# -- labels ---------------------------------------------------------------------------------------
def clean_chunk(track: Track, state: State, branch: Branch, direction: Direction,
                horizon: int = HORIZON) -> tuple[np.ndarray, np.ndarray, bool]:
    """The clean Expert law rolled out from `state` for `horizon` Ticks on `branch`: actions (horizon, 2) float64
    (index k = the action in the State after k steps, index 0 = in `state`), the States after each step
    (horizon, 4) float64 (x, y, θ, v), and whether any of them is a Crash. The plan is held fixed (no
    section-exit redraw, no safety switch, no noise burst); on a recorded clean-future Window with a constant
    plan it reproduces Dataset v2's `clean` and `states` exactly."""
    if horizon < 1:
        raise ValueError(f"horizon must be ≥ 1, got {horizon}")
    law = Expert(track, "any", _CLEAN)
    acts, states = np.empty((horizon, 2)), np.empty((horizon, 4))
    crashed = False
    st = state
    for k in range(horizon):
        a = law.control(st, branch, direction)
        acts[k] = a
        st = step_state(st, a)
        states[k] = (st.x, st.y, st.theta, st.v)
        crashed = crashed or track.is_crash(st)
    return acts, states, crashed


def label_rollout(job: tuple[TrackSpec, Direction, np.ndarray, np.ndarray, int]) -> dict[str, np.ndarray]:
    """Kept Ticks of one rollout and their labels. job = (Track spec, Direction, States (S + 1, 4), the shadow
    expert's planned Branch per Tick (S,), horizon). A Tick t < S is kept iff its State is recoverable
    (`toycar.expert.recoverable`) and the label's own rollout has no Crash."""
    spec, direction, states, branch, horizon = job
    track = Track.of(spec)
    accept = recoverable(track)
    keep, acts, fut, br = [], [], [], []
    for t in range(len(branch)):
        s = State(*(float(c) for c in states[t]))
        if not accept(s, direction):
            continue
        b = int(branch[t])
        a, f, crashed = clean_chunk(track, s, BRANCHES[b], direction, horizon)
        if crashed:
            continue
        keep.append(t), acts.append(a), fut.append(f), br.append(b)
    n = len(keep)
    return {"t": np.array(keep, np.int32), "actions": np.array(acts, np.float32).reshape(n, horizon, 2),
            "future": np.array(fut, np.float64).reshape(n, horizon, 4), "branch": np.array(br, np.int8)}


# -- rollouts -------------------------------------------------------------------------------------
def rollout_spec(round_: int, k: int) -> EpisodeSpec:
    """Rollout k of a round: COMBINATIONS[k % 6], a fresh Track and a training Look (`sample_look`), never an
    Evaluation set's or a recorded split's."""
    if not 1 <= round_ <= MAX_ROUND:
        raise ValueError(f"round must be in [1, {MAX_ROUND}], got {round_}")
    if not 0 <= k < ROUND_SEEDS:
        raise ValueError(f"rollout k must be in [0, {ROUND_SEEDS}), got {k}")
    seed = SEED_BLOCK + round_ * ROUND_SEEDS + k
    ins, d = COMBINATIONS[k % len(COMBINATIONS)]
    track = draw_track(TRACK_BLOCK + round_ * ROUND_TRACKS, k)
    return EpisodeSpec(seed, ins, d, "none", track, sample_look(seed + LOOK_SEED_OFFSET), "v2")


def _summary(recs: Sequence[EpisodeRecord], kept: Sequence[int]) -> dict:
    crash = [r.crash_tick for r in recs]
    ticks = np.array([c if c is not None else r.steps for c, r in zip(crash, recs)], float)
    steps = sum(r.steps for r in recs)
    return {"episodes": len(recs), "crashes": int(sum(c is not None for c in crash)),
            "crash_rate": float(np.mean([c is not None for c in crash])) if recs else float("nan"),
            "median_crash_tick": float(np.median(ticks)) if recs else float("nan"),
            "visited_ticks": int(steps), "kept_ticks": int(sum(kept)),
            "kept_frac": float(sum(kept) / steps) if steps else float("nan")}


class _Shard:
    """One rollout worker's episodes: their envs, Observers and shadow experts, stepped as `run_episodes` does."""

    def __init__(self, specs: Sequence[EpisodeSpec], max_steps: int, privileged: bool = False) -> None:
        from toycar.observe import Observer

        from .drive import CLEAN, Push, reset_env

        self.specs = list(specs)
        self.envs, self.states, self.infos, self.pushes, self.shadows, self.obs = [], [], [], [], [], []
        for sp in self.specs:
            env, s, i = reset_env(sp, max_steps)
            ob = Observer(env.resolution)
            ob.reset(env.track, env.look, s, i.direction, sp.instruction, sp.seed)
            ex = Expert(env.track, sp.instruction, CLEAN)
            ex.reset(sp.seed, s, i)
            self.envs.append(env), self.states.append(s), self.infos.append([i]), self.pushes.append(Push(sp))
            self.obs.append(ob), self.shadows.append(ex)
        self.logs = [{"st": [s], "ad": [], "ae": [], "dist": [], "ex": [], "pb": [], "sel": [], "replans": [],
                      "ms": []} for s in self.states]
        self.walls = [0.0] * len(self.specs)
        self.privileged = privileged

    def observe(self, js: Sequence[int]) -> list:
        """Each episode's Observation; for a privileged driver (Observation, State, Info)."""
        if self.privileged:
            return [(self.obs[j].observation(), self.states[j], self.infos[j][-1]) for j in js]
        return [self.obs[j].observation() for j in js]

    def step(self, tick: int, acts: dict[int, np.ndarray]) -> tuple[list[int], dict]:
        """Step the local episodes `acts` keys; returns those that finished and the alive ones' Observations."""
        from .drive import BRANCH_ID

        t0 = time.perf_counter()
        finished = []
        for j, a_drv in acts.items():
            s, info = self.states[j], self.infos[j][-1]
            assert info.steps == tick, (info.steps, tick)
            lg = self.logs[j]
            lg["ex"].append(self.shadows[j].act(s, info).clean[0])
            lg["pb"].append(BRANCH_ID[self.shadows[j].planned_branch])
            a_exe = self.pushes[j](tick, a_drv)
            res = self.envs[j].step((float(a_exe[0]), float(a_exe[1])))
            self.states[j] = res.state
            self.infos[j].append(res.info)
            self.obs[j].step(res.state)
            lg["st"].append(res.state), lg["ad"].append(a_drv), lg["ae"].append(a_exe), lg["sel"].append(-1)
            lg["dist"].append(self.envs[j].track.distance_to_centerline(res.state.x, res.state.y))
            if res.terminated or res.truncated:
                finished.append(j)
        dt = time.perf_counter() - t0
        for j in acts:
            self.walls[j] += dt / max(len(acts), 1)
        alive = [j for j in acts if j not in finished]
        return finished, dict(zip(alive, self.observe(alive)))

    def records(self) -> list[EpisodeRecord]:
        from .drive import _record

        return [_record(sp, env, inf, lg, pu, w) for sp, env, inf, lg, pu, w in
                zip(self.specs, self.envs, self.infos, self.logs, self.pushes, self.walls)]


def _shard_main(conn, specs: list[EpisodeSpec], max_steps: int, privileged: bool = False) -> None:
    sh = _Shard(specs, max_steps, privileged)
    conn.send(sh.observe(range(len(specs))))
    while True:
        msg = conn.recv()
        if msg[0] == "step":
            conn.send(sh.step(msg[1], msg[2]))
        else:
            conn.send(sh.records())
            conn.close()
            return


def parallel_rollouts(driver, specs: Sequence[EpisodeSpec], *, workers: int, max_steps: int = MAX_STEPS,
                      progress=None) -> list[EpisodeRecord]:
    """`run_episodes` for a Learned driver with the per-episode CPU work (physics, rendering, shadow expert) in
    `workers` processes: each owns a contiguous slice of the episodes, the driver still sees every running
    episode in one call per Tick. Each episode's simulation depends on its own spec and actions only, so the
    records equal `run_episodes`'s for the same actions. A privileged driver (a WAM with the Pose State Token)
    also gets the true States and Infos, as in `run_episodes`."""
    import multiprocessing as mp

    from toycar.observe import Observation

    from types import SimpleNamespace

    from toycar.track import Track as _Track

    privileged = bool(getattr(driver, "privileged", False))
    specs = list(specs)
    n = len(specs)
    workers = max(1, min(workers, n))
    bounds = np.linspace(0, n, workers + 1).astype(int)
    ctx = mp.get_context("spawn")  # never fork a process that holds a CUDA context
    conns, procs = [], []
    for w in range(workers):
        a, b = ctx.Pipe()
        p = ctx.Process(target=_shard_main, args=(b, specs[bounds[w]:bounds[w + 1]], max_steps, privileged),
                        daemon=True)
        p.start()
        conns.append(a), procs.append(p)
    try:
        obs: dict[int, object] = {}
        for w, c in enumerate(conns):
            for k, o in enumerate(c.recv()):
                obs[int(bounds[w]) + k] = o
        if privileged:  # the envs live in the workers: the driver gets their Tracks (rebuilt from the specs)
            envs = [SimpleNamespace(track=_Track.of(sp.track_spec)) for sp in specs]
            driver.reset(specs, envs, [obs[j][1] for j in range(n)], [obs[j][2] for j in range(n)], None)
        else:
            driver.reset([sp.public() for sp in specs], None, None, None, None)
        alive = list(range(n))
        done, tick = 0, 0
        while alive:
            if privileged:
                batch = Observation.stack([obs[j][0] for j in alive])
                priv = ([obs[j][1] for j in alive], [obs[j][2] for j in alive])
            else:
                batch, priv = Observation.stack([obs[j] for j in alive]), None
            acts = np.asarray(driver.act(list(alive), tick, batch, priv), dtype=np.float64)
            per: list[dict] = [{} for _ in conns]
            owner = np.searchsorted(bounds, alive, side="right") - 1
            for r, j in enumerate(alive):
                per[owner[r]][j - int(bounds[owner[r]])] = acts[r]
            for w, c in enumerate(conns):
                if per[w]:
                    c.send(("step", tick, per[w]))
            finished = []
            for w, c in enumerate(conns):
                if per[w]:
                    fin, ob = c.recv()
                    finished += [int(bounds[w]) + k for k in fin]
                    obs.update({int(bounds[w]) + k: o for k, o in ob.items()})
            for j in finished:
                alive.remove(j)
                obs.pop(j, None)
                done += 1
                if progress is not None:
                    progress(done, n)
            tick += 1
            if progress is not None and tick % 100 == 0:
                progress(done, n, tick)
        recs: list[EpisodeRecord] = []
        for c in conns:
            c.send(("records",))
            recs += c.recv()
        return recs
    finally:
        for p in procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()


def label(recs: Sequence[EpisodeRecord], *, workers: int | None = None, horizon: int = HORIZON) -> list[dict]:
    """`label_rollout` of each record, in a process pool, in order."""
    jobs = [(r.spec.track_spec, r.spec.direction, np.stack([r.x, r.y, r.theta, r.v], 1), r.expert_branch, horizon)
            for r in recs]
    if any(r.expert_branch is None for r in recs):
        raise ValueError("DAgger labels need the shadow expert's planned Branch (run_episodes(shadow_expert=True))")
    workers = workers or max(1, usable_cpus() - 1)
    out: list[dict] = []
    t0 = time.time()
    pool = ProcessPoolExecutor(workers) if workers > 1 and len(jobs) > 1 else None
    try:
        for i, lab in enumerate(pool.map(label_rollout, jobs) if pool else map(label_rollout, jobs)):
            out.append(lab)
            if (i + 1) % 24 == 0 or i + 1 == len(jobs):
                el = time.time() - t0
                print(f"  labels {i + 1}/{len(jobs)} rollouts, {el / 60:5.1f} min, "
                      f"ETA {el / (i + 1) * (len(jobs) - i - 1) / 60:5.1f} min", flush=True)
    finally:
        if pool:
            pool.shutdown()
    return out


def write_round(out: Path, round_: int, recs: Sequence[EpisodeRecord], labels: Sequence[dict], meta: dict,
                horizon: int = HORIZON) -> dict:
    """Write a round's store (module docstring) atomically per file; returns the manifest."""
    out = Path(out)
    S = max(r.steps for r in recs)
    E = len(recs)
    states = np.full((E, S + 1, 4), np.nan)
    ebranch = np.full((E, S), -1, np.int8)
    for e, r in enumerate(recs):
        states[e, : r.steps + 1] = np.stack([r.x, r.y, r.theta, r.v], 1)
        ebranch[e, : r.steps] = r.expert_branch
    keep = np.concatenate([np.stack([np.full(len(lb["t"]), e, np.int32), lb["t"]], 1) for e, lb in
                           enumerate(labels)]).astype(np.int32)
    arrays = {
        "seed": np.array([r.spec.seed for r in recs], np.int64),
        "instruction": np.array([INSTRUCTIONS.index(r.spec.instruction) for r in recs], np.int64),
        "direction": np.array([DIRECTIONS.index(r.spec.direction) for r in recs], np.int64),
        "steps": np.array([r.steps for r in recs], np.int64),
        "crash_tick": np.array([-1 if r.crash_tick is None else r.crash_tick for r in recs], np.int64),
        "states": states, "expert_branch": ebranch, "keep": keep,
        "actions": np.concatenate([lb["actions"] for lb in labels]),
        "future": np.concatenate([lb["future"] for lb in labels]),
        "branch": np.concatenate([lb["branch"] for lb in labels]),
    }
    summary = _summary(recs, [len(lb["t"]) for lb in labels])
    commit, dirty = _git_info()
    manifest = {"format": FORMAT, "round": round_, "horizon": horizon, "windows": int(len(keep)), **summary,
                **meta, "created": _now(), "git_commit": commit, "git_dirty": dirty, "platform": platform.platform()}
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "rollouts.tmp.npz"
    np.savez(tmp, **arrays)
    tmp.replace(out / "rollouts.npz")
    with open(out / "episodes.jsonl", "w") as f:
        for r, lb in zip(recs, labels):
            f.write(json.dumps({"spec": spec_json(r.spec), "steps": r.steps, "crash_tick": r.crash_tick,
                                "kept": int(len(lb["t"]))}) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def collect(target: str | Path, round_: int, episodes: int, out: Path, *, device: str | None = None,
            batch: int | None = None, workers: int | None = None, scheme: Scheme = DEFAULT_SCHEME,
            root: Path = CHECKPOINTS, horizon: int = HORIZON, max_steps: int = MAX_STEPS,
            rollout_workers: int | None = None) -> dict:
    """Drive `episodes` rollouts of round `round_` with the WAM `target`, label them, write the store `out`."""
    import torch

    from .closedloop import make_driver

    out = Path(out)
    if (out / "manifest.json").exists():
        raise FileExistsError(f"{_rel(out)} already holds a DAgger round; pick another --out")
    if episodes < 1 or episodes % len(COMBINATIONS) or episodes > ROUND_SEEDS:
        raise ValueError(f"episodes must be a positive multiple of {len(COMBINATIONS)}, ≤ {ROUND_SEEDS}")
    specs = [rollout_spec(round_, k) for k in range(episodes)]
    driver, pol = make_driver(str(target), scheme, device=device, root=root, batch=batch or episodes)
    if pol is None or (driver.privileged and not driver.pose):
        raise ValueError(f"{target}: DAgger rollouts need a WAM (Learned, or privileged by the Pose State Token)")
    print(f"DAgger round {round_}: {episodes} rollouts by {target} on {pol.device}, batch {batch or episodes}",
          flush=True)
    t0 = time.time()

    def progress(done: int, n: int, tick: int | None = None) -> None:
        print(f"  rollouts {done}/{n} finished" + (f", Tick {tick}" if tick is not None else "")
              + f", {(time.time() - t0) / 60:5.1f} min", flush=True)

    rw = rollout_workers or max(1, usable_cpus() - 1)
    recs = parallel_rollouts(driver, specs, workers=rw, max_steps=max_steps, progress=progress) if rw > 1 else \
        run_episodes(driver, specs, batch=batch or episodes, progress=progress, max_steps=max_steps)
    roll_s = time.time() - t0
    t1 = time.time()
    labels = label(recs, workers=workers, horizon=horizon)
    label_s = time.time() - t1
    tp = Path(target)
    ck = tp / "checkpoint.pt" if tp.is_dir() else None
    meta = {"policy": _rel(tp) if tp.exists() else str(target),
            "policy_checkpoint_sha256": _sha256(ck) if ck is not None and ck.exists() else None,
            "encoder": (pol.run_config or pol.card or {}).get("encoder"), "scheme": scheme.__dict__,
            "device": str(pol.device), "torch_version": torch.__version__, "max_steps": max_steps,
            "rollout_s": round(roll_s, 1), "label_s": round(label_s, 1), "rollout_workers": rw,
            "pose_token": bool(driver.pose)}
    m = write_round(out, round_, recs, labels, meta, horizon)
    print(f"round {round_}: {m['crashes']}/{m['episodes']} crashed, median crash Tick {m['median_crash_tick']:.0f}, "
          f"{m['windows']:,} of {m['visited_ticks']:,} visited Ticks kept ({m['kept_frac']:.0%}); "
          f"rollouts {roll_s / 60:.1f} min, labels {label_s / 60:.1f} min → {_rel(out)}", flush=True)
    return m


# -- training Windows -----------------------------------------------------------------------------
class DaggerWindows:
    """The kept Ticks of one or more rounds as training Windows: `w[i]` renders the same fields as Dataset v2's
    `Windows` (obs_frames at OBS_OFFSETS from the WAM's own trajectory, Pre-history before Tick 0; the Speed
    reading of the closed loop's Observer; future_frames from the label's States; the Expert's Action Chunk)."""

    def __init__(self, dirs: Sequence[str | Path], *, horizon: int = HORIZON,
                 future_frames: Sequence[int] | None = None, workers: int | None = None) -> None:
        if not dirs:
            raise ValueError("no DAgger rounds given")
        self.dirs = [Path(d) for d in dirs]
        self.horizon = int(horizon)
        self.future_frames = tuple(range(self.horizon)) if future_frames is None else tuple(future_frames)
        specs, keep, acts, fut, ep_states, seeds, instr = [], [], [], [], [], [], []
        self.manifests = []
        for d in self.dirs:
            m = json.loads((d / "manifest.json").read_text())
            if m.get("format") != FORMAT:
                raise ValueError(f"{d}: DAgger store format {m.get('format')!r}, expected {FORMAT}")
            if m["horizon"] < self.horizon or any(not 0 <= k < m["horizon"] for k in self.future_frames):
                raise ValueError(f"{d}: labels have horizon {m['horizon']}, the model needs {self.horizon}")
            self.manifests.append(m)
            with np.load(d / "rollouts.npz") as z:
                a = {k: z[k] for k in z.files}
            off = len(specs)
            for line in open(d / "episodes.jsonl"):
                specs.append(spec_from_json(json.loads(line)["spec"]))
            keep.append(a["keep"].astype(np.int64) + np.array([off, 0]))
            acts.append(a["actions"][:, : self.horizon])
            fut.append(a["future"])
            ep_states.extend(a["states"][e, : int(a["steps"][e]) + 1] for e in range(len(a["seed"])))
            seeds.extend(int(s) for s in a["seed"])
            instr.extend(int(i) for i in a["instruction"])
        self.specs = specs
        self.index = np.concatenate(keep)
        self.actions = np.concatenate(acts)
        self.future = np.concatenate(fut)
        self.states = ep_states
        self.seeds = np.array(seeds, np.int64)
        self.instruction = np.array(instr, np.int64)
        jobs = [(sp.track_spec, sp.look) for sp in specs]
        workers = workers or max(1, usable_cpus() - 1)
        if workers > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(workers) as pool:
                subs = list(pool.map(_sub_job, jobs, chunksize=max(1, len(jobs) // (workers * 4))))
        else:
            subs = [_sub_job(j) for j in jobs]
        self.backgrounds = [Background(None, sp.look, 64, SUPERSAMPLE, sub=s) for sp, s in zip(specs, subs)]

    def __len__(self) -> int:
        return len(self.index)

    def _pose(self, e: int, t: int) -> State:
        st = self.states[e]
        return pre_history(State(*(float(c) for c in st[0])), -t) if t < 0 else State(*(float(c) for c in st[t]))

    def __getitem__(self, i: int) -> dict:
        i = int(i)
        if not 0 <= i < len(self):
            raise IndexError(f"DAgger Window {i} out of range ({len(self)})")
        e, t = int(self.index[i, 0]), int(self.index[i, 1])
        bg, sp = self.backgrounds[e], self.specs[e]
        obs = np.stack([draw(bg, self._pose(e, t + o)) for o in OBS_OFFSETS])
        fut = np.stack([draw(bg, State(*(float(c) for c in self.future[i, k]))) for k in self.future_frames]) \
            if self.future_frames else np.empty((0, 64, 64, 3), np.uint8)
        s = self.states[e][t]
        lab = relative_labels(Track.of(sp.track_spec), float(s[0]), float(s[1]), float(s[2]), sp.direction)
        return {"obs_frames": obs, "speed_reading": np.float32(speed_reading(float(s[3]), int(self.seeds[e]), t)),
                "state_raw": np.array(s, np.float64), "labels": {"lateral_m": lab.lateral_m,
                                                                 "rel_heading": lab.rel_heading},
                "actions": self.actions[i].copy(), "future_frames": fut,
                "future_index": np.array(self.future_frames, np.int64), "instruction": self.instruction[e],
                "episode": np.int64(e), "t": np.int64(t), "seed": self.seeds[e]}


class DaggerSampler:
    """Uniform over DAgger Windows: a seeded permutation per pass, resumable (like `data.WindowSampler`)."""

    def __init__(self, n: int, *, seed: int, stream: int = 7) -> None:
        if n < 1:
            raise ValueError("no DAgger Windows to sample")
        self.n = n
        self.rng = np.random.default_rng([seed, stream])
        self._new_pass()
        self.passes = 0

    def _new_pass(self) -> None:
        self.pass_state = json.dumps(self.rng.bit_generator.state)
        self.perm = self.rng.permutation(self.n)
        self.pos = 0

    def indices(self, k: int) -> np.ndarray:
        out = []
        while k:
            if self.pos == self.n:
                self._new_pass()
                self.passes += 1
            m = min(k, self.n - self.pos)
            out.append(self.perm[self.pos : self.pos + m])
            self.pos += m
            k -= m
        return np.concatenate(out) if out else np.empty(0, np.int64)

    def get_state(self) -> str:
        return json.dumps({"pass_state": self.pass_state, "pos": self.pos, "passes": self.passes})

    def set_state(self, s: str) -> None:
        d = json.loads(s)
        self.rng.bit_generator.state = json.loads(d["pass_state"])
        self.pass_state = d["pass_state"]
        self.perm = self.rng.permutation(self.n)
        self.pos, self.passes = int(d["pos"]), int(d["passes"])


# -- CLI ------------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wam.dagger", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="drive one round of rollouts with a WAM and label them")
    c.add_argument("target", help="the WAM's Run directory (or Checkpoint name)")
    c.add_argument("--round", type=int, required=True)
    c.add_argument("--episodes", type=int, default=240)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--device", choices=("mps", "cuda", "cpu"))
    c.add_argument("--batch", type=int, help="episodes sampled per model call (default: all)")
    c.add_argument("--workers", type=int, help="label workers (default: usable CPUs − 1)")
    c.add_argument("--rollout-workers", type=int, help="rollout processes (default: usable CPUs − 1; 1 = in-process)")
    c.add_argument("--root", type=Path, default=CHECKPOINTS, help=argparse.SUPPRESS)
    i = sub.add_parser("info", help="summarise DAgger rounds")
    i.add_argument("dirs", type=Path, nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "collect":
        collect(a.target, a.round, a.episodes, a.out, device=a.device, batch=a.batch, workers=a.workers, root=a.root,
                rollout_workers=a.rollout_workers)
        return 0
    for d in a.dirs:
        m = json.loads((d / "manifest.json").read_text())
        print(f"{_rel(d)}: round {m['round']}, {m['episodes']} rollouts by {m['policy']}, crashes "
              f"{m['crash_rate']:.1%}, median crash Tick {m['median_crash_tick']:.0f}, {m['windows']:,} Windows "
              f"({m['kept_frac']:.0%} of visited Ticks), {m['device']}, {m['created']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
