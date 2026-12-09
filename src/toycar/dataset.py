"""Recorded expert episodes and training Windows: Dataset v2 (world v2 SPEC §7), and v1 data through the
same reader (Step 3 SPEC, `.scratch/step3-dataset/SPEC.md`).

    uv run python -m toycar.dataset record [--out data/step3-v2] [--workers K] [--force] [--format-version 1]
    uv run python -m toycar.dataset verify [DIR]
    uv run python -m toycar.dataset stats  [DIR]
    uv run python -m toycar.dataset cache  [DIR] [--split train] [--look train] [--workers K]
    uv run --group viz python -m toycar.dataset plot [DIR] [--split val] [--episode I --t T | --seed N]
                                                    [--approaching] [--look NAME] [--displace] [--zoom M] [--out window.png]

numpy only; matplotlib is imported lazily by `plot`.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import warnings
import zipfile
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import numpy as np

from . import __version__
from .env import CarEnv
from .expert import INSTRUCTIONS, Expert, ExpertParams, Instruction, recoverable, start_spec
from .look import (
    LOOK_PROBES,
    SAMPLER_VERSION,
    V1_COLOUR_PROBES,
    LookSpec,
    lift_render_params,
    look_set,
    v1_probe,
)
from .observe import OBS_OFFSETS, SPEED_BIAS, SPEED_NOISE, pre_history, speed_reading
from .physics import CAR_LENGTH, wrap
from .render import RGB, SUPERSAMPLE, Background, RenderParams, background, draw, render
from .state import Branch, Direction, State
from .track import (
    GEN,
    GENERATOR_VERSION,
    KEEP_CONVEX,
    TRACK_STRIDE,
    V1_TRACK,
    WORLD_M,
    Track,
    TrackParams,
    TrackSpec,
    draw_track,
    is_convex,
    relative_labels,
)

# -- recorded set (SPEC §7.1) ---------------------------------------------------------------
Split = Literal["train", "val", "test"]
SPLITS: tuple[Split, ...] = ("train", "val", "test")
SEED_BLOCKS: dict[Split, int] = {"train": 1_000_000, "val": 2_000_000, "test": 3_000_000}  # episode seed, as v1
LOOK_SEED_OFFSET = 10_000_000  # Look seed = episode seed + offset (dataset and closed loop alike)
LOOK_BLOCKS: dict[Split, int] = {sp: b + LOOK_SEED_OFFSET for sp, b in SEED_BLOCKS.items()}
TRACK_BLOCKS: dict[Split, int] = {"train": 1_000_000_000, "val": 2_000_000_000, "test": 3_000_000_000}
CLOSED_LOOP_TRACK_BLOCK = 9_000_000_000
KEYBOARD_TRACK_BLOCK = CLOSED_LOOP_TRACK_BLOCK + 900_000_000  # `toycar.drive --track-seed` (§18 C10)
PROBE_SEED_BLOCK = 4_000_000  # optional v1 wide_fork recordings (Step 10)
CLOSED_LOOP_SEED_BLOCK = 9_000_000  # Step 9 closed-loop evaluation; never recorded
DEFAULT_EPISODES: dict[Split, int] = {"train": 4800, "val": 600, "test": 600}
EPISODE_TICKS = 300
DIRECTIONS: tuple[Direction, ...] = ("cw", "ccw")  # index = integer id
COMBINATIONS: tuple[tuple[Instruction, Direction], ...] = tuple((i, d) for i in INSTRUCTIONS for d in DIRECTIONS)

EVAL_PICKS = 4096
EVAL_PICK_STREAMS = {"heldout_cells": 10, "train_cells": 11}
DISPLACE_LATERAL_M = 2.0  # Displaced Frames: δ_lat ~ U(±2 m), δ_θ ~ U(±30°), stream [seed, tick, 6] (§7.3)
DISPLACE_HEADING_DEG = 30.0
DISPLACE_STREAM = 6

DEFAULT_DIR = Path("data/step3-v2")
V1_DIR = Path("data/step3-v1")
DEFAULT_HORIZON = 16
FORMAT_VERSION = 2
FORMAT_VERSIONS = (1, 2)
SOURCE_FILES = ("render.py", "track.py", "look.py", "physics.py", "env.py", "expert.py", "observe.py")
V1_SOURCE_FILES = ("render.py", "track.py", "physics.py", "env.py", "expert.py")
OPEN_CHECK_EPISODES = 4
BACKGROUND_LRU = 64  # (episode, Look name) backgrounds kept per EpisodeSet
CACHE_CHECK_EPISODES = 8  # episodes hashed by the background disk cache's check (§7.8)

_BRANCH_ID: dict[Branch | None, int] = {None: -1, "outer": 0, "inner": 1}
_BRANCHES: tuple[Branch, ...] = ("outer", "inner")
_LABEL_KEYS = ("lateral_m", "rel_heading", "branch", "curvature_ahead")

# -- v1 visual randomisation (Step 3 SPEC §3.1): v1 recordings and the v1 closed-loop sets ---------
COLOUR_FIELDS = ("grass", "road", "kerb", "body", "nose")  # order is part of the contract
BRIGHTNESS_RANGE = (0.85, 1.15)
CHANNEL_OFFSET = 10.0


def sample_render_params(seed: int) -> RenderParams:
    """v1 per-episode colour jitter from the visual stream [seed, 3]."""
    rng = np.random.default_rng([seed, 3])
    colours = {}
    for name in COLOUR_FIELDS:
        default = getattr(RenderParams(), name)
        b = rng.uniform(*BRIGHTNESS_RANGE)
        colours[name] = tuple(
            int(np.clip(round(c * b + rng.uniform(-CHANNEL_OFFSET, CHANNEL_OFFSET)), 0, 255)) for c in default
        )
    return RenderParams(**colours)


# -- v1 Probes (Step 3 SPEC §3.2): the v1 closed-loop conditions -----------------------------------
@dataclass(frozen=True)
class Probe:
    name: str
    colours: dict[str, RGB | str]  # field → RGB, or the name of another field of the same episode to copy
    track_params: TrackParams | None  # None = default Track

    def apply(self, rp: RenderParams) -> RenderParams:
        new = {f: (getattr(rp, v) if isinstance(v, str) else tuple(v)) for f, v in self.colours.items()}
        return dataclasses.replace(rp, **new)


PROBES: dict[str, Probe] = {
    "brown_grass": Probe("brown_grass", {"grass": (120, 100, 50)}, None),
    "light_road": Probe("light_road", {"road": (140, 140, 145)}, None),
    "blue_car": Probe("blue_car", {"body": (40, 80, 220)}, None),
    "no_kerb": Probe("no_kerb", {"kerb": "road"}, None),
    "wide_fork": Probe("wide_fork", {}, TrackParams(bulge_m=7.0)),
}


def _rp_to_array(rp: RenderParams) -> np.ndarray:
    return np.array([getattr(rp, f) for f in COLOUR_FIELDS], dtype=np.uint8)


def _rp_from_array(a: np.ndarray) -> RenderParams:
    return RenderParams(**{f: tuple(int(c) for c in a[j]) for j, f in enumerate(COLOUR_FIELDS)})


def look_names(version: int = FORMAT_VERSION) -> tuple[str, ...]:
    """Every name `EpisodeSet.look` accepts for data of this format version."""
    if version == 1:
        return ("train", *V1_COLOUR_PROBES)
    return ("train", "heldout", *LOOK_PROBES, *V1_COLOUR_PROBES)


# -- recording one episode (SPEC §7.6) --------------------------------------------------------
_PER_TICK = ("states", "clean", "executed", "perturbed", "planned_branch", "station_m", "branch")


def _drive(env: CarEnv, expert: Expert, state: State, info, T: int, look, where: str) -> dict:
    """Run the Expert for T Ticks; the per-Tick arrays, the Frame hash under `look` and the Passages."""
    track = env.track
    states = np.empty((T + 1, 4), np.float64)
    clean = np.empty((T, 2), np.float32)
    executed = np.empty((T, 2), np.float32)
    perturbed = np.empty(T, bool)
    planned = np.empty(T, np.int8)
    station = np.empty(T + 1, np.float32)
    branch = np.empty(T + 1, np.int8)
    bg = background(track, look) if isinstance(look, LookSpec) else None
    h = hashlib.sha256()
    passages: list[int] = []

    def put(t: int, s: State, inf) -> None:
        states[t] = (s.x, s.y, s.theta, s.v)
        station[t] = inf.station_m
        branch[t] = _BRANCH_ID[inf.branch]
        h.update((draw(bg, s) if bg is not None else render(s, track, look)).tobytes())

    put(0, state, info)
    r = None
    for t in range(T):
        a = expert.act(state, info)
        clean[t] = a.clean
        executed[t] = a.executed
        perturbed[t] = a.perturbed
        planned[t] = _BRANCH_ID[expert.planned_branch]
        prev_passages = info.passages
        r = env.step(a.executed)
        state, info = r.state, r.info
        put(t + 1, state, info)
        if info.passages > prev_passages:
            passages.append(_BRANCH_ID[info.last_branch])
        if r.terminated:
            raise RuntimeError(f"expert crashed while recording: {where}, tick {t + 1}")
    assert r is not None and r.truncated and info.steps == T, (where, info)
    return {"states": states, "clean": clean, "executed": executed, "perturbed": perturbed,
            "planned_branch": planned, "station_m": station, "branch": branch,
            "frames_sha256": h.hexdigest(), "passages": passages}


def episode_specs(split: Split, k: int) -> tuple[TrackSpec, dict]:
    """Episode k's Track spec and Look set (train Look, the 8 Probe Looks, the `heldout` name)."""
    spec = draw_track(TRACK_BLOCKS[split], k)
    return spec, look_set(LOOK_BLOCKS[split] + k, Track.of(spec))


def _record_episode(job: tuple[Split, int, int]) -> dict:
    """Pure function of (split, k, length): episode k's arrays, specs and bookkeeping (SPEC §7.6)."""
    split, k, T = job
    seed = SEED_BLOCKS[split] + k
    instruction, direction = COMBINATIONS[k % len(COMBINATIONS)]
    spec, looks = episode_specs(split, k)
    track = Track.of(spec)
    env = CarEnv(track=track, look=looks["train"], max_steps=T)
    state, info = env.reset(seed, start_spec(instruction, direction), accept=recoverable(track))
    expert = Expert(track, instruction, ExpertParams())
    expert.reset(seed, state, info)
    where = (f"split {split}, k {k}, seed {seed}, track_seed {spec.seed}, "
             f"instruction {instruction}, direction {direction}")
    out = _drive(env, expert, state, info, T, looks["train"], where)
    out.update({
        "k": k, "seed": seed, "track_seed": spec.seed, "look_seed": LOOK_BLOCKS[split] + k,
        "instruction": INSTRUCTIONS.index(instruction), "direction": DIRECTIONS.index(direction),
        "start_route": -1 if instruction == "any" else _BRANCH_ID[instruction],
        "length": T, "start_redraws": env.start_redraws,
        "specs": _specs_json(spec, looks),
        "attempts": spec.seed - (TRACK_BLOCKS[split] + k * TRACK_STRIDE) + 1,
    })
    return out


def _record_episode_v1(job: tuple[Split, int, int]) -> dict:
    """Step 3's recorder (format 1): the v1 Track, v1 colour jitter, no Recoverable-start check."""
    split, k, T = job
    seed = SEED_BLOCKS[split] + k
    instruction, direction = COMBINATIONS[k % len(COMBINATIONS)]
    rp = sample_render_params(seed)
    env = CarEnv(track=Track.of(V1_TRACK), max_steps=T)
    state, info = env.reset(seed, start_spec(instruction, direction), look=rp)
    expert = Expert(env.track, instruction, ExpertParams())
    expert.reset(seed, state, info)
    out = _drive(env, expert, state, info, T, rp,
                 f"split {split}, k {k}, seed {seed}, instruction {instruction}, direction {direction}")
    out.update({
        "k": k, "seed": seed,
        "instruction": INSTRUCTIONS.index(instruction), "direction": DIRECTIONS.index(direction),
        "start_route": -1 if instruction == "any" else _BRANCH_ID[instruction],
        "length": T, "render_params": _rp_to_array(rp),
    })
    return out


def _specs_json(spec: TrackSpec, looks: Mapping) -> dict:
    return {"track": spec.to_json(),
            "looks": {n: (v if isinstance(v, str) else v.to_json()) for n, v in looks.items()}}


def _specs_line(d: dict) -> str:
    return json.dumps(d, separators=(",", ":")) + "\n"


def _parse_specs(d: dict) -> tuple[TrackSpec, dict]:
    looks = {n: (v if isinstance(v, str) else LookSpec.from_json(v)) for n, v in d["looks"].items()}
    return TrackSpec.from_json(d["track"]), looks


_PER_EPISODE_V2: dict[str, type] = {
    "k": np.int32, "seed": np.int64, "track_seed": np.int64, "look_seed": np.int64, "instruction": np.int8,
    "direction": np.int8, "start_route": np.int8, "length": np.int32, "start_redraws": np.int16,
}
_PER_EPISODE_V1: dict[str, type] = {
    "k": np.int32, "seed": np.int64, "instruction": np.int8, "direction": np.int8, "start_route": np.int8,
    "length": np.int32,
}


def _stack(results: Sequence[dict], T: int, version: int) -> dict[str, np.ndarray]:
    E = len(results)
    if E == 0:
        shapes = {"states": ((0, T + 1, 4), np.float64), "clean": ((0, T, 2), np.float32),
                  "executed": ((0, T, 2), np.float32), "perturbed": ((0, T), bool),
                  "planned_branch": ((0, T), np.int8), "station_m": ((0, T + 1), np.float32),
                  "branch": ((0, T + 1), np.int8)}
        out = {n: np.empty(s, d) for n, (s, d) in shapes.items()}
    else:
        out = {n: np.stack([r[n] for r in results]) for n in _PER_TICK}
    for n, dt in (_PER_EPISODE_V2 if version == 2 else _PER_EPISODE_V1).items():
        out[n] = np.array([r[n] for r in results], dt)
    if version == 1:
        out["render_params"] = np.array([r["render_params"] for r in results], np.uint8).reshape(E, len(COLOUR_FIELDS), 3)
    out["frames_sha256"] = np.array([r["frames_sha256"] for r in results], "<U64")
    return out


def _save_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """Same layout as `np.savez` (uncompressed, no pickle) but with fixed zip timestamps,
    so the bytes don't depend on when the file was written."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, arr in arrays.items():
            zi = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            with zf.open(zi, "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(arr), allow_pickle=False)


# -- Window index (Step 3 SPEC §6.2) ----------------------------------------------------------
def _window_index(
    perturbed: np.ndarray, branch: np.ndarray, length: np.ndarray, horizon: int, clean_future: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(index (N, 2) int32, approaches_section (N,), in_section (N,)), vectorised over episodes."""
    E, T = perturbed.shape
    P = T - horizon + 1
    if E == 0 or P <= 0:
        return np.empty((0, 2), np.int32), np.empty(0, bool), np.empty(0, bool)
    ts = np.arange(P)
    valid = ts[None, :] <= (length[:, None] - horizon)
    if clean_future:
        c = np.concatenate([np.zeros((E, 1), np.int64), np.cumsum(perturbed, axis=1)], axis=1)
        valid &= (c[:, horizon : horizon + P] - c[:, :P]) == 0
    e, t = np.nonzero(valid)
    in_sec = branch != -1
    cs = np.concatenate([np.zeros((E, 1), np.int64), np.cumsum(in_sec, axis=1)], axis=1)
    ahead = cs[e, t + horizon + 1] - cs[e, t + 1]  # count over branch[t+1 … t+H]
    here = in_sec[e, t]
    return np.stack([e, t], axis=1).astype(np.int32), (~here) & (ahead > 0), here


# -- manifest (SPEC §7.5) ---------------------------------------------------------------------
def _source_hashes(names: Sequence[str] = SOURCE_FILES) -> dict[str, str]:
    pkg = Path(__file__).parent
    return {name: hashlib.sha256((pkg / name).read_bytes()).hexdigest() for name in names if (pkg / name).exists()}


def _git_info() -> tuple[str | None, bool | None]:
    pkg = Path(__file__).parent
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=pkg, capture_output=True, text=True, check=True)
        status = subprocess.run(["git", "status", "--porcelain"], cwd=pkg, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return commit.stdout.strip(), bool(status.stdout.strip())


def _jsonable(obj):
    if dataclasses.is_dataclass(obj):
        return {f.name: _jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, tuple):
        return [_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    return obj


def _summary(arrays: Mapping[Split, dict[str, np.ndarray]], passages: Mapping[Split, list[list[int]]]) -> dict:
    def outer_fraction(splits: Sequence[Split]) -> float | None:
        scored: list[int] = []
        for sp in splits:
            a = arrays[sp]
            for i, ps in enumerate(passages[sp]):
                if INSTRUCTIONS[a["instruction"][i]] == "any":
                    scored += ps[1:] if a["branch"][i, 0] != -1 else ps
        return sum(b == 0 for b in scored) / len(scored) if scored else None

    per_split: dict = {}
    combos: dict = {}
    tot_ticks = tot_pert = tot_win = tot_appr = 0
    for sp in SPLITS:
        a = arrays[sp]
        idx, appr, _ = _window_index(a["perturbed"], a["branch"], a["length"], DEFAULT_HORIZON, True)
        ticks = int(a["length"].sum())
        pert = int(a["perturbed"].sum())
        per_split[sp] = {
            "episodes": len(a["k"]), "ticks": ticks, "windows": len(idx),
            "perturbed_fraction": pert / ticks if ticks else None,
            "approaches_section_fraction": float(appr.mean()) if len(idx) else None,
            "any_outer_fraction": outer_fraction([sp]),
        }
        tot_ticks, tot_pert, tot_win, tot_appr = tot_ticks + ticks, tot_pert + pert, tot_win + len(idx), tot_appr + int(appr.sum())
        win_per_ep = np.bincount(idx[:, 0], minlength=len(a["k"]))
        combos[sp] = {}
        for ci, (ins, d) in enumerate(COMBINATIONS):
            m = (a["instruction"] == INSTRUCTIONS.index(ins)) & (a["direction"] == DIRECTIONS.index(d))
            combos[sp][f"{ins}/{d}"] = {"episodes": int(m.sum()), "windows": int(win_per_ep[m].sum())}
    return {
        "horizon": DEFAULT_HORIZON, "clean_future": True,
        "splits": per_split,
        "combinations": combos,
        "any_outer_fraction": outer_fraction(SPLITS),
        "perturbed_fraction": tot_pert / tot_ticks if tot_ticks else None,
        "approaches_section_fraction": tot_appr / tot_win if tot_win else None,
    }


def _track_summary(results: Mapping[Split, list[dict]], arrays: Mapping[Split, dict[str, np.ndarray]]) -> dict:
    """Track and Look summaries of a v2 recording (SPEC §7.5)."""
    per_split: dict = {}
    lengths: list[float] = []
    ks: list[int] = []
    concave = 0
    heldout = dict.fromkeys(LOOK_PROBES, 0)
    for sp in SPLITS:
        rs = results[sp]
        att = np.array([r["attempts"] for r in rs], np.int64)
        red = arrays[sp]["start_redraws"].astype(np.int64)
        per_split[sp] = {
            "track_attempts": {"mean": float(att.mean()) if len(att) else None, "max": int(att.max()) if len(att) else None},
            "start_redraws": {"total": int(red.sum()), "max": int(red.max()) if len(red) else None},
        }
        for r in rs:
            spec, looks = _parse_specs(r["specs"])
            lengths.append(Track.of(spec).length_m)
            ks.append(sum(1 for p in spec.tail if p[0] == "arc"))
            concave += not is_convex(spec)
            heldout[looks["heldout"]] += 1
    n = len(lengths)
    hist_l = {"edges_m": [], "counts": []}
    if n:
        lo, hi = 10 * math.floor(min(lengths) / 10), 10 * math.ceil(max(lengths) / 10 + 1e-9)
        counts, edges = np.histogram(lengths, bins=np.arange(lo, hi + 10, 10))
        hist_l = {"edges_m": [float(e) for e in edges], "counts": [int(c) for c in counts]}
    return {
        "splits": per_split,
        "route_length_m": hist_l,
        "corners_k": {str(k): ks.count(k) for k in range(GEN["K"][0], GEN["K"][1] + 1)},
        "concave_share": concave / n if n else None,
        "heldout_probes": heldout,
    }


def _manifest(episodes: Mapping[Split, int], length: int, arrays, passages, version: int,
              results: Mapping[Split, list[dict]] | None = None) -> dict:
    commit, dirty = _git_info()
    m = {
        "format_version": version,
        "toycar_version": __version__,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "created": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "source_sha256": _source_hashes(SOURCE_FILES if version == 2 else V1_SOURCE_FILES),
        "episode_ticks": length,
        "episodes": {sp: int(episodes[sp]) for sp in SPLITS},
        "seed_blocks": dict(SEED_BLOCKS),
        "combinations": {"list": [list(c) for c in COMBINATIONS], "rule": "k mod 6"},
    }
    if version == 1:
        m.update({
            "start_rule": "start_spec(instruction, direction)",
            "expert_params": _jsonable(ExpertParams()),
            "track_params": _jsonable(TrackParams()),
            "render_defaults": _jsonable(RenderParams()),
            "colour_jitter": {
                "fields": list(COLOUR_FIELDS), "brightness_range": list(BRIGHTNESS_RANGE),
                "channel_offset": CHANNEL_OFFSET, "stream": ["seed", 3],
            },
            "summary": _summary(arrays, passages),
        })
        return m
    assert results is not None
    m.update({
        "track_blocks": dict(TRACK_BLOCKS),
        "look_blocks": dict(LOOK_BLOCKS),
        "look_seed_offset": LOOK_SEED_OFFSET,
        "track_stride": TRACK_STRIDE,
        "generator_version": GENERATOR_VERSION,
        "gen_config": {"GEN": _jsonable(GEN), "KEEP_CONVEX": KEEP_CONVEX},
        "look_sampler_version": SAMPLER_VERSION,
        "start_rule": {"start": "start_spec(instruction, direction)", "accept": "recoverable"},
        "expert_params": _jsonable(ExpertParams()),
        "eval_pick_streams": dict(EVAL_PICK_STREAMS),
        "displacement": {"lateral_m": DISPLACE_LATERAL_M, "heading_deg": DISPLACE_HEADING_DEG,
                         "stream": f"[seed, tick, {DISPLACE_STREAM}]"},
        "speed_sensor": {"noise": SPEED_NOISE, "bias": list(SPEED_BIAS), "streams": ["[seed, 7]", "[seed, tick, 8]"]},
        "summary": {**_summary(arrays, passages), "tracks": _track_summary(results, arrays)},
    })
    return m


# -- recording the dataset (SPEC §7.6) --------------------------------------------------------
def record(
    out: str | Path,
    *,
    episodes: Mapping[Split, int] = DEFAULT_EPISODES,
    length: int = EPISODE_TICKS,
    workers: int | None = None,
    force: bool = False,
    progress: bool = False,
    format_version: int = FORMAT_VERSION,
) -> Path:
    """Record every Split into `out` (atomically, via `out.tmp`). Returns `out`.

    `format_version=1` records Step 3's v1 layout (the v1 Track and colour jitter), kept for tests and
    the frozen v1 artifacts; Dataset v2 is the default."""
    out = Path(out)
    if format_version not in FORMAT_VERSIONS:
        raise ValueError(f"format_version must be one of {FORMAT_VERSIONS}, got {format_version!r}")
    unknown = set(episodes) - set(SPLITS)
    if unknown:
        raise ValueError(f"unknown splits {sorted(unknown)}")
    counts = {sp: int(episodes.get(sp, 0)) for sp in SPLITS}
    if any(n < 0 for n in counts.values()):
        raise ValueError(f"episode counts must be >= 0, got {counts}")
    if length < 1:
        raise ValueError(f"length must be >= 1, got {length}")
    if out.exists() and not force:
        raise FileExistsError(f"{out} exists; pass force=True (--force) to replace it")
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)

    fn = _record_episode if format_version == 2 else _record_episode_v1
    jobs = [(sp, k, length) for sp in SPLITS for k in range(counts[sp])]
    workers = workers or os.cpu_count() or 1
    t0 = time.time()
    try:
        tmp.mkdir(parents=True)
        results: dict[Split, list[dict]] = {sp: [] for sp in SPLITS}
        pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 and len(jobs) > 1 else None
        try:
            it = (pool.map(fn, jobs, chunksize=max(1, len(jobs) // (workers * 16))) if pool else map(fn, jobs))
            done = {sp: 0 for sp in SPLITS}
            for n, res in enumerate(it, 1):
                sp = next(s for s in SPLITS if done[s] < counts[s])
                results[sp].append(res)
                done[sp] += 1
                if progress and (n % 100 == 0 or n == len(jobs)):
                    el = time.time() - t0
                    print(f"  {n}/{len(jobs)} episodes  {el:.0f} s  ETA {el / n * (len(jobs) - n):.0f} s", flush=True)
        finally:
            if pool:
                pool.shutdown(cancel_futures=True)

        arrays = {sp: _stack(results[sp], length, format_version) for sp in SPLITS}
        passages = {sp: [r["passages"] for r in results[sp]] for sp in SPLITS}
        for sp in SPLITS:
            _save_npz(tmp / f"{sp}.npz", arrays[sp])
            if format_version == 2:
                (tmp / f"{sp}_specs.jsonl").write_text("".join(_specs_line(r["specs"]) for r in results[sp]))
        manifest = _manifest(counts, length, arrays, passages, format_version, results)
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if out.exists():
            shutil.rmtree(out)
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out


# -- loading (SPEC §7.7) ----------------------------------------------------------------------
@dataclass(frozen=True)
class Episode:
    split: Split
    index: int
    k: int
    seed: int
    track_seed: int  # −1 for v1 data
    look_seed: int  # −1 for v1 data
    instruction: Instruction
    direction: Direction
    start_route: Branch | None
    length: int
    start_redraws: int
    track_spec: TrackSpec
    look: LookSpec  # the episode's `train` Look
    states: np.ndarray
    clean: np.ndarray
    executed: np.ndarray
    perturbed: np.ndarray
    planned_branch: np.ndarray
    station_m: np.ndarray
    branch: np.ndarray
    frames_sha256: str


def _state(row: np.ndarray) -> State:
    return State(float(row[0]), float(row[1]), float(row[2]), float(row[3]))


def _cache_rows(E: int) -> list[int]:
    """The episodes the background disk cache's check hashes: evenly spread, both ends included."""
    return sorted({int(round(x)) for x in np.linspace(0, E - 1, min(CACHE_CHECK_EPISODES, E))}) if E else []


def _sub_sha(sub: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(sub).tobytes()).hexdigest()


def _sub_job(job: tuple[TrackSpec, LookSpec]) -> np.ndarray:
    spec, look = job
    return np.asarray(Background(spec, look, 64, SUPERSAMPLE).sub)


class EpisodeSet:
    """One Split: the stored arrays, fully in RAM, and per-episode Track and Look specs."""

    def __init__(self, name: Split, arrays: dict[str, np.ndarray], specs: Sequence[tuple[TrackSpec, dict]],
                 version: int = FORMAT_VERSION, path: Path | None = None, created: str | None = None) -> None:
        self.name: Split = name
        self.arrays = arrays
        self.version = version
        self.path = path  # the dataset directory, for the background disk cache
        self.created = created
        self._specs = list(specs)
        self._bg: OrderedDict[tuple[int, str], Background] = OrderedDict()
        self._disk: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.arrays["k"])

    def _check(self, i: int) -> int:
        if not isinstance(i, (int, np.integer)) or not 0 <= i < len(self):
            raise IndexError(f"episode {i} out of range for split {self.name} ({len(self)} episodes)")
        return int(i)

    def _ticks(self, i: int, ticks: Sequence[int] | None, lo: int | None = 0) -> list[int]:
        """Validated ticks of episode i: default 0 … length; `lo=None` allows the Pre-history (< 0)."""
        n = int(self.arrays["length"][i]) + 1
        ticks = range(n) if ticks is None else [int(t) for t in np.asarray(ticks).ravel()]
        for t in ticks:
            if t >= n or (lo is not None and t < lo):
                raise IndexError(f"tick {t} out of range [{'…' if lo is None else lo}, {n}) for episode {i}")
        return list(ticks)

    # -- per-episode specs -----------------------------------------------------------------------
    def track_spec(self, i: int) -> TrackSpec:
        return self._specs[self._check(i)][0]

    def track(self, i: int) -> Track:
        """Episode i's Track, built from its spec (shared through the spec-keyed `Track.of` cache)."""
        return Track.of(self.track_spec(i))

    def look(self, i: int, name: str = "train") -> LookSpec:
        """Episode i's Look `name`: "train", "heldout", a Look Probe, or a v1 colour Probe (on `train`)."""
        looks = self._specs[self._check(i)][1]
        if name == "wide_fork":
            raise ValueError("wide_fork is a Track, not a Look; it needs closed-loop runs or a new recording")
        if name in V1_COLOUR_PROBES:
            return v1_probe(name, looks["train"])
        if name == "heldout":
            if "heldout" not in looks:
                raise ValueError(f"v1 data has no held-out Look (split {self.name}, episode {i})")
            return looks[looks["heldout"]]
        if name in looks:
            return looks[name]
        if name in LOOK_PROBES:
            raise ValueError(f"v1 data has no Look Probe {name!r}; known here: {list(look_names(self.version))}")
        raise ValueError(f"unknown Look {name!r}; known: {list(look_names(self.version))}")

    def episode(self, i: int) -> Episode:
        i = self._check(i)
        a = self.arrays
        sr = int(a["start_route"][i])
        v2 = self.version == 2
        return Episode(
            split=self.name, index=i, k=int(a["k"][i]), seed=int(a["seed"][i]),
            track_seed=int(a["track_seed"][i]) if v2 else -1, look_seed=int(a["look_seed"][i]) if v2 else -1,
            instruction=INSTRUCTIONS[a["instruction"][i]], direction=DIRECTIONS[a["direction"][i]],
            start_route=None if sr < 0 else _BRANCHES[sr], length=int(a["length"][i]),
            start_redraws=int(a["start_redraws"][i]) if v2 else 0,
            track_spec=self.track_spec(i), look=self.look(i),
            **{n: a[n][i] for n in _PER_TICK},
            frames_sha256=str(a["frames_sha256"][i]),
        )

    def direction(self, i: int) -> Direction:
        return DIRECTIONS[int(self.arrays["direction"][self._check(i)])]

    # -- poses -----------------------------------------------------------------------------------
    def _displaced(self, i: int, t: int, row: np.ndarray) -> np.ndarray:
        """The recorded pose at (i, t) moved off the line (SPEC §7.3): δ_lat along the nearest Route's
        right-hand (cw) normal at the projection, then θ += δ_θ."""
        rng = np.random.default_rng([int(self.arrays["seed"][i]), t, DISPLACE_STREAM])
        d_lat = rng.uniform(-DISPLACE_LATERAL_M, DISPLACE_LATERAL_M)
        d_th = math.radians(rng.uniform(-DISPLACE_HEADING_DEG, DISPLACE_HEADING_DEG))
        track = self.track(i)
        x, y, th, v = (float(c) for c in row)
        name, proj = track.nearest(x, y)
        _, _, phi = track.route(name).pose_at(proj.station_m)
        return np.array([x - d_lat * math.sin(phi), y + d_lat * math.cos(phi), wrap(th + d_th), v])

    def poses(self, i: int, ticks: Sequence[int] | None = None, displace: bool = False) -> np.ndarray:
        """(n, 4) float64 (x, y, θ, v) at `ticks`: recorded States, the Pre-history for ticks < 0, or
        Displaced poses (`displace=True`, ticks ≥ 0)."""
        i = self._check(i)
        ticks = self._ticks(i, ticks, lo=0 if displace else None)
        st = self.arrays["states"][i]
        out = np.empty((len(ticks), 4), np.float64)
        for j, t in enumerate(ticks):
            if t < 0:
                p = pre_history(_state(st[0]), -t)
                out[j] = (p.x, p.y, p.theta, p.v)
            elif displace:
                out[j] = self._displaced(i, t, st[t])
            else:
                out[j] = st[t]
        return out

    # -- Frames ----------------------------------------------------------------------------------
    def background(self, i: int, look: str = "train") -> Background:
        """Episode i's background under Look `look`: a mapped disk cache row if there is one, else built.
        LRU over BACKGROUND_LRU (episode, Look name) pairs."""
        key = (self._check(i), look)
        bg = self._bg.get(key)
        if bg is not None:
            self._bg.move_to_end(key)
            return bg
        spec = self.look(i, look)
        disk = self._disk.get(look)
        bg = Background(None, spec, 64, SUPERSAMPLE, sub=disk[i]) if disk is not None \
            else background(self.track(i), spec)
        self._bg[key] = bg
        if len(self._bg) > BACKGROUND_LRU:
            self._bg.popitem(last=False)
        return bg

    def frames(self, i: int, ticks: Sequence[int] | None = None, look: str = "train",
               displace: bool = False) -> np.ndarray:
        """Re-rendered Frames of episode i: (n, 64, 64, 3) uint8, default all ticks 0 … length.
        Ticks < 0 are the Pre-history; `displace=True` renders Displaced Frames (ticks ≥ 0)."""
        poses = self.poses(i, ticks, displace)
        bg = self.background(i, look)
        out = np.empty((len(poses), 64, 64, 3), np.uint8)
        for j, p in enumerate(poses):
            out[j] = draw(bg, _state(p))
        return out

    def frames_hash(self, i: int) -> str:
        """SHA-256 of all length + 1 Frames under the `train` Look, in tick order."""
        h = hashlib.sha256()
        for f in self.frames(i):
            h.update(f.tobytes())
        return h.hexdigest()

    # -- labels and the speed reading ------------------------------------------------------------
    def labels(self, i: int, ticks: Sequence[int] | None = None, displace: bool = False) -> dict[str, np.ndarray]:
        """Track-relative labels (SPEC §6) at `ticks` (≥ 0), plus the pose they were computed at: `x`,
        `y`, `theta`. With `displace=True` everything is at the Displaced pose."""
        poses = self.poses(i, self._ticks(self._check(i), ticks), displace)
        track, d = self.track(i), self.direction(i)
        rows = [relative_labels(track, float(x), float(y), float(th), d) for x, y, th, _ in poses]
        return {
            "lateral_m": np.array([r.lateral_m for r in rows], np.float64),
            "rel_heading": np.array([r.rel_heading for r in rows], np.float64),
            "branch": np.array([r.branch for r in rows], np.int8),
            "curvature_ahead": np.array([r.curvature_ahead for r in rows], np.float64),
            "station_m": np.array([r.station_m for r in rows], np.float64),
            "x": poses[:, 0].copy(), "y": poses[:, 1].copy(), "theta": poses[:, 2].copy(),
        }

    def speed_reading(self, i: int, ticks: Sequence[int] | None = None) -> np.ndarray:
        """(n,) float32 wheel-speed readings at `ticks` (≥ 0) (SPEC §5.3)."""
        i = self._check(i)
        ticks = np.array(self._ticks(i, ticks), np.int64)
        v = self.arrays["states"][i, ticks, 3]
        return np.atleast_1d(speed_reading(v, int(self.arrays["seed"][i]), ticks)).astype(np.float32)

    # -- Windows and picks -----------------------------------------------------------------------
    def windows(
        self,
        *,
        horizon: int = DEFAULT_HORIZON,
        future_frames: Sequence[int] | None = None,
        clean_future: bool = True,
        look: str = "train",
    ) -> Windows:
        T = self.arrays["perturbed"].shape[1]
        if not isinstance(horizon, (int, np.integer)) or not 1 <= horizon <= T:
            raise ValueError(f"horizon must be in [1, {T}], got {horizon}")
        horizon = int(horizon)
        if future_frames is None:
            ff = tuple(range(horizon))
        else:
            ff = tuple(int(k) for k in future_frames)
            if any(not 0 <= k < horizon for k in ff):
                raise ValueError(f"future_frames entries must be in [0, {horizon - 1}], got {ff}")
            if len(set(ff)) != len(ff):
                raise ValueError(f"future_frames entries must be distinct, got {ff}")
            ff = tuple(sorted(ff))
        if len(self):
            self.look(0, look)  # validates the name
        elif look not in look_names(self.version):
            raise ValueError(f"unknown Look {look!r}")
        a = self.arrays
        index, appr, in_sec = _window_index(a["perturbed"], a["branch"], a["length"], horizon, clean_future)
        return Windows(self, horizon, ff, clean_future, look, index, appr, in_sec)

    def eval_subset(self, n: int = 2048, **window_kwargs) -> Windows:
        """Fixed subset: n spread evenly over episodes, drawn with stream [seed, 4] (Step 3 SPEC §6.4)."""
        w = self.windows(**window_kwargs)
        E = len(self)
        if E == 0 or n <= 0:
            return w.subset(np.empty(0, np.int64))
        starts = np.searchsorted(w.index[:, 0], np.arange(E + 1))
        picks = []
        for i in range(E):
            lo, hi = int(starts[i]), int(starts[i + 1])
            quota = min(n // E + (1 if i < n % E else 0), hi - lo)
            if quota == 0:
                continue
            rng = np.random.default_rng([int(self.arrays["seed"][i]), 4])
            picks.append(lo + np.sort(rng.choice(hi - lo, size=quota, replace=False)))
        return w.subset(np.concatenate(picks) if picks else np.empty(0, np.int64))

    def eval_picks(self, n: int = EVAL_PICKS, stream: int = EVAL_PICK_STREAMS["heldout_cells"]) -> np.ndarray:
        """(n, 2) int32 (episode, tick) readout picks (SPEC §7.4): pick j goes to episode ⌊j·E/n⌋; each
        episode's ticks are drawn without replacement from [0, T] with [seed_i, stream], then sorted."""
        E = len(self)
        if n < 0 or (n and not E):
            raise ValueError(f"cannot draw {n} picks from {E} episodes")
        ep = (np.arange(n, dtype=np.int64) * E) // max(n, 1)
        out = np.empty((n, 2), np.int32)
        out[:, 0] = ep
        for i in np.unique(ep):
            rows = np.nonzero(ep == i)[0]
            T1 = int(self.arrays["length"][i]) + 1
            if len(rows) > T1:
                raise ValueError(f"episode {i} needs {len(rows)} picks but has only {T1} ticks")
            rng = np.random.default_rng([int(self.arrays["seed"][i]), int(stream)])
            out[rows, 1] = np.sort(rng.choice(T1, size=len(rows), replace=False))
        return out

    # -- the background disk cache (SPEC §7.8) ---------------------------------------------------
    def _cache_paths(self, look: str) -> tuple[Path, Path]:
        if self.path is None:
            raise ValueError("this EpisodeSet has no dataset directory for a disk cache")
        d = self.path / "cache"
        return d / f"bg_{self.name}_{look}.npy", d / f"bg_{self.name}_{look}.json"

    def _cache_expect(self, look: str) -> dict:
        rows = _cache_rows(len(self))
        return {"split": self.name, "look": look, "created": self.created, "shape": [len(self), 256, 256, 3],
                "episodes": rows, "sha256": [_sub_sha(_sub_job((self.track_spec(i), self.look(i, look)))) for i in rows]}

    def _cache_valid(self, look: str, expect: dict) -> bool:
        npy, meta = self._cache_paths(look)
        if not (npy.exists() and meta.exists()):
            return False
        try:
            if json.loads(meta.read_text()) != expect:
                return False
            arr = np.load(npy, mmap_mode="r")
        except (OSError, ValueError):
            return False
        if list(arr.shape) != expect["shape"] or arr.dtype != np.uint8:
            return False
        return all(_sub_sha(arr[i]) == h for i, h in zip(expect["episodes"], expect["sha256"]))

    def build_background_cache(self, look: str = "train", workers: int | None = None, progress: bool = False) -> Path:
        """Write cache/bg_{split}_{look}.npy, (E, 256, 256, 3) uint8 sub-pixel backgrounds in episode order."""
        npy, meta = self._cache_paths(look)
        npy.parent.mkdir(parents=True, exist_ok=True)
        tmp = npy.with_name(npy.stem + ".tmp.npy")
        E = len(self)
        arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(E, 256, 256, 3))
        jobs = [(self.track_spec(i), self.look(i, look)) for i in range(E)]
        workers = workers or os.cpu_count() or 1
        t0 = time.time()
        pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 and E > 1 else None
        try:
            it = pool.map(_sub_job, jobs, chunksize=max(1, E // (workers * 16))) if pool else map(_sub_job, jobs)
            for i, sub in enumerate(it):
                arr[i] = sub
                if progress and ((i + 1) % 200 == 0 or i + 1 == E):
                    el = time.time() - t0
                    print(f"  {i + 1}/{E} backgrounds  {el:.0f} s  ETA {el / (i + 1) * (E - i - 1):.0f} s", flush=True)
        finally:
            if pool:
                pool.shutdown(cancel_futures=True)
        arr.flush()
        del arr
        tmp.replace(npy)
        meta.write_text(json.dumps(self._cache_expect(look)) + "\n")
        return npy

    def background_cache(self, look: str = "train", build: bool = True, workers: int | None = None) -> np.ndarray:
        """Map the background disk cache for `look` (read-only memmap); `frames` and `windows` then render
        from it. A missing or mismatching cache is built (`build=True`) or raises ValueError."""
        if look not in self._disk:
            expect = self._cache_expect(look)
            if not self._cache_valid(look, expect):
                if not build:
                    raise ValueError(f"no valid background cache for split {self.name}, Look {look!r}")
                self.build_background_cache(look, workers)
                if not self._cache_valid(look, expect):
                    raise RuntimeError(f"background cache for split {self.name}, Look {look!r} fails its check")
            self._disk[look] = np.load(self._cache_paths(look)[0], mmap_mode="r")
            for key in [k for k in self._bg if k[1] == look]:
                del self._bg[key]
        return self._disk[look]


class Windows:
    """Training Windows of one Split (SPEC §7.9). `w[i]` renders on demand."""

    def __init__(self, es: EpisodeSet, horizon: int, future_frames: tuple[int, ...], clean_future: bool,
                 look: str, index: np.ndarray, approaches_section: np.ndarray, in_section: np.ndarray) -> None:
        self.episodes = es
        self.horizon = horizon
        self.future_frames = future_frames
        self.clean_future = clean_future
        self.look = look
        self.index = index
        self.approaches_section = approaches_section
        self.in_section = in_section

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        if not isinstance(i, (int, np.integer)):
            raise TypeError(f"Windows indices must be integers, got {type(i).__name__}")
        N = len(self)
        if not -N <= i < N:
            raise IndexError(f"window {i} out of range ({N} windows)")
        i = int(i) % N
        e, t = int(self.index[i, 0]), int(self.index[i, 1])
        es, H = self.episodes, self.horizon
        a = es.arrays
        obs = es.frames(e, [t + o for o in OBS_OFFSETS], self.look)
        fut = es.frames(e, [t + 1 + k for k in self.future_frames], self.look) if self.future_frames \
            else np.empty((0, 64, 64, 3), np.uint8)
        lab = es.labels(e, [t])
        return {
            "obs_frames": obs,
            "speed_reading": es.speed_reading(e, [t])[0],
            "state_raw": a["states"][e, t].copy(),
            "labels": {k: lab[k][0] for k in _LABEL_KEYS},
            "actions": a["clean"][e, t : t + H].copy(),
            "executed": a["executed"][e, t : t + H].copy(),
            "perturbed": a["perturbed"][e, t : t + H].copy(),
            "future_frames": fut,
            "future_index": np.array(self.future_frames, np.int64),
            "instruction": np.int64(a["instruction"][e]),
            "direction": np.int64(a["direction"][e]),
            "episode": np.int64(e),
            "t": np.int64(t),
            "seed": np.int64(a["seed"][e]),
            "approaches_section": np.bool_(self.approaches_section[i]),
            "in_section": np.bool_(self.in_section[i]),
        }

    def subset(self, mask_or_indices) -> Windows:
        sel = np.asarray(mask_or_indices)
        if sel.dtype == bool:
            if sel.shape != (len(self),):
                raise ValueError(f"mask must have shape ({len(self)},), got {sel.shape}")
            sel = np.nonzero(sel)[0]
        else:
            sel = sel.astype(np.int64)
            if sel.size and (sel.min() < 0 or sel.max() >= len(self)):
                raise IndexError("subset indices out of range")
        return Windows(self.episodes, self.horizon, self.future_frames, self.clean_future, self.look,
                       self.index[sel], self.approaches_section[sel], self.in_section[sel])


class FrameItems:
    """Every Frame of every episode as one item, ordered by episode then tick (Step 4)."""

    def __init__(self, es: EpisodeSet, look: str = "train", displace: bool = False) -> None:
        if len(es):
            es.look(0, look)
        elif look not in look_names(es.version):
            raise ValueError(f"unknown Look {look!r}")
        self.episodes = es
        self.look = look
        self.displace = displace
        self._offsets = np.concatenate([[0], np.cumsum(es.arrays["length"].astype(np.int64) + 1)])

    def __len__(self) -> int:
        return int(self._offsets[-1])

    def locate(self, i: int) -> tuple[int, int]:
        """(episode, tick) of item i (Step 4 SPEC §14.1)."""
        N = len(self)
        if not isinstance(i, (int, np.integer)) or not -N <= i < N:
            raise IndexError(f"frame {i} out of range ({N} frames)")
        i = int(i) % N
        e = int(np.searchsorted(self._offsets, i, side="right")) - 1
        return e, i - int(self._offsets[e])

    def __getitem__(self, i: int) -> np.ndarray:
        e, t = self.locate(i)
        return self.episodes.frames(e, [t], self.look, self.displace)[0]


def frame_dataset(es: EpisodeSet, look: str = "train", displace: bool = False) -> FrameItems:
    return FrameItems(es, look, displace)


class Dataset:
    def __init__(self, path: Path, manifest: dict, splits: dict[Split, EpisodeSet]) -> None:
        self.path = path
        self.manifest = manifest
        self.version: int = manifest["format_version"]
        self._splits = splits

    def split(self, name: Split) -> EpisodeSet:
        if name not in self._splits:
            raise ValueError(f"unknown split {name!r}; known: {list(SPLITS)}")
        return self._splits[name]

    def _check_frames(self, sp: Split, episodes: Sequence[int]) -> None:
        es = self._splits[sp]
        for i in episodes:
            if es.frames_hash(i) != es.arrays["frames_sha256"][i]:
                raise ValueError(
                    f"{self.path}: Frame hash mismatch in split {sp}, episode {i}, seed {int(es.arrays['seed'][i])}; "
                    "re-record the dataset or check out the code version it was recorded with"
                )

    def verify(self) -> None:
        """Re-render every episode of every Split, re-draw one episode's Track and Look set per Split (v2),
        and re-simulate one episode per Split; raises ValueError on a mismatch."""
        for sid, sp in enumerate(SPLITS):
            es = self._splits[sp]
            self._check_frames(sp, range(len(es)))
            if len(es) == 0:
                continue
            i = int(np.random.default_rng([1, sid]).integers(len(es)))
            a = es.arrays
            job = (sp, int(a["k"][i]), int(a["length"][i]))
            if self.version == 2:
                spec, looks = episode_specs(sp, job[1])
                if spec != es.track_spec(i) or _specs_json(spec, looks) != _specs_json(*es._specs[i]):
                    raise ValueError(f"{self.path}: re-drawn Track or Look specs differ in split {sp}, episode {i}")
            res = (_record_episode if self.version == 2 else _record_episode_v1)(job)
            for n in _PER_TICK:
                if not np.array_equal(res[n], a[n][i]):
                    raise ValueError(f"{self.path}: re-simulated {n} differ in split {sp}, episode {i}, seed {int(a['seed'][i])}")


def open_dataset(path: str | Path, *, check: bool = True) -> Dataset:
    """Open a Dataset v2 or a v1 dataset (v1 episodes get `V1_TRACK` and their lifted v1 Look)."""
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    version = manifest.get("format_version")
    if version not in FORMAT_VERSIONS:
        raise ValueError(f"{path}: unsupported format_version {version!r} (expected one of {FORMAT_VERSIONS})")
    if version == 1:
        tp = {k: (tuple(v) if isinstance(v, list) else v) for k, v in manifest["track_params"].items()}
        v1_spec = V1_TRACK if TrackParams(**tp) == TrackParams() else TrackParams(**tp).spec()
    splits: dict[Split, EpisodeSet] = {}
    for sp in SPLITS:
        with np.load(path / f"{sp}.npz", allow_pickle=False) as z:
            arrays = {n: z[n] for n in z.files}
        E = len(arrays["k"])
        if version == 1:
            specs = [(v1_spec, {"train": lift_render_params(_rp_from_array(rp))}) for rp in arrays["render_params"]]
        else:
            lines = (path / f"{sp}_specs.jsonl").read_text().splitlines()
            if len(lines) != E:
                raise ValueError(f"{path}: {sp}_specs.jsonl has {len(lines)} lines for {E} episodes")
            specs = [_parse_specs(json.loads(line)) for line in lines]
        splits[sp] = EpisodeSet(sp, arrays, specs, version, path, manifest.get("created"))
    ds = Dataset(path, manifest, splits)

    stored = manifest.get("source_sha256", {})
    current = _source_hashes(list(stored))
    changed = [n for n in stored if stored[n] != current.get(n)]
    if changed:
        warnings.warn(f"{path}: source files changed since recording: {', '.join(changed)} (the Frame check is authoritative)",
                      stacklevel=2)
    if check:
        for sid, sp in enumerate(SPLITS):
            E = len(splits[sp])
            pick = np.random.default_rng([0, sid]).choice(E, size=min(OPEN_CHECK_EPISODES, E), replace=False)
            ds._check_frames(sp, [int(i) for i in pick])
    return ds


# -- CLI (SPEC §7.11) -------------------------------------------------------------------------
def _parse_episodes(text: str) -> dict[Split, int]:
    out: dict[Split, int] = {}
    for item in text.split(","):
        key, sep, value = item.partition("=")
        if not sep or key not in SPLITS:
            raise SystemExit(f"--episodes expects train=N,val=N,test=N, got {text!r}")
        out[cast(Split, key)] = int(value)
    return out


def cmd_record(out: Path, workers: int | None, force: bool, episodes: Mapping[Split, int], length: int,
               format_version: int = FORMAT_VERSION) -> int:
    total = sum(episodes.values())
    print(f"recording {total} episodes × {length} ticks (format {format_version}) into {out}", flush=True)
    t0 = time.time()
    try:
        record(out, episodes=episodes, length=length, workers=workers, force=force, progress=True,
               format_version=format_version)
    except (FileExistsError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    m = json.loads((out / "manifest.json").read_text())["summary"]
    wins = sum(s["windows"] for s in m["splits"].values())
    size = sum(f.stat().st_size for f in out.iterdir() if f.is_file())
    print(f"{total} episodes, {total * length} ticks, {wins} usable Windows (H={DEFAULT_HORIZON}), "
          f"{size / 1e6:.1f} MB in {time.time() - t0:.1f} s")
    print(out)
    return 0


def cmd_verify(path: Path) -> int:
    try:
        ds = open_dataset(path, check=False)
        ds.verify()
    except (ValueError, OSError) as exc:
        print(f"FAIL: {exc}")
        return 1
    print("PASS")
    return 0


def cmd_cache(path: Path, split: Split, look: str, workers: int | None) -> int:
    es = open_dataset(path, check=False).split(split)
    t0 = time.time()
    try:
        arr = es.background_cache(look, build=True, workers=workers)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{es._cache_paths(look)[0]}  {arr.shape}  {arr.nbytes / 1e9:.2f} GB  ({time.time() - t0:.1f} s)")
    return 0


def _pct(x: float | None) -> str:
    return "   -  " if x is None else f"{100 * x:5.1f}%"


def cmd_stats(path: Path) -> int:
    ds = open_dataset(path, check=False)
    summary = ds.manifest["summary"]
    print(f"{path}  (format {ds.version}, T = {ds.manifest['episode_ticks']}, H = {DEFAULT_HORIZON}, "
          "clean-future filter on)\n")
    print(f"{'split':6s} {'instr':6s} {'dir':4s} {'episodes':>9s} {'windows':>9s}")
    tot_e = tot_w = 0
    speeds = []
    for sp in SPLITS:
        es = ds.split(sp)
        a = es.arrays
        w = es.windows(future_frames=())
        per_ep = np.bincount(w.index[:, 0], minlength=len(es))
        for ins, d in COMBINATIONS:
            m = (a["instruction"] == INSTRUCTIONS.index(ins)) & (a["direction"] == DIRECTIONS.index(d))
            print(f"{sp:6s} {ins:6s} {d:4s} {int(m.sum()):9d} {int(per_ep[m].sum()):9d}")
        print(f"{sp:6s} {'all':6s} {'':4s} {len(es):9d} {len(w):9d}   perturbed {_pct(a['perturbed'].mean() if len(es) else None)}"
              f"  approaches_section {_pct(w.approaches_section.mean() if len(w) else None)}"
              f"  any outer {_pct(summary['splits'][sp]['any_outer_fraction'])}\n")
        tot_e, tot_w = tot_e + len(es), tot_w + len(w)
        speeds.append(a["states"][:, :, 3].ravel())
    print(f"total  {tot_e} episodes, {tot_w} usable Windows")
    print(f"any outer fraction {_pct(summary['any_outer_fraction'])}, perturbed {_pct(summary['perturbed_fraction'])}, "
          f"approaches_section {_pct(summary['approaches_section_fraction'])}\n")
    v = np.concatenate(speeds)
    hist, edges = np.histogram(v, bins=np.arange(11))
    print("speed histogram (all ticks)")
    peak = max(int(hist.max()), 1)
    for c, lo, hi in zip(hist, edges[:-1], edges[1:]):
        print(f"  {lo:2.0f}–{hi:<2.0f} m/s {int(c):9d} {100 * c / max(len(v), 1):5.1f}%  {'#' * round(40 * c / peak)}")
    tr = summary.get("tracks")
    if tr:
        print("\nTracks")
        for sp in SPLITS:
            s = tr["splits"][sp]
            att = s["track_attempts"]
            mean = "-" if att["mean"] is None else f"{att['mean']:.0f}"
            print(f"  {sp:6s} attempts mean {mean} max {att['max']}   start redraws {s['start_redraws']['total']}")
        print(f"  concave share {_pct(tr['concave_share'])}   corners K: "
              + "  ".join(f"{k}: {n}" for k, n in tr["corners_k"].items()))
        rl = tr["route_length_m"]
        for c, lo, hi in zip(rl["counts"], rl["edges_m"][:-1], rl["edges_m"][1:]):
            print(f"  route {lo:4.0f}–{hi:<4.0f} m {c:6d}")
        print("Looks: held-out Probe counts  " + "  ".join(f"{k} {n}" for k, n in tr["heldout_probes"].items()))
    return 0


def _zoom_box(xy: np.ndarray, zoom_m: float, resolution: int = 64) -> tuple[int, int, int, int]:
    """Pixel crop (r0, r1, c0, c1) of a square at least `zoom_m` wide, centred on the car path `xy` (n, 2)
    and grown to keep the whole path plus one car length in view; clamped to the Frame."""
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    side_m = max(zoom_m, float((hi - lo).max()) + 2 * CAR_LENGTH)
    side = min(resolution, math.ceil(side_m * resolution / WORLD_M))
    cx, cy = (lo + hi) / 2 * resolution / WORLD_M  # pixel coordinates: column = x, row = y
    c0 = min(max(round(cx - side / 2), 0), resolution - side)
    r0 = min(max(round(cy - side / 2), 0), resolution - side)
    return r0, r0 + side, c0, c0 + side


def cmd_plot(path: Path, split: Split, episode: int | None, t: int | None, seed: int, approaching: bool,
             look: str, out: Path, zoom: float | None = None, displace: bool = False) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ds = open_dataset(path, check=False)
    es = ds.split(split)
    H = DEFAULT_HORIZON
    if episode is not None:
        w = es.windows(horizon=H, clean_future=False, look=look)
        rows = np.nonzero((w.index[:, 0] == episode) & (w.index[:, 1] == t))[0]
        if len(rows) == 0:
            T = int(es.arrays["length"][episode]) if 0 <= episode < len(es) else None
            raise SystemExit(f"no Window at episode {episode}, t {t} (episodes: {len(es)}, t in [0, {T and T - H}])")
        row = int(rows[0])
    else:
        w = es.windows(horizon=H, look=look)
        if approaching:
            w = w.subset(w.approaches_section)
        if len(w) == 0:
            raise SystemExit("no matching Windows")
        row = int(np.random.default_rng(seed).integers(len(w)))
    item = w[row]
    e, t0 = int(item["episode"]), int(item["t"])
    states = es.arrays["states"][e]
    steps = np.arange(H)
    obs = list(item["obs_frames"])
    lab = item["labels"]
    if displace:
        obs[-1] = es.frames(e, [t0], look, displace=True)[0]
        dl = es.labels(e, [t0], displace=True)
        lab = {k: dl[k][0] for k in _LABEL_KEYS}

    nobs = len(OBS_OFFSETS)
    ncol = H + nobs
    fig = plt.figure(figsize=(1.1 * ncol, 6.4))
    gs = fig.add_gridspec(4, ncol, height_ratios=[1.15, 1, 1, 1], wspace=0.0, hspace=0.25,
                          left=0.04, right=0.99, top=0.86, bottom=0.07)
    imgs = [(f"t{o:+d}" if o else ("t displaced" if displace else "t"), f) for o, f in zip(OBS_OFFSETS, obs)]
    imgs += [(f"k={k} (t+{k + 1})", f) for k, f in zip(item["future_index"], item["future_frames"])]
    if zoom is not None:
        # the same crop in every column, so the car moves across a fixed piece of track
        r0, r1, c0, c1 = _zoom_box(es.poses(e, range(t0 + OBS_OFFSETS[0], t0 + H + 1))[:, :2], zoom)
        imgs = [(label, img[r0:r1, c0:c1]) for label, img in imgs]
    for c, (label, img) in enumerate(imgs):
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(img, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(label, fontsize=7)
    pert = item["perturbed"]
    series = [
        ("steer", item["actions"][:, 0], item["executed"][:, 0], (-1.05, 1.05)),
        ("throttle", item["actions"][:, 1], item["executed"][:, 1], (-1.05, 1.05)),
    ]
    for r, (name, cl, ex, ylim) in enumerate(series, start=1):
        ax = fig.add_subplot(gs[r, nobs:])
        for k in steps[pert]:
            ax.axvspan(k - 0.5, k + 0.5, color="orange", alpha=0.25, lw=0)
        ax.plot(steps, cl, "o-", color="C0", label="clean", ms=3)
        ax.plot(steps, ex, "s--", color="C3", label="executed", ms=3)
        ax.axhline(0, color="0.7", lw=0.6)
        ax.set_xlim(-0.5, H - 0.5)
        ax.set_ylim(*ylim)
        ax.set_ylabel(name)
        ax.set_xticks(steps)
        ax.set_xticklabels([])
        ax.grid(axis="x", color="0.9")
        if r == 1:
            ax.legend(loc="upper left", fontsize=7, ncol=2)
    ax = fig.add_subplot(gs[3, nobs:])
    ax.plot(np.arange(-1, H), states[t0 : t0 + H + 1, 3], "o-", color="C2", ms=3)
    ax.set_xlim(-1.5, H - 0.5)
    ax.set_ylabel("v (m/s)")
    ax.set_xticks(np.arange(-1, H))
    ax.set_xticklabels(["t"] + [str(k) for k in steps])
    ax.set_xlabel("k  (action k is applied at tick t+k and causes the Frame above it; v from states[t+1+k])")
    ax.grid(axis="x", color="0.9")
    fig.suptitle(
        f"{path.name} · {split} · episode {e} · seed {int(item['seed'])} · t {t0} · "
        f"{INSTRUCTIONS[int(item['instruction'])]} {DIRECTIONS[int(item['direction'])]} · look {look} · "
        f"speed {float(item['speed_reading']):.2f} m/s · lateral {float(lab['lateral_m']):+.2f} m · "
        f"heading {math.degrees(float(lab['rel_heading'])):+.1f}° · branch {int(lab['branch'])}"
        + (f" · zoom {(r1 - r0) * WORLD_M / 64:.1f} m" if zoom is not None else ""),
        fontsize=9,
    )
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(out)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m toycar.dataset", description="Record expert episodes and inspect Windows.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rec = sub.add_parser("record", help="record the dataset")
    rec.add_argument("--out", type=Path, default=DEFAULT_DIR)
    rec.add_argument("--workers", type=int)
    rec.add_argument("--force", action="store_true")
    rec.add_argument("--episodes", type=_parse_episodes, default=None, help=argparse.SUPPRESS)
    rec.add_argument("--length", type=int, default=EPISODE_TICKS, help=argparse.SUPPRESS)
    rec.add_argument("--format-version", type=int, choices=FORMAT_VERSIONS, default=FORMAT_VERSION,
                     help="1 records the v1 layout (v1 Track, colour jitter) that the v1 models read")
    ver = sub.add_parser("verify", help="re-render, re-draw specs and re-simulate; PASS or the mismatch")
    ver.add_argument("dir", nargs="?", type=Path, default=DEFAULT_DIR)
    st = sub.add_parser("stats", help="counts, shares, speed histogram, Track and Look summaries")
    st.add_argument("dir", nargs="?", type=Path, default=DEFAULT_DIR)
    ca = sub.add_parser("cache", help="build the background disk cache of one split × Look")
    ca.add_argument("dir", nargs="?", type=Path, default=DEFAULT_DIR)
    ca.add_argument("--split", choices=SPLITS, default="train")
    ca.add_argument("--look", default="train")
    ca.add_argument("--workers", type=int)
    pl = sub.add_parser("plot", help="PNG of one Window (needs --group viz)")
    pl.add_argument("dir", nargs="?", type=Path, default=DEFAULT_DIR)
    pl.add_argument("--split", choices=SPLITS, default="val")
    pl.add_argument("--episode", type=int)
    pl.add_argument("--t", type=int)
    pl.add_argument("--seed", type=int, default=0)
    pl.add_argument("--approaching", action="store_true")
    pl.add_argument("--look", default="train", help="train, heldout, a Look Probe or a v1 colour Probe")
    pl.add_argument("--displace", action="store_true", help="show the Displaced Frame at t (readout input)")
    pl.add_argument("--out", type=Path, default=Path("window.png"))
    pl.add_argument("--zoom", type=float, metavar="M",
                    help="crop every Frame to the same square of at least M metres around the car's path")
    args = ap.parse_args(argv)

    if args.cmd == "record":
        episodes = DEFAULT_EPISODES if args.episodes is None else {sp: args.episodes.get(sp, 0) for sp in SPLITS}
        return cmd_record(args.out, args.workers, args.force, episodes, args.length, args.format_version)
    if args.cmd == "verify":
        return cmd_verify(args.dir)
    if args.cmd == "stats":
        return cmd_stats(args.dir)
    if args.cmd == "cache":
        return cmd_cache(args.dir, args.split, args.look, args.workers)
    if args.zoom is not None and not 0 < args.zoom <= WORLD_M:
        ap.error(f"--zoom must be in (0, {WORLD_M:g}] metres")
    if (args.episode is None) != (args.t is None):
        ap.error("--episode and --t go together")
    try:
        return cmd_plot(args.dir, args.split, args.episode, args.t, args.seed, args.approaching, args.look,
                        args.out, args.zoom, args.displace)
    except ValueError as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
