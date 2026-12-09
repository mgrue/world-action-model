"""World v2 ticket 08: a Dataset v2 subset recorder and reader (throwaway prototype).

    uv run python .scratch/world-v2/prototypes/08-dataset/record.py [--per-split 60] [--workers 8]

Records a subset in the decided format (per-split npz of per-Tick arrays + per-episode ids, and a specs jsonl with
the Track spec and 9 Look specs + the held-out pointer), using ticket 03's generator, ticket 04's Look sampler and
Probes, and ticket 05's Expert with recoverable starts. Measures, per episode: Track generation (seed scheme
`TRACK_BLOCK + k·10_000 + attempt`), Look specs, the Expert episode, the Frame hash; then on the reader side: the
per-episode background build, Frame throughput with a cached background (bounding-box car + lighting), Displaced
Frames, and on-read label cost. Writes out/RESULTS.json and the dataset under out/data/.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
PROTO = HERE.parent
for p in ("02-track-gen", "03-track-family", "04-appearance", "05-expert"):
    sys.path.insert(0, str(PROTO / p))

import family as FAM  # noqa: E402
import looks as LK  # noqa: E402
import polyfillet as P  # noqa: E402
from run import CheckedEnv, GenTrack  # noqa: E402

from toycar.expert import INSTRUCTIONS, Expert, ExpertParams, start_spec  # noqa: E402
from toycar.state import State  # noqa: E402

SPLITS = ("train", "val", "test")
SEED_BLOCKS = {"train": 1_000_000, "val": 2_000_000, "test": 3_000_000}         # episode seed (v1 unchanged)
TRACK_BLOCKS = {"train": 1_000_000_000, "val": 2_000_000_000, "test": 3_000_000_000}
LOOK_BLOCKS = {"train": 11_000_000, "val": 12_000_000, "test": 13_000_000}
TRACK_STRIDE = 10_000
KEEP_CONVEX = 0.2
T = 300
DIRECTIONS = ("cw", "ccw")
COMBINATIONS = tuple((i, d) for i in INSTRUCTIONS for d in DIRECTIONS)
_BR = {None: -1, "outer": 0, "inner": 1}


# -- ids ------------------------------------------------------------------------------------------------------
def track_for(split: str, k: int) -> tuple[dict, int]:
    """First accepted Track seed of TRACK_BLOCK + k·STRIDE + attempt (incl. ticket 03's convex thinning)."""
    base = TRACK_BLOCKS[split] + k * TRACK_STRIDE
    for a in range(TRACK_STRIDE):
        seed = base + a
        try:
            spec, tr = FAM.track_spec(seed)
        except (P.Reject, AssertionError):
            continue
        if not (tr["defl"] < 0).any() and np.random.default_rng([seed, 99]).random() >= KEEP_CONVEX:
            continue
        return spec, a + 1
    raise RuntimeError(f"no Track in {TRACK_STRIDE} attempts: {split} {k}")


def look_specs(look_seed: int, routes) -> dict:
    """train Look + the 8 Probe Looks derived from it + the held-out pointer."""
    lk = LK.sample_look(look_seed)
    out = {"train": dataclasses.asdict(lk)}
    for name in LK.PROBES:
        out[name] = dataclasses.asdict(LK.probe(name, lk, routes))
    out["heldout"] = LK.PROBES[int(np.random.default_rng([look_seed, 78]).integers(len(LK.PROBES)))]
    return out


def look_from(d: dict) -> LK.Look:
    d = dict(d)
    for f in ("grass", "road", "kerb", "body", "nose", "wb"):
        d[f] = tuple(d[f])
    if d.get("grass2") is not None:
        d["grass2"] = tuple(d["grass2"])
    d["decor"] = tuple((x, y, r, tuple(c)) for x, y, r, c in d["decor"])
    return LK.Look(**d)


# -- renderer with a background cache (v2 shape: background(Track, Look) + car) --------------------------------
class Background:
    """Per-(Track, Look) cache: unlit sub-pixel layer (for the car patch) and the lit 64×64 base Frame."""

    def __init__(self, routes, lk: LK.Look) -> None:
        self.lk = lk
        self.sub = LK.background(LK.labels_for(routes), lk)            # (256, 256, 3) float
        down = self.sub.reshape(LK.RES, LK.SS, LK.RES, LK.SS, 3).mean(axis=(1, 3))
        c = (np.arange(LK.RES) + 0.5) / LK.RES - 0.5
        gx, gy = np.meshgrid(c, c)
        self.grad = (lk.grad_levels * 2 * (gx * math.cos(lk.grad_dir) + gy * math.sin(lk.grad_dir)))[..., None]
        self.gain = lk.brightness * np.array(lk.wb)
        self.base = np.clip(np.round(down * self.gain + self.grad), 0, 255).astype(np.uint8)

    def frame(self, x: float, y: float, th: float) -> np.ndarray:
        lk, ss, n = self.lk, LK.SS, LK.N
        out = self.base.copy()
        L, W = LK.CAR_L * lk.car_len, LK.CAR_W * lk.car_wid
        cell = LK.WORLD / n
        reach = 0.5 * math.hypot(L, W)
        j0 = max(0, int(math.floor((x - reach) / cell)) // ss * ss)
        j1 = min(n, (int(math.ceil((x + reach) / cell)) // ss + 1) * ss)
        i0 = max(0, int(math.floor((y - reach) / cell)) // ss * ss)
        i1 = min(n, (int(math.ceil((y + reach) / cell)) // ss + 1) * ss)
        if j0 >= j1 or i0 >= i1:
            return out
        xs = (np.arange(j0, j1) + 0.5) * cell - x
        ys = (np.arange(i0, i1) + 0.5) * cell - y
        fx, fy = math.cos(th), math.sin(th)
        fwd = xs[None, :] * fx + ys[:, None] * fy
        lat = xs[None, :] * -fy + ys[:, None] * fx
        car = (np.abs(fwd) < L / 2) & (np.abs(lat) < W / 2)
        nl = lk.nose_frac * L
        nose = car & (fwd > L / 2 - nl)
        if lk.nose_shape == "wedge":
            nose &= np.abs(lat) < (W / 2) * (L / 2 - fwd) / nl
            car &= (fwd < L / 2 - nl) | nose
        patch = self.sub[i0:i1, j0:j1].copy()
        patch[car] = lk.body
        patch[nose] = lk.nose
        h, w = (i1 - i0) // ss, (j1 - j0) // ss
        down = patch.reshape(h, ss, w, ss, 3).mean(axis=(1, 3))
        oi, oj = i0 // ss, j0 // ss
        out[oi:oi + h, oj:oj + w] = np.clip(np.round(down * self.gain + self.grad[oi:oi + h, oj:oj + w]), 0, 255)
        return out


# -- labels (ticket 07), computed on read ----------------------------------------------------------------------
def labels(track: GenTrack, x: float, y: float, th: float, direction: str) -> tuple[float, float, int, float]:
    """lateral (m, + right of travel), relative heading (rad), branch id, curvature ahead 10 m (1/m, + right)."""
    best = None
    for name in ("outer", "inner"):
        r = track.route(name)
        pr = r.project(x, y)
        if best is None or pr.distance_m < best[0] - 1e-12:
            best = (pr.distance_m, name, r, pr)
    _, name, r, pr = best
    _, _, tth = r.pose_at(pr.station_m)
    sgn = 1.0 if direction == "cw" else -1.0    # Station grows along the cw tangent
    lat = sgn * pr.lateral_m                    # + = right of travel
    trav = tth if sgn > 0 else tth + math.pi
    rel = (th - trav + math.pi) % (2 * math.pi) - math.pi
    ks = [r.curvature_at((pr.station_m + sgn * s) % r.length_m) for s in np.linspace(0, 10, 11)]
    curv = sgn * float(np.mean(ks))             # sign convention to be pinned in the spec; report-only here
    br = _BR[name] if track.fork_station_m <= pr.station_m < track.merge_station_m else -1
    return lat, rel, br, curv


# -- recording one episode -------------------------------------------------------------------------------------
def record_episode(job):
    split, k = job
    tm = {}
    t0 = time.perf_counter()
    spec, attempts = track_for(split, k)
    tm["track_s"] = time.perf_counter() - t0
    track = GenTrack(spec)
    t0 = time.perf_counter()
    look_seed = LOOK_BLOCKS[split] + k
    looks = look_specs(look_seed, (track.outer, track.inner))
    tm["looks_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    seed = SEED_BLOCKS[split] + k
    instr, d = COMBINATIONS[k % 6]
    env = CheckedEnv(track=track, max_steps=T)
    state, info = env.reset(seed, start_spec(instr, d))
    ex = Expert(track, instr, ExpertParams())
    ex.reset(seed, state, info)
    states = np.empty((T + 1, 4)); clean = np.empty((T, 2), np.float32); execd = np.empty((T, 2), np.float32)
    pert = np.empty(T, bool); planned = np.empty(T, np.int8); station = np.empty(T + 1, np.float32)
    branch = np.empty(T + 1, np.int8)

    def put(t, s, inf):
        states[t] = (s.x, s.y, s.theta, s.v)
        station[t] = inf.station_m
        branch[t] = _BR[inf.branch]

    put(0, state, info)
    for t in range(T):
        a = ex.act(state, info)
        clean[t], execd[t], pert[t], planned[t] = a.clean, a.executed, a.perturbed, _BR[ex.planned_branch]
        r = env.step(a.executed)
        state, info = r.state, r.info
        put(t + 1, state, info)
        if r.terminated:
            raise RuntimeError(f"expert crashed: {split} {k} track {spec['seed']}")
    tm["expert_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    bg = Background((track.outer, track.inner), look_from(looks["train"]))
    tm["bg_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    h = hashlib.sha256()
    for s in states:
        h.update(bg.frame(*s[:3]).tobytes())
    tm["hash_s"] = time.perf_counter() - t0

    return dict(
        arrays=dict(states=states, clean=clean, executed=execd, perturbed=pert, planned_branch=planned,
                    station_m=station, branch=branch),
        ids=dict(k=k, seed=seed, track_seed=spec["seed"], look_seed=look_seed,
                 instruction=INSTRUCTIONS.index(instr), direction=DIRECTIONS.index(d),
                 start_redraws=env.redraws, length=T, frames_sha256=h.hexdigest()),
        specs=dict(track=spec, looks=looks), attempts=attempts, tm=tm,
    )


def save_npz(path: Path, arrays: dict) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, arr in arrays.items():
            zi = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            with zf.open(zi, "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(arr), allow_pickle=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-split", type=int, default=60)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = HERE / "out"
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)

    jobs = [(sp, k) for sp in SPLITS for k in range(a.per_split)]
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for n, r in enumerate(pool.map(record_episode, jobs, chunksize=1), 1):
            res.append(r)
            if n % 20 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f"  {n}/{len(jobs)} episodes, {el:.0f} s, ETA {el / n * (len(jobs) - n):.0f} s", flush=True)
    wall = time.time() - t0

    sizes = {}
    for i, sp in enumerate(SPLITS):
        rr = res[i * a.per_split:(i + 1) * a.per_split]
        arrays = {n: np.stack([r["arrays"][n] for r in rr]) for n in rr[0]["arrays"]}
        for n in rr[0]["ids"]:
            v = [r["ids"][n] for r in rr]
            arrays[n] = np.array(v, "<U64" if n == "frames_sha256" else np.int64)
        save_npz(data / f"{sp}.npz", arrays)
        (data / f"{sp}_specs.jsonl").write_text("".join(json.dumps(r["specs"], separators=(",", ":")) + "\n" for r in rr))
        sizes[sp] = {"npz": (data / f"{sp}.npz").stat().st_size, "jsonl": (data / f"{sp}_specs.jsonl").stat().st_size}

    E = len(res)
    tm = {k: np.array([r["tm"][k] for r in res]) for k in res[0]["tm"]}
    attempts = np.array([r["attempts"] for r in res])
    redraws = sum(r["ids"]["start_redraws"] for r in res)
    npz_per = sum(s["npz"] for s in sizes.values()) / E
    json_per = sum(s["jsonl"] for s in sizes.values()) / E
    per_ep_cpu = sum(float(v.mean()) for v in tm.values())

    # -- reader side, one core ----------------------------------------------------------------------------------
    rng = np.random.default_rng(0)
    r0 = res[a.per_split]  # a val episode
    track = GenTrack(r0["specs"]["track"])
    lk = look_from(r0["specs"]["looks"]["train"])
    t1 = time.perf_counter()
    for _ in range(5):
        bg = Background((track.outer, track.inner), lk)
    bg_ms = (time.perf_counter() - t1) / 5 * 1e3
    states = r0["arrays"]["states"]
    t1 = time.perf_counter()
    for t in range(len(states)):
        bg.frame(*states[t, :3])
    for t in range(len(states)):
        bg.frame(*states[t, :3])
    fps = 2 * len(states) / (time.perf_counter() - t1)
    # Displaced Frames (render + labels): δ_lat U(±2 m) along the nearest Route's normal, δ_θ U(±30°)
    dirn = DIRECTIONS[r0["ids"]["direction"]]
    t1 = time.perf_counter()
    lab_n = 0
    for t in range(len(states)):
        x, y, th = states[t, :3]
        lat, rel, br, cv = labels(track, x, y, th, dirn)
        dl, dth = rng.uniform(-2, 2), math.radians(rng.uniform(-30, 30))
        nx, ny = -math.sin(th - rel), math.cos(th - rel)  # left normal of travel
        xd, yd, thd = x - dl * nx, y - dl * ny, th + dth
        bg.frame(xd, yd, thd)
        labels(track, xd, yd, thd, dirn)
        lab_n += 1
    disp_fps = lab_n / (time.perf_counter() - t1)
    t1 = time.perf_counter()
    labs = np.array([labels(track, *states[t, :3], dirn) for t in range(len(states))])
    lab_ms = (time.perf_counter() - t1) / len(states) * 1e3

    full = {"train": 4800, "val": 600, "test": 600}
    n_full = sum(full.values())
    results = {
        "episodes": E, "workers": a.workers, "wall_s": round(wall, 1),
        "wall_per_episode_s": round(wall / E, 3),
        "cpu_per_episode_s": {k: round(float(v.mean()), 4) for k, v in tm.items()},
        "cpu_per_episode_p95_s": {k: round(float(np.percentile(v, 95)), 4) for k, v in tm.items()},
        "track_attempts_mean_p95_max": [float(attempts.mean()), float(np.percentile(attempts, 95)), int(attempts.max())],
        "start_redraws": int(redraws),
        "bytes_per_episode": {"npz": round(npz_per), "jsonl": round(json_per)},
        "full_6000": {
            "cpu_h": round(per_ep_cpu * n_full / 3600, 2),
            "wall_min_at_workers": round(wall / E * n_full / 60, 1),
            "size_MB": round((npz_per + json_per) * n_full / 1e6, 1),
            "bg_cache_train_GB": round(full["train"] * 256 * 256 * 3 * 4 / 1e9, 2),
            "bg_cache_train_GB_uint8_unlit": round(full["train"] * 256 * 256 * 3 / 1e9, 2),
        },
        "reader_one_core": {"background_ms": round(bg_ms, 1), "frames_per_s_cached_bg": round(fps),
                            "displaced_frame_plus_labels_per_s": round(disp_fps), "labels_ms": round(lab_ms, 3)},
        "labels_recorded_val_ep": {
            "lateral_abs_p95_m": round(float(np.percentile(np.abs(labs[:, 0]), 95)), 3),
            "rel_heading_abs_p95_deg": round(math.degrees(float(np.percentile(np.abs(labs[:, 1]), 95))), 2),
        },
        "sizes": sizes,
    }
    (out / "RESULTS.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
