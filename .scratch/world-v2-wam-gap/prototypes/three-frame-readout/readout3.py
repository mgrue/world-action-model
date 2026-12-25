"""PROTOTYPE, throwaway: readout version 2's gate head on the WAM's three Frames (t - 6, t - 3, t).

The frozen readout sees one Displaced Frame. Here the Displaced pose at t gets a past: the recorded motion
t - 6 -> t - 3 -> t is moved rigidly (rotation + shift) so that it ends exactly in the Displaced pose. The car
has no side slip, so the moved motion is still one the car can make. Same Displaced draw (stream 13), same
targets, head, optimiser and steps as `wam.readout`; the three grids are stacked as channels.

`--build` renders and encodes once per Encoder (Latents as float16 .npy in --cache). `--fit` trains heads:
  three   the Latents of t - 6, t - 3, t
  still   the Latent of t three times (same head, no motion): the control

    caffeinate -i uv run python .../readout3.py --cache DIR --build --fit [--n-train N] [--seeds 0]
"""

import argparse
import json
import math
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from toycar.dataset import EVAL_PICK_STREAMS, EVAL_PICKS, open_dataset
from toycar.observe import OBS_OFFSETS
from toycar.render import draw
from toycar.state import State
from wam import encoder as Enc
from wam import readout as R
from wam.compressor import pick_device
from wam.data import FrameSampler

DATA = "data/step3-v2"
ENCODERS = {"vae-v2": "vae-v2", "dinov3": "runs/dino/20261220-2302-dinov3-s16-split"}
CHUNK = 128
_s: dict = {}


def split(name):
    if name not in _s:
        warnings.simplefilter("ignore")
        _s[name] = open_dataset(DATA, check=False).split(name)
        if name == "train":
            _s[name].background_cache("train")
    return _s[name]


def moved(es, e, t):
    """(3, 4) poses at t + OBS_OFFSETS: the recorded motion moved rigidly onto the Displaced pose at t."""
    rec = es.poses(e, [t + o for o in OBS_OFFSETS])
    x, y, th, _ = es.poses(e, [t], displace=True)[0]
    a = th - rec[-1, 2]
    c, s = math.cos(a), math.sin(a)
    d = rec[:, :2] - rec[-1, :2]
    out = rec.copy()
    out[:, 0], out[:, 1] = x + c * d[:, 0] - s * d[:, 1], y + s * d[:, 0] + c * d[:, 1]
    out[:, 2] = (rec[:, 2] + a + np.pi) % (2 * np.pi) - np.pi
    return out


def job(a):
    name, rows = a
    es, fr, lab = split(name), [], []
    for e, t in rows:
        e, t = int(e), int(t)
        p, bg = moved(es, e, t), es.background(e, "train")
        fr.append(np.stack([draw(bg, State(*map(float, q))) for q in p]))
        lb = es.labels(e, [t], displace=True)
        lb["v"], lb["moved_m"] = p[-1:, 3], np.hypot(*(p[-1:, :2] - p[:1, :2]).T)
        lab.append(lb)
    return np.stack(fr), {k: np.concatenate([q[k] for q in lab]) for k in lab[0]}


def build(a, encs):
    tr = split("train")
    s = FrameSampler(tr, seed=0, stream=R.TRAIN_STREAM, displace=True)
    tr_rows = np.concatenate([np.c_[s._draw(min(R.ENCODE_CHUNK, a.n_train - i))]  # the frozen readout's draw
                              for i in range(0, a.n_train, R.ENCODE_CHUNK)])
    sets = {"val": split("val").eval_picks(a.n_val, EVAL_PICK_STREAMS["heldout_cells"]), "train": tr_rows}
    total, done, t0, t_enc = sum(map(len, sets.values())), 0, time.time(), dict.fromkeys(encs, 0.0)
    with ProcessPoolExecutor(a.workers) as ex:
        for name, rows in sets.items():
            order = np.argsort(rows[:, 0], kind="stable")  # episode by episode: each background is read once
            rows = rows[order]
            jobs = [(name, rows[i:i + CHUNK]) for i in range(0, len(rows), CHUNK)]
            z = {k: np.lib.format.open_memmap(a.cache / f"{name}_{k}.npy", "w+", np.float16,
                                              (len(rows), 3, *e.grid)) for k, e in encs.items()}
            labs, n, last = [], 0, time.time()
            for i in range(0, len(jobs), 4 * a.workers):  # bounded: Frames never pile up
                for fr, lab in ex.map(job, jobs[i:i + 4 * a.workers]):
                    for k, e in encs.items():
                        t1 = time.time()
                        z[k][n:n + len(fr)] = e.encode(fr).cpu().numpy()
                        t_enc[k] += time.time() - t1
                    labs.append(lab)
                    n, done = n + len(fr), done + len(fr)
                    if time.time() - last > 20 or done == total:
                        last, el = time.time(), time.time() - t0
                        print(f"build {done}/{total}  {el:.0f} s  ETA {el / done * (total - done):.0f} s  encode "
                              + " ".join(f"{k} {v:.0f} s" for k, v in t_enc.items()), flush=True)
            np.savez(a.cache / f"{name}_labels.npz", **{k: np.concatenate([q[k] for q in labs]) for k in labs[0]})


def fit(a, name, mode, seed, dev):
    lab, labv = (dict(np.load(a.cache / f"{s}_labels.npz")) for s in ("train", "val"))
    pick = (lambda z: z.reshape(len(z), -1, 8, 8)) if mode == "three" else (lambda z: np.tile(z[:, 2], (1, 3, 1, 1)))
    Z = pick(np.load(a.cache / f"train_{name}.npy")).astype(np.float32)
    mu = Z.mean((0, 2, 3), dtype=np.float64).astype(np.float32)[:, None, None]
    sd = (Z.std((0, 2, 3), dtype=np.float64) + 1e-6).astype(np.float32)[:, None, None]
    Z -= mu
    Z /= sd
    t0 = time.time()
    net, m, s = R._train_gate_head(torch.from_numpy(Z).to(dev), R.gate_targets(lab), seed, a.steps)
    zv = torch.from_numpy((pick(np.load(a.cache / f"val_{name}.npy")).astype(np.float32) - mu) / sd)
    with torch.no_grad():
        c = np.concatenate([net(zv[i:i + 2048].to(dev)).cpu().numpy() for i in range(0, len(zv), 2048)]) * s + m
    p = R.derive(c)
    q = R.parts(p, labv)
    err = np.abs(p["lateral_m"] - labv["lateral_m"])
    head = np.degrees(np.abs(R._wrap(p["rel_heading"] - labv["rel_heading"])))
    ok, v = np.cos(p["nose_theta"] - labv["theta"]) > 0, labv["moved_m"]
    r = {"encoder": name, "mode": mode, "seed": seed, "n_train": len(Z), "n_val": len(zv),
         "lateral_p50": np.percentile(err, 50), "lateral_p95": np.percentile(err, 95),
         "lateral_p99": np.percentile(err, 99), "rel_heading_p95": np.percentile(head, 95),
         "rel_heading_p99": np.percentile(head, 99), "nose": q["nose_acc"],
         "nose_by_motion": {f"{lo}-{hi} m": [int(((v >= lo) & (v < hi)).sum()), float(ok[(v >= lo) & (v < hi)].mean())]
                            for lo, hi in ((0, .5), (.5, 1), (1, 2), (2, 9)) if ((v >= lo) & (v < hi)).any()},
         "lateral_true_dir_p95": q["lateral_true_dir_m"]["p95"], "car_axis_p95": q["car_axis_deg"]["p95"],
         "road_axis_p95": q["road_axis_deg"]["p95"], "fit_s": round(time.time() - t0)}
    r = {k: (round(float(x), 4) if isinstance(x, (float, np.floating)) else x) for k, x in r.items()}
    print(json.dumps(r), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("results.jsonl"))
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--encoders", nargs="+", default=list(ENCODERS))
    ap.add_argument("--modes", nargs="+", default=["still", "three"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--n-train", type=int, default=R.N_TRAIN)
    ap.add_argument("--n-val", type=int, default=EVAL_PICKS)
    ap.add_argument("--steps", type=int, default=R.HEAD_STEPS)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    dev = pick_device(None)
    if a.build:
        build(a, {k: Enc.load(ENCODERS[k], device=dev) for k in a.encoders})
    if a.fit:
        for name in a.encoders:
            for mode in a.modes:
                for seed in a.seeds:
                    fit(a, name, mode, seed, dev)


if __name__ == "__main__":
    main()
