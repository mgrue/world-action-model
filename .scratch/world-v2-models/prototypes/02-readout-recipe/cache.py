"""Readout recipe ticket: cache Frames, labels and Latents once (throwaway prototype).

    uv run python .scratch/world-v2-models/prototypes/02-readout-recipe/cache.py frames [--n-train 131072]
    uv run python .scratch/world-v2-models/prototypes/02-readout-recipe/cache.py encode vae-v1 runs/vae/20261210-1018-vae-v2

Sets (all Displaced Frames, train Look, Dataset v2):
  fit   FrameSampler(train, seed 0, stream 13, displace) drawn in 1,024-chunks, so the first 65,536 are
        exactly the harness's readout training Frames (SPEC §11.2);
  gate  val eval_picks(4096, stream 10): held-out Tracks × training Looks (the gate cell, on val);
  fresh train eval_picks(4096, stream 11): fresh Frames of train Tracks × training Looks.
Writes to runs/proto-readout/ (gitignored): <set>_frames.npy, <set>_labels.npz, <enc>_<set>.npy.
The v1 regression set: `--data data/step3-v1 --out runs/proto-readout/v1 --n-train 65536` (same sets on
the one v1 Track, same displacement distribution as world v2 ticket 01's displaced v1 Frames).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from toycar.dataset import EVAL_PICK_STREAMS, open_dataset
from wam import encoder as E
from wam.data import FrameSampler
from wam.readout import curvature_scored

OUT = Path("runs/proto-readout")
DATA = "data/step3-v2"
CHUNK = 1024


def prog(what, done, total, t0):
    el = time.time() - t0
    print(f"  {what}: {done}/{total}  {el:.0f} s  ETA {el / max(done, 1) * (total - done):.0f} s", flush=True)


def picks_set(es, stream: int, n: int = 4096):
    picks = es.eval_picks(n, stream)
    frames, labs = [], []
    for e in np.unique(picks[:, 0]):
        ticks = [int(t) for t in picks[picks[:, 0] == e, 1]]
        frames.append(es.frames(int(e), ticks, "train", displace=True))
        lab = es.labels(int(e), ticks, displace=True)
        lab["curv_scored"] = curvature_scored(es.track(int(e)), lab["station_m"], es.direction(int(e)))
        lab["episode"] = np.full(len(ticks), e, np.int64)
        lab["ccw"] = np.full(len(ticks), es.direction(int(e)) == "ccw")
        labs.append(lab)
    return np.concatenate(frames), {k: np.concatenate([b[k] for b in labs]) for k in labs[0]}


def cmd_frames(a):
    OUT.mkdir(parents=True, exist_ok=True)
    ds = open_dataset(DATA, check=False)
    t0 = time.time()
    for name, split, stream in (("gate", "val", EVAL_PICK_STREAMS["heldout_cells"]),
                                ("fresh", "train", EVAL_PICK_STREAMS["train_cells"])):
        fr, lab = picks_set(ds.split(split), stream)
        np.save(OUT / f"{name}_frames.npy", fr)
        np.savez(OUT / f"{name}_labels.npz", **lab)
        print(f"{name}: {fr.shape} ({time.time() - t0:.0f} s)", flush=True)
    es = ds.split("train")
    s = FrameSampler(es, seed=0, stream=13, displace=True)
    fr = np.lib.format.open_memmap(OUT / "fit_frames.npy", "w+", np.uint8, (a.n_train, 64, 64, 3))
    labs = []
    for i in range(0, a.n_train, CHUNK):
        b = s.sample(min(CHUNK, a.n_train - i))
        fr[i : i + len(b["tick"])] = b["frames"]
        lab = dict(b["labels"])
        lab["episode"] = b["episode"]
        lab["ccw"] = np.array([es.direction(int(e)) == "ccw" for e in b["episode"]])
        labs.append(lab)
        if (i // CHUNK) % 16 == 15:
            prog("fit Frames", i + CHUNK, a.n_train, t0)
    fr.flush()
    np.savez(OUT / "fit_labels.npz", **{k: np.concatenate([b[k] for b in labs]) for k in labs[0]})
    print(f"fit: {fr.shape} ({time.time() - t0:.0f} s)", flush=True)


def cmd_encode(a):
    for name in a.encoders:
        enc = E.load(name)
        tag = Path(name).name.split("-", 2)[-1] if Path(name).is_dir() else name  # run dir → "vae-v2"
        t0 = time.time()
        for st in ("gate", "fresh", "fit"):
            fr = np.load(OUT / f"{st}_frames.npy", mmap_mode="r")
            z = np.lib.format.open_memmap(OUT / f"{tag}_{st}.npy", "w+", np.float32, (len(fr), *enc.grid))
            for i in range(0, len(fr), 4096):
                z[i : i + 4096] = enc.encode(np.ascontiguousarray(fr[i : i + 4096])).cpu().numpy()
                if st == "fit" and (i // 4096) % 4 == 3:
                    prog(f"{tag} {st}", min(i + 4096, len(fr)), len(fr), t0)
            z.flush()
            print(f"{tag} {st}: {z.shape} ({time.time() - t0:.0f} s)", flush=True)


def main():
    global OUT, DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=str(OUT))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("frames")
    p.add_argument("--n-train", type=int, default=131_072)
    p = sub.add_parser("encode")
    p.add_argument("encoders", nargs="+")
    a = ap.parse_args()
    OUT, DATA = Path(a.out), a.data
    {"frames": cmd_frames, "encode": cmd_encode}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
