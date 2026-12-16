"""The Latent cache: every train Frame of a Dataset v2 split encoded once by one frozen Encoder, so WAM
training reads Latents instead of rendering and encoding 3 + K Frames per Window at every step.

A Frame depends only on (episode, tick) under the train Look, so its Latent can be computed once. How exact
that is depends on the device: on MPS the Encoder gives bit-identical Latents for any batch of ≥ 8 Frames
(training encodes ≥ 96), so a batch from a cache built on MPS equals `train.render_batch` + `train.to_batch`
bit for bit and training gives the same weights; on CPU the Latent of a Frame moves by ≈ 1e-5 with the rest
of its batch, so cached training matches uncached training only to float noise. The build never encodes a
batch of fewer than MIN_BATCH Frames.

Layout: `<dataset>/cache/latents_<split>_<encoder card sha256[:16]>.npy`, float32 (n_frames, C, 8, 8),
episode by episode, ticks −PRE … length (the Pre-history Frames the first Windows observe), plus a `.json`
with the Encoder, its card hash, the manifest hash and the shape. `open_cache` checks the json and then a
spot check: SPOT Frames spread over the split, rendered and encoded now, must match their cached Latents
within SPOT_ATOL (float noise is ≤ 1e-5; another Encoder or a changed renderer moves Latents by ≈ 1).

    uv run python -m wam.latents build --encoder runs/proto-nose/20261214-1213-sup16 --data data/step3-v2
    uv run python -m wam.latents list  [--data data/step3-v2]
    uv run python -m wam.latents remove --encoder <name> [--data …]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from toycar.dataset import EpisodeSet, open_dataset
from toycar.observe import OBS_OFFSETS

from . import encoder as Enc
from .model import pose_features
from .runs import CHECKPOINTS, _rel, _sha256, data_path, usable_cpus

FORMAT = 1
PRE = -min(OBS_OFFSETS)  # Pre-history Ticks a Window at t = 0 observes
SPOT = 64  # Frames re-rendered and re-encoded by every open
SPOT_ATOL = 1e-4
CHUNK = 1024  # Frames per Encoder call while building (= compressor.ENCODE_CHUNK)
MIN_BATCH = 64  # the last, short Encoder call is padded to this many Frames


def _ticks(length: int) -> np.ndarray:
    return np.arange(-PRE, int(length) + 1)


class LatentCache:
    """A mapped Latent cache of one split; `batch` replaces `train.render_batch` for `train.to_batch`."""

    def __init__(self, es: EpisodeSet, arr: np.ndarray, meta: dict, path: Path, spot_max: float = float("nan")) -> None:
        self.es, self.arr, self.meta, self.path = es, arr, meta, path
        self.spot_max = spot_max  # max |Δ| of the spot check: 0.0 means exact on this device
        n = es.arrays["length"].astype(np.int64) + 1 + PRE
        self.offsets = np.concatenate([[0], np.cumsum(n)])

    def rows(self, e: np.ndarray, ticks: np.ndarray) -> np.ndarray:
        return self.offsets[e] + ticks + PRE

    def batch(self, w, idx, pose: bool = False) -> dict[str, np.ndarray]:
        """The fields `to_batch` reads for Windows `idx` of `w` (Windows of this split): `latents`
        (B, 3 + K, C, 8, 8) in the order obs then future, and the same Speed reading, Instruction, actions
        (and `pose`) as `render_batch`."""
        if w.episodes is not self.es:
            raise ValueError("these Windows are not from the cached split")
        idx = np.asarray(list(idx), np.int64)
        e = w.index[idx, 0].astype(np.int64)
        t = w.index[idx, 1].astype(np.int64)
        off = np.array(list(OBS_OFFSETS) + [1 + k for k in w.future_frames], np.int64)
        rows = self.rows(e[:, None], t[:, None] + off[None, :])
        lat = self.arr[rows.ravel()].reshape(*rows.shape, *self.arr.shape[1:])
        es, a, H = self.es, self.es.arrays, w.horizon
        out = {"latents": lat,
               "speed_reading": np.stack([es.speed_reading(int(i), [int(j)])[0] for i, j in zip(e, t)]),
               "instruction": np.stack([np.int64(a["instruction"][i]) for i in e]),
               "actions": np.stack([a["clean"][i, j : j + H].copy() for i, j in zip(e, t)])}
        if pose:
            lab = [es.labels(int(i), [int(j)]) for i, j in zip(e, t)]
            out["pose"] = pose_features([x["lateral_m"][0] for x in lab], [x["rel_heading"][0] for x in lab],
                                        [a["states"][i, j][3] for i, j in zip(e, t)]).reshape(len(idx), -1)
        return out


# -- paths and identity ---------------------------------------------------------------------
def paths(data: Path, split: str, card_sha: str) -> tuple[Path, Path]:
    d = Path(data) / "cache"
    stem = f"latents_{split}_{card_sha[:16]}"
    return d / f"{stem}.npy", d / f"{stem}.json"


def _expect(data: Path, es: EpisodeSet, encoder: str, card_sha: str, grid) -> dict:
    n = int((es.arrays["length"].astype(np.int64) + 1 + PRE).sum())
    return {"format": FORMAT, "split": es.name, "look": "train", "pre": PRE, "encoder": str(encoder),
            "encoder_card_sha256": card_sha, "manifest_sha256": _sha256(Path(data) / "manifest.json"),
            "episodes": len(es), "shape": [n, *[int(g) for g in grid]], "dtype": "float32"}


def _spot(es: EpisodeSet, n: int = SPOT) -> tuple[np.ndarray, np.ndarray]:
    """n (episode, tick) pairs spread evenly over the split's episodes, ticks seeded, Pre-history included."""
    E = len(es)
    rng = np.random.default_rng([0, 77])
    e = np.unique(np.linspace(0, E - 1, min(n, E)).round().astype(np.int64))
    t = np.array([rng.integers(-PRE, int(es.arrays["length"][i]) + 1) for i in e], np.int64)
    return e, t


# -- build ----------------------------------------------------------------------------------
_W: dict = {}


def _worker_init(data: str, split: str) -> None:
    torch.set_num_threads(1)
    es = open_dataset(Path(data), check=False).split(split)
    if es.version >= 2:
        es.background_cache("train", build=False)
    _W["es"] = es


def _render(e: int) -> np.ndarray:
    es = _W["es"]
    return es.frames(e, _ticks(es.arrays["length"][e]), "train")


def build(data: Path, encoder: str, *, split: str = "train", device=None, root: Path = CHECKPOINTS,
          workers: int | None = None) -> Path:
    """Render every Frame of the split (worker processes, in episode order), encode it on `device` and write
    the cache atomically."""
    from .compressor import pick_device

    data = data_path(data)
    dev = pick_device(device)
    es = open_dataset(data, check=False).split(split)
    if es.version >= 2:
        es.background_cache("train", workers=workers or usable_cpus())  # built first: the workers only map it
    enc = Enc.load(encoder, device=dev, root=root)
    card_sha = Enc.card_sha256(Enc.card_of(encoder, root))
    expect = _expect(data, es, encoder, card_sha, enc.grid)
    npy, meta = paths(data, split, card_sha)
    npy.parent.mkdir(parents=True, exist_ok=True)
    tmp = npy.with_name(npy.stem + ".tmp.npy")
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=tuple(expect["shape"]))
    E, N = len(es), expect["shape"][0]
    workers = workers or max(1, usable_cpus() - 1)
    print(f"Latent cache: {E} episodes, {N:,} Frames of {_rel(data)} {split}, Encoder {encoder} on {dev}, "
          f"{workers} render workers → {_rel(npy)} ({arr.nbytes / 2**30:.1f} GiB)", flush=True)
    t0, pos, done, buf = time.time(), 0, 0, np.empty((0, 64, 64, 3), np.uint8)
    last = 0.0

    def encode(f: np.ndarray) -> np.ndarray:
        n = len(f)
        if n < MIN_BATCH:  # small batches take other kernels on MPS: pad with copies, keep the first n
            f = np.concatenate([f, np.repeat(f[-1:], MIN_BATCH - n, 0)])
        return enc.encode(torch.from_numpy(f)).cpu().numpy()[:n]

    with ProcessPoolExecutor(workers, initializer=_worker_init, initargs=(str(data), split)) as pool:
        for frames in pool.map(_render, range(E), chunksize=4):
            buf = np.concatenate([buf, frames])
            done += 1
            while len(buf) >= CHUNK or (done == E and len(buf)):
                f, buf = buf[:CHUNK], buf[CHUNK:]
                arr[pos : pos + len(f)] = encode(f)
                pos += len(f)
            el = time.time() - t0
            if el - last >= 30 or done == E:
                last = el
                print(f"  {done}/{E} episodes, {pos:,}/{N:,} Frames, {el / 60:5.1f} min, "
                      f"ETA {el / done * (E - done) / 60:5.1f} min", flush=True)
    if pos != N:
        raise RuntimeError(f"wrote {pos} Frames, expected {N}")
    arr.flush()
    del arr
    os.replace(tmp, npy)
    meta.write_text(json.dumps({**expect, "device": dev.type, "torch_version": torch.__version__,
                                "built_s": round(time.time() - t0, 1)}, indent=2) + "\n")
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return npy


# -- open -----------------------------------------------------------------------------------
def open_cache(es: EpisodeSet, data: Path, encoder: str, enc, *, root: Path = CHECKPOINTS) -> LatentCache:
    """Map the split's cache for `encoder` and spot-check it against `enc` (loaded on the training device).
    Missing → FileNotFoundError; stale or not exact on this device → ValueError."""
    data = data_path(data)
    card_sha = Enc.card_sha256(Enc.card_of(encoder, root))
    npy, meta = paths(data, es.name, card_sha)
    if not (npy.exists() and meta.exists()):
        raise FileNotFoundError(f"no Latent cache {_rel(npy)}; build it with "
                                f"`python -m wam.latents build --encoder {encoder} --data {_rel(data)}`")
    m = json.loads(meta.read_text())
    want = _expect(data, es, encoder, card_sha, enc.grid)
    bad = {k: (m.get(k), v) for k, v in want.items() if k != "encoder" and m.get(k) != v}
    if bad:
        raise ValueError(f"Latent cache {_rel(npy)} is stale: {bad}")
    arr = np.load(npy, mmap_mode="r")
    if list(arr.shape) != want["shape"] or arr.dtype != np.float32:
        raise ValueError(f"Latent cache {_rel(npy)} has shape {arr.shape} {arr.dtype}, expected {want['shape']}")
    e, t = _spot(es)
    fr = np.stack([es.frames(int(i), [int(j)], "train")[0] for i, j in zip(e, t)])
    fresh = enc.encode(torch.from_numpy(fr)).cpu().numpy()
    off = LatentCache(es, arr, m, npy).rows(e, t)
    spot_max = float(np.abs(fresh - arr[off]).max())
    if not spot_max <= SPOT_ATOL:
        raise ValueError(f"Latent cache {_rel(npy)} differs from the Encoder on {enc.device} by up to "
                         f"{spot_max:.3g} (built on {m.get('device')}): remove it and rebuild it")
    return LatentCache(es, arr, m, npy, spot_max)


# -- CLI ------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wam.latents", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build (or rebuild) the cache of one split for one Encoder")
    b.add_argument("--encoder", required=True)
    b.add_argument("--data", default="data/step3-v2")
    b.add_argument("--split", default="train")
    b.add_argument("--device", choices=["mps", "cuda", "cpu"])
    b.add_argument("--workers", type=int)
    b.add_argument("--root", type=Path, default=CHECKPOINTS, help=argparse.SUPPRESS)
    ls = sub.add_parser("list", help="the caches of a Dataset and their sizes")
    ls.add_argument("--data", default="data/step3-v2")
    rm = sub.add_parser("remove", help="delete one Encoder's caches")
    rm.add_argument("--encoder", required=True)
    rm.add_argument("--data", default="data/step3-v2")
    rm.add_argument("--root", type=Path, default=CHECKPOINTS, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    data = data_path(a.data)
    if a.cmd == "build":
        build(data, a.encoder, split=a.split, device=a.device, root=a.root, workers=a.workers)
        return 0
    if a.cmd == "list":
        for meta in sorted((data / "cache").glob("latents_*.json")):
            m = json.loads(meta.read_text())
            npy = meta.with_suffix(".npy")
            size = npy.stat().st_size / 2**30 if npy.exists() else float("nan")
            print(f"{meta.stem}: {m['split']}, Encoder {m['encoder']}, built on {m.get('device')}, {size:.1f} GiB")
        return 0
    card_sha = Enc.card_sha256(Enc.card_of(a.encoder, a.root))
    gone = 0
    for p in (data / "cache").glob(f"latents_*_{card_sha[:16]}.*"):
        p.unlink()
        gone += 1
    print(f"removed {gone} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
