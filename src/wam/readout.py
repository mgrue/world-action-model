"""Track-relative readout of a frozen Encoder (world v2 SPEC §11): does a Latent grid say where the car is
relative to the road?

    ro = readout.fit(enc, ds)                        # 65,536 Displaced train Frames, train Look; 5 MLPs + ridge
    p = ro.predict(latents)                          # (N, C, 8, 8) → lateral_m, rel_heading, branch, … (+ ridge_…)
    res = readout.evaluate(enc, ro, ds, "test")      # the §11.3 table and the verdict

    uv run python -m wam.readout eval vae-v1 [--split val|test] [--n-train N]

`predict` depends only on the Latents, so it can score imagined future Latents too. A Readout is tied to
its Encoder's card hash and refuses any other Encoder. The gate is the MLP on held-out Tracks × training
Looks; held-out Looks, Probes, ridge and the predict-0 baseline are reported only. Verdicts are on `test`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from toycar.dataset import (
    DEFAULT_DIR,
    EVAL_PICK_STREAMS,
    EVAL_PICKS,
    Dataset,
    EpisodeSet,
    open_dataset,
)
from toycar.look import LOOK_PROBES, V1_COLOUR_PROBES
from toycar.track import CURVATURE_AHEAD_M, Track

from . import encoder as E
from .data import FrameSampler
from .runs import CHECKPOINTS, _git_info, _new_run_dir, _now, _rel, _sha256, data_path

THRESHOLDS = {"version": 1, "lateral_p95_m": 0.25, "lateral_p99_m": 0.5, "rel_heading_p95_deg": 8.0,
              "rel_heading_p99_deg": 16.0}
GATE = (("lateral_p95_m", "lateral_m", "p95"), ("lateral_p99_m", "lateral_m", "p99"),
        ("rel_heading_p95_deg", "rel_heading_deg", "p95"), ("rel_heading_p99_deg", "rel_heading_deg", "p99"))

N_TRAIN = 65_536
TRAIN_STREAM = 13  # world v2 SPEC §18 C12
MLP_HIDDEN = 512
MLP_STEPS = 4000
MLP_BATCH = 256
MLP_LR = 1e-3
MLP_WD = 1e-4
LAMBDAS = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)
HOLDOUT_FRAC = 0.2  # of the train episodes, for the ridge λ choice
ENCODE_CHUNK = 1024
EVAL_FLUSH = 512  # picks rendered before they are encoded and scored
RUNS_DIR = Path("runs/readout")

# Label groups, one MLP each (SPEC §11.2); the ridge fits all columns at once, in this order.
GROUPS: dict[str, int] = {"lateral": 1, "rel_heading": 2, "branch": 3, "curvature": 1, "absolute": 4}
BRANCH_CLASSES = (0, 1, -1)  # class index → label branch id: outer, inner, shared

# The §11.3 cells: key → (row title, pick group, Look). Group "heldout" = the evaluated split's picks
# (stream 10); group "train" = train-split picks (stream 11).
CELLS: dict[str, tuple[str, str, str]] = {
    "gate": ("held-out Tracks × training Looks (GATE)", "heldout", "train"),
    "train_tracks_train_looks": ("train Tracks × training Looks", "train", "train"),
    "train_tracks_heldout_looks": ("train Tracks × held-out Looks", "train", "heldout"),
    "heldout_tracks_heldout_looks": ("held-out Tracks × held-out Looks", "heldout", "heldout"),
    **{f"probe:{p}": (f"Look Probe {p} (held-out Tracks)", "heldout", p) for p in LOOK_PROBES},
    **{f"v1:{p}": (f"v1 colour Probe {p} (regression)", "heldout", p) for p in V1_COLOUR_PROBES},
}
PICK_STREAMS = {"heldout": EVAL_PICK_STREAMS["heldout_cells"], "train": EVAL_PICK_STREAMS["train_cells"]}


def _wrap(a: np.ndarray) -> np.ndarray:
    return (np.asarray(a, np.float64) + np.pi) % (2 * np.pi) - np.pi


class _Progress:
    """done / total, elapsed, ETA, flushed: at most every `every` seconds, and at the end."""

    def __init__(self, what: str, total: int, on: bool, every: float = 30.0) -> None:
        self.what, self.total, self.on, self.every = what, total, on, every
        self.t0 = self.last = time.time()

    def __call__(self, done: int) -> None:
        now = time.time()
        if not self.on or (done < self.total and now - self.last < self.every):
            return
        self.last = now
        el = now - self.t0
        eta = el / done * (self.total - done) if done else float("nan")
        print(f"  {self.what}: {done}/{self.total}  {el:.0f} s  ETA {eta:.0f} s", flush=True)


# -- labels → targets → predictions ----------------------------------------------------------
def targets(labels: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per label group, the float64 (n, K) regression targets of `EpisodeSet.labels`-style labels."""
    b = np.asarray(labels["branch"]).astype(np.int64)
    cls = np.select([b == 0, b == 1], [0, 1], 2)
    th = np.asarray(labels["theta"], np.float64)
    rel = np.asarray(labels["rel_heading"], np.float64)
    return {
        "lateral": np.asarray(labels["lateral_m"], np.float64)[:, None],
        "rel_heading": np.c_[np.cos(rel), np.sin(rel)],
        "branch": np.eye(3)[cls],
        "curvature": np.asarray(labels["curvature_ahead"], np.float64)[:, None],
        "absolute": np.c_[labels["x"], labels["y"], np.cos(th), np.sin(th)].astype(np.float64),
    }


def _decode(cols: dict[str, np.ndarray], prefix: str = "") -> dict[str, np.ndarray]:
    """Group outputs (as `targets`) → per-label predictions, in `EpisodeSet.labels` units."""
    a = cols["absolute"]
    return {
        f"{prefix}lateral_m": cols["lateral"][:, 0].astype(np.float64),
        f"{prefix}rel_heading": np.arctan2(cols["rel_heading"][:, 1], cols["rel_heading"][:, 0]).astype(np.float64),
        f"{prefix}branch": np.asarray(BRANCH_CLASSES, np.int8)[cols["branch"].argmax(1)],
        f"{prefix}curvature_ahead": cols["curvature"][:, 0].astype(np.float64),
        f"{prefix}x": a[:, 0].astype(np.float64),
        f"{prefix}y": a[:, 1].astype(np.float64),
        f"{prefix}theta": np.arctan2(a[:, 3], a[:, 2]).astype(np.float64),
    }


def _split_cols(Y: np.ndarray) -> dict[str, np.ndarray]:
    out, i = {}, 0
    for g, k in GROUPS.items():
        out[g] = Y[:, i : i + k]
        i += k
    return out


def curvature_scored(track: Track, station_m: np.ndarray, direction: str) -> np.ndarray:
    """False for poses within CURVATURE_AHEAD_M before the fork section's entry in travel direction (the
    Fork for cw, the Merge for ccw): there curvature ahead depends on the Branch still to be chosen."""
    sgn = 1.0 if direction == "cw" else -1.0
    entry = track.fork_station_m if sgn > 0 else track.merge_station_m
    d = ((entry - np.asarray(station_m, np.float64)) * sgn) % track.length_m
    return d > CURVATURE_AHEAD_M


def _mlp(d_in: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, MLP_HIDDEN), nn.GELU(), nn.Linear(MLP_HIDDEN, MLP_HIDDEN), nn.GELU(),
                         nn.Linear(MLP_HIDDEN, d_out))


def _train_mlp(Xs: Tensor, Y: np.ndarray, seed: int, steps: int) -> tuple[nn.Sequential, np.ndarray, np.ndarray]:
    """One group's MLP on standardised inputs (Step 10a ticket 01 recipe, verbatim)."""
    torch.manual_seed(seed)
    mu, sd = Y.mean(0), Y.std(0) + 1e-6
    yt = torch.tensor((Y - mu) / sd, dtype=torch.float32)
    net = _mlp(Xs.shape[1], Y.shape[1])
    opt = torch.optim.AdamW(net.parameters(), MLP_LR, weight_decay=MLP_WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(len(Xs), (MLP_BATCH,), generator=g)
        loss = ((net(Xs[idx]) - yt[idx]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, mu, sd


def _gram(Xs: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(Xbᵀ Xb, Xbᵀ Y) with a bias column, in float64, accumulated in chunks."""
    D = Xs.shape[1] + 1
    A, B = np.zeros((D, D)), np.zeros((D, Y.shape[1]))
    for i in range(0, len(Xs), 8192):
        xb = np.c_[Xs[i : i + 8192].astype(np.float64), np.ones(len(Xs[i : i + 8192]))]
        A += xb.T @ xb
        B += xb.T @ Y[i : i + 8192]
    return A, B


def _ridge_solve(A: np.ndarray, B: np.ndarray, lam: float) -> np.ndarray:
    A = A.copy()
    A[np.diag_indices(len(A) - 1)] += lam  # no penalty on the bias
    return np.linalg.solve(A, B)


def _ridge_apply(Xs: np.ndarray, W: np.ndarray) -> np.ndarray:
    return Xs.astype(np.float64) @ W[:-1] + W[-1]


def _gate_score(pred: dict[str, np.ndarray], lab: dict[str, np.ndarray]) -> float:
    """The ridge λ rule: lateral p95 / bar + relative heading p95 / bar."""
    lat = np.abs(pred["lateral_m"] - lab["lateral_m"])
    head = np.degrees(np.abs(_wrap(pred["rel_heading"] - lab["rel_heading"])))
    return float(np.percentile(lat, 95)) / THRESHOLDS["lateral_p95_m"] + \
        float(np.percentile(head, 95)) / THRESHOLDS["rel_heading_p95_deg"]


# -- the Readout -----------------------------------------------------------------------------
class Readout:
    """Frozen heads over one Encoder's flattened (C, 8, 8) Latents: an MLP per label group (the gate) and
    one ridge over all groups (reported)."""

    def __init__(self, *, encoder_card_sha256: str, encoder_name: str | None, grid: Sequence[int],
                 x_mu: np.ndarray, x_sd: np.ndarray, heads: dict[str, tuple[nn.Module, np.ndarray, np.ndarray]],
                 ridge_w: np.ndarray, ridge_lambda: float, majority_branch: int, meta: dict) -> None:
        self.encoder_card_sha256 = encoder_card_sha256
        self.encoder_name = encoder_name
        self.grid = tuple(int(g) for g in grid)
        self.x_mu = np.asarray(x_mu, np.float32)
        self.x_sd = np.asarray(x_sd, np.float32)
        self.heads = heads
        self.ridge_w = np.asarray(ridge_w, np.float64)
        self.ridge_lambda = float(ridge_lambda)
        self.majority_branch = int(majority_branch)
        self.meta = meta

    def _standardise(self, latents: np.ndarray | Tensor) -> np.ndarray:
        z = latents.detach().cpu().numpy() if isinstance(latents, Tensor) else np.asarray(latents)
        if tuple(z.shape[1:]) != self.grid:
            raise ValueError(f"latents must be (N, {', '.join(map(str, self.grid))}), got {tuple(z.shape)}")
        return (z.reshape(len(z), -1).astype(np.float32) - self.x_mu) / self.x_sd

    def predict(self, latents: np.ndarray | Tensor) -> dict[str, np.ndarray]:
        """(N, C, 8, 8) Latents → per-label (N,) predictions: `lateral_m`, `rel_heading` (rad), `branch`
        (0 outer, 1 inner, −1 shared), `curvature_ahead`, `x`, `y`, `theta` from the MLPs, and the same
        keys prefixed `ridge_` from the ridge."""
        xs = self._standardise(latents)
        xt = torch.from_numpy(xs)
        cols = {}
        with torch.no_grad():
            for g, (net, mu, sd) in self.heads.items():
                cols[g] = net(xt).numpy().astype(np.float64) * sd + mu
        return {**_decode(cols), **_decode(_split_cols(_ridge_apply(xs, self.ridge_w)), "ridge_")}

    def check_encoder(self, encoder: E.Encoder) -> None:
        have = E.card_sha256(encoder.card)
        if have != self.encoder_card_sha256:
            raise ValueError(f"this Readout was fitted on Encoder {self.encoder_name!r} (card sha256 "
                             f"{self.encoder_card_sha256[:12]}…), not on {encoder.name!r} ({have[:12]}…)")
        if tuple(encoder.grid) != self.grid:
            raise ValueError(f"Encoder grid {tuple(encoder.grid)} != the Readout's {self.grid}")

    def save(self, path: str | Path) -> None:
        torch.save({
            "format": 1, "encoder_card_sha256": self.encoder_card_sha256, "encoder_name": self.encoder_name,
            "grid": list(self.grid), "x_mu": torch.from_numpy(self.x_mu), "x_sd": torch.from_numpy(self.x_sd),
            "heads": {g: {"state_dict": net.state_dict(), "mu": torch.from_numpy(mu), "sd": torch.from_numpy(sd)}
                      for g, (net, mu, sd) in self.heads.items()},
            "ridge_w": torch.from_numpy(self.ridge_w), "ridge_lambda": self.ridge_lambda,
            "majority_branch": self.majority_branch, "meta": json.dumps(self.meta),
        }, Path(path))

    @classmethod
    def load(cls, path: str | Path, encoder: E.Encoder) -> Readout:
        """A saved Readout (a heads.pt file or the run directory holding one); refuses another Encoder."""
        p = Path(path)
        if p.is_dir():
            p = p / "heads.pt"
        d = torch.load(p, map_location="cpu", weights_only=True)
        D = int(np.prod(d["grid"]))
        heads = {}
        for g, h in d["heads"].items():
            net = _mlp(D, GROUPS[g])
            net.load_state_dict(h["state_dict"])
            net.eval()
            for q in net.parameters():
                q.requires_grad_(False)
            heads[g] = (net, h["mu"].numpy(), h["sd"].numpy())
        ro = cls(encoder_card_sha256=d["encoder_card_sha256"], encoder_name=d["encoder_name"], grid=d["grid"],
                 x_mu=d["x_mu"].numpy(), x_sd=d["x_sd"].numpy(), heads=heads, ridge_w=d["ridge_w"].numpy(),
                 ridge_lambda=d["ridge_lambda"], majority_branch=d["majority_branch"], meta=json.loads(d["meta"]))
        ro.check_encoder(encoder)
        return ro


def _encode_flat(encoder: E.Encoder, frames: np.ndarray) -> np.ndarray:
    out = [encoder.encode(frames[i : i + ENCODE_CHUNK]).detach().cpu().numpy().astype(np.float32)
           for i in range(0, len(frames), ENCODE_CHUNK)]
    z = np.concatenate(out) if out else np.empty((0, *encoder.grid), np.float32)
    if tuple(z.shape[1:]) != tuple(encoder.grid):
        raise ValueError(f"Encoder {encoder.name!r} gave {tuple(z.shape[1:])}, its grid is {tuple(encoder.grid)}")
    return z.reshape(len(z), -1)


def fit(encoder: E.Encoder, ds: Dataset, *, n_train: int = N_TRAIN, seed: int = 0, steps: int = MLP_STEPS,
        progress: bool = True) -> Readout:
    """Fit the readout heads on `n_train` Displaced Frames from `FrameSampler(train, seed, stream 13,
    displace=True)` (train Tracks × the train Look) through the frozen Encoder (SPEC §11.2)."""
    card_sha = E.card_sha256(encoder.card)
    if n_train < 2:
        raise ValueError(f"n_train must be ≥ 2, got {n_train}")
    t0 = time.time()
    es = ds.split("train")
    sampler = FrameSampler(es, seed=seed, stream=TRAIN_STREAM, displace=True)
    D = int(np.prod(encoder.grid))
    X = np.empty((n_train, D), np.float32)
    episode = np.empty(n_train, np.int64)
    labels: list[dict] = []
    prog = _Progress("readout train Frames", n_train, progress)
    for i in range(0, n_train, ENCODE_CHUNK):
        s = sampler.sample(min(ENCODE_CHUNK, n_train - i))
        X[i : i + len(s["tick"])] = _encode_flat(encoder, s["frames"])
        episode[i : i + len(s["tick"])] = s["episode"]
        labels.append(s["labels"])
        prog(i + len(s["tick"]))
    lab = {k: np.concatenate([b[k] for b in labels]) for k in labels[0]}
    tg = targets(lab)
    Y = np.concatenate([tg[g] for g in GROUPS], 1)

    x_mu, x_sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - x_mu) / x_sd
    del X

    # ridge: λ by lateral p95 / 0.25 + heading p95 / 8 on a 20 % episode hold-out, then refit on all
    E_n = len(es)
    hold_eps = np.random.default_rng(seed).choice(E_n, max(1, round(E_n * HOLDOUT_FRAC)), replace=False) \
        if E_n >= 2 else np.empty(0, np.int64)
    hold = np.isin(episode, hold_eps)
    A_tr, B_tr = _gram(Xs[~hold], Y[~hold])
    sweep = {}
    if hold.any() and (~hold).any():
        lab_h = {k: v[hold] for k, v in lab.items()}
        for lam in LAMBDAS:
            W = _ridge_solve(A_tr, B_tr, lam)
            sweep[lam] = _gate_score(_decode(_split_cols(_ridge_apply(Xs[hold], W))), lab_h)
        lam = min(sweep, key=sweep.get)
        A_h, B_h = _gram(Xs[hold], Y[hold])
        A_all, B_all = A_tr + A_h, B_tr + B_h
    else:
        lam, A_all, B_all = 1.0, A_tr, B_tr
    ridge_w = _ridge_solve(A_all, B_all, lam)
    if progress:
        print(f"  ridge λ = {lam:g} ({time.time() - t0:.0f} s)", flush=True)

    xt = torch.from_numpy(Xs)
    heads = {}
    for k, g in enumerate(GROUPS):
        heads[g] = _train_mlp(xt, tg[g], seed, steps)
        if progress:
            el = time.time() - t0
            print(f"  readout MLPs: {k + 1}/{len(GROUPS)} ({g})  {el:.0f} s", flush=True)

    vals, counts = np.unique(lab["branch"], return_counts=True)
    meta = {"n_train": n_train, "seed": seed, "steps": steps, "stream": TRAIN_STREAM, "look": "train",
            "split": "train", "lambda": lam, "lambda_sweep": {f"{k:g}": v for k, v in sweep.items()},
            "holdout_episodes": int(len(hold_eps)), "fit_s": round(time.time() - t0, 1)}
    return Readout(encoder_card_sha256=card_sha, encoder_name=encoder.name, grid=encoder.grid, x_mu=x_mu, x_sd=x_sd,
                   heads=heads, ridge_w=ridge_w, ridge_lambda=lam, majority_branch=int(vals[counts.argmax()]),
                   meta=meta)


# -- evaluation (SPEC §7.4, §11.3) -----------------------------------------------------------
def _pct(a: np.ndarray, qs: Sequence[int]) -> dict[str, float | None]:
    return {f"p{q}": (float(np.percentile(a, q)) if len(a) else None) for q in qs}


def score(pred: dict[str, np.ndarray], lab: dict[str, np.ndarray], curv_scored: np.ndarray,
          prefix: str = "") -> dict:
    """One §11.3 row: errors |prediction − label| (headings wrapped, in degrees), branch accuracy by argmax,
    curvature ahead only where `curv_scored`, absolute position as Euclidean distance in metres."""
    g = lambda k: pred[prefix + k]  # noqa: E731
    lat = np.abs(g("lateral_m") - lab["lateral_m"])
    head = np.degrees(np.abs(_wrap(g("rel_heading") - lab["rel_heading"])))
    m = np.asarray(curv_scored, bool)
    curv = np.abs(g("curvature_ahead") - lab["curvature_ahead"])[m]
    out = {"frames": int(len(lat)), "lateral_m": _pct(lat, (50, 95, 99)), "rel_heading_deg": _pct(head, (50, 95, 99)),
           "branch_acc": float(np.mean(g("branch") == lab["branch"])) if len(lat) else None,
           "curvature_ahead": {**_pct(curv, (50, 95)), "frames": int(m.sum())}}
    if prefix + "x" in pred:
        pos = np.hypot(g("x") - lab["x"], g("y") - lab["y"])
        ah = np.degrees(np.abs(_wrap(g("theta") - lab["theta"])))
        out["abs_pos_p95_m"] = _pct(pos, (95,))["p95"]
        out["abs_heading_p95_deg"] = _pct(ah, (95,))["p95"]
    else:
        out["abs_pos_p95_m"] = out["abs_heading_p95_deg"] = None
    return out


def verdict(gate: dict, split: str) -> dict:
    """The four gate numbers against THRESHOLDS. A verdict only on `test`; `val` is development."""
    checks = {}
    for key, metric, q in GATE:
        v = gate[metric][q]
        checks[key] = {"value": v, "bar": THRESHOLDS[key], "pass": v is not None and v <= THRESHOLDS[key]}
    ok = all(c["pass"] for c in checks.values())
    return {"split": split, "pass": ok, "verdict": ("PASS" if ok else "FAIL") if split == "test" else None,
            "checks": checks, "thresholds_version": THRESHOLDS["version"],
            **({"note": "development split, no verdict"} if split != "test" else {})}


_WORKER: dict = {}


def _worker_init(path: str) -> None:
    warnings.simplefilter("ignore")
    torch.set_num_threads(1)
    _WORKER["ds"] = open_dataset(path, check=False)


def _render_episode(es: EpisodeSet, e: int, ticks: list[int], looks: Sequence[str]) -> tuple[np.ndarray, dict]:
    """Episode e's Displaced Frames at `ticks` under every Look, (L, n, 64, 64, 3), and their labels."""
    frames = np.stack([es.frames(e, ticks, look, displace=True) for look in looks])
    lab = es.labels(e, ticks, displace=True)
    lab["curv_scored"] = curvature_scored(es.track(e), lab["station_m"], es.direction(e))
    return frames, lab


def _render_job(job: tuple[str, int, list[int], tuple[str, ...]]) -> tuple[np.ndarray, dict]:
    split, e, ticks, looks = job
    return _render_episode(_WORKER["ds"].split(split), e, ticks, looks)


def _predict_group(encoder: E.Encoder, readout: Readout, ds: Dataset, split: str, picks: np.ndarray,
                   looks: tuple[str, ...], workers: int, progress: bool) -> tuple[dict[str, dict], dict]:
    """Render `picks` of `split` under every Look (episode jobs in a process pool), encode and predict in
    flushes of EVAL_FLUSH picks. Returns per-Look predictions and the labels."""
    es = ds.split(split)
    jobs = []
    for e in np.unique(picks[:, 0]):
        jobs.append((split, int(e), [int(t) for t in picks[picks[:, 0] == e, 1]], looks))
    preds: dict[str, list[dict]] = {lk: [] for lk in looks}
    labs: list[dict] = []
    buf: list[np.ndarray] = []
    prog = _Progress(f"{split} picks × {len(looks)} Looks", len(picks), progress)
    done = 0

    def flush() -> None:
        if not buf:
            return
        fr = np.concatenate(buf, 1)  # (L, n, 64, 64, 3)
        for j, lk in enumerate(looks):
            z = _encode_flat(encoder, fr[j]).reshape(-1, *encoder.grid)
            preds[lk].append(readout.predict(z))
        buf.clear()

    pool = ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=(str(ds.path),)) \
        if workers > 1 and len(jobs) > 1 and ds.path is not None else None
    try:
        it = pool.map(_render_job, jobs, chunksize=max(1, len(jobs) // (workers * 32))) if pool else \
            (_render_episode(es, e, ticks, lks) for _, e, ticks, lks in jobs)
        pending = 0
        for frames, lab in it:
            buf.append(frames)
            labs.append(lab)
            pending += frames.shape[1]
            done += frames.shape[1]
            if pending >= EVAL_FLUSH:
                flush()
                pending = 0
            prog(done)
        flush()
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    lab = {k: np.concatenate([b[k] for b in labs]) for k in labs[0]}
    return {lk: {k: np.concatenate([p[k] for p in ps]) for k in ps[0]} for lk, ps in preds.items()}, lab


def evaluate(encoder: E.Encoder, readout: Readout, ds: Dataset, split: str = "test", *, n: int = EVAL_PICKS,
             workers: int | None = None, progress: bool = True) -> dict:
    """The §11.3 table on `split`: the §7.4 picks rendered as Displaced Frames under every cell's Look,
    plus the ridge row and the predict-0 / majority baseline on the gate cell, and the verdict."""
    if split not in ("val", "test"):
        raise ValueError(f"evaluate scores held-out Tracks: split must be 'val' or 'test', got {split!r}")
    if ds.version < 2:
        raise ValueError(f"{ds.path}: the readout needs Dataset v2 (format_version 2), got {ds.version}")
    readout.check_encoder(encoder)
    workers = workers or os.cpu_count() or 1
    t0 = time.time()
    groups = {g: tuple(dict.fromkeys(lk for _, gg, lk in CELLS.values() if gg == g)) for g in PICK_STREAMS}
    sp_of = {"heldout": split, "train": "train"}
    results = {}
    for g, looks in groups.items():
        picks = ds.split(sp_of[g]).eval_picks(n, PICK_STREAMS[g])
        results[g] = _predict_group(encoder, readout, ds, sp_of[g], picks, looks, workers, progress)
    cells = {}
    for key, (title, g, look) in CELLS.items():
        preds, lab = results[g]
        cells[key] = {"title": title, "split": sp_of[g], "look": look, "stream": PICK_STREAMS[g],
                      **score(preds[look], lab, lab["curv_scored"])}
    preds, lab = results["heldout"]
    gp = preds["train"]
    ridge = {"title": "ridge (gate cell, reported only)", "split": split, "look": "train",
             **score(gp, lab, lab["curv_scored"], prefix="ridge_")}
    zero = {"lateral_m": np.zeros(len(lab["lateral_m"])), "rel_heading": np.zeros(len(lab["lateral_m"])),
            "branch": np.full(len(lab["lateral_m"]), readout.majority_branch, np.int8),
            "curvature_ahead": np.zeros(len(lab["lateral_m"]))}
    baseline = {"title": "predict-0 / majority class (gate cell)", "split": split, "look": "train",
                **score(zero, lab, lab["curv_scored"])}
    return {"split": split, "n_picks": n, "encoder": encoder.name, "encoder_card_sha256": readout.encoder_card_sha256,
            "thresholds": THRESHOLDS, "cells": cells, "ridge": ridge, "baseline": baseline,
            "verdict": verdict(cells["gate"], split), "eval_s": round(time.time() - t0, 1)}


# -- report ----------------------------------------------------------------------------------
def _f(v: float | None, fmt: str) -> str:
    return "—" if v is None else format(v, fmt)


def _row(r: dict) -> str:
    lat, head, cu = r["lateral_m"], r["rel_heading_deg"], r["curvature_ahead"]
    br = r["branch_acc"]
    return (f"| {r['title']} | {r['frames']} | {_f(lat['p50'], '.3f')} / {_f(lat['p95'], '.3f')} / {_f(lat['p99'], '.3f')} "
            f"| {_f(head['p50'], '.1f')} / {_f(head['p95'], '.1f')} / {_f(head['p99'], '.1f')} "
            f"| {_f(None if br is None else 100 * br, '.1f')} % "
            f"| {_f(cu['p50'], '.4f')} / {_f(cu['p95'], '.4f')} | {_f(r['abs_pos_p95_m'], '.2f')} "
            f"| {_f(r['abs_heading_p95_deg'], '.1f')} |")


def verdict_line(v: dict) -> str:
    c = v["checks"]
    nums = (f"lateral p95 {_f(c['lateral_p95_m']['value'], '.3f')} (≤ {c['lateral_p95_m']['bar']}) m, "
            f"p99 {_f(c['lateral_p99_m']['value'], '.3f')} (≤ {c['lateral_p99_m']['bar']}) m, "
            f"rel. heading p95 {_f(c['rel_heading_p95_deg']['value'], '.1f')} (≤ {c['rel_heading_p95_deg']['bar']})°, "
            f"p99 {_f(c['rel_heading_p99_deg']['value'], '.1f')} (≤ {c['rel_heading_p99_deg']['bar']})°; "
            f"thresholds version {v['thresholds_version']}")
    if v["verdict"] is None:
        return f"{v['split']}: development split, no verdict ({nums})"
    return f"verdict: {v['verdict']} ({nums})"


def report(res: dict, title: str) -> str:
    head = ("| cell | Frames | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) | branch acc. "
            "| curv. ahead p50 / p95 (1/m) | abs. pos p95 (m) | abs. heading p95 (°) |\n"
            "|---|---|---|---|---|---|---|---|")
    rows = [_row(r) for r in res["cells"].values()] + [_row(res["ridge"]), _row(res["baseline"])]
    return (f"# Readout: {title}\n\nSplit `{res['split']}`, {res['n_picks']} picks per cell, Displaced Frames; "
            f"MLP rows unless marked. Encoder card sha256 `{res['encoder_card_sha256'][:16]}…`.\n\n"
            + head + "\n" + "\n".join(rows) + f"\n\n**{verdict_line(res['verdict'])}**\n")


# -- CLI (SPEC §11.3) ------------------------------------------------------------------------
def cmd_eval(a) -> int:
    try:
        enc = E.load(a.encoder, device="cpu" if a.cpu else None, root=a.root)
        ds = open_dataset(data_path(a.data), check=True)
        if ds.version < 2:
            raise ValueError(f"{a.data}: the readout needs Dataset v2 (format_version 2), got {ds.version}")
        card_sha = E.card_sha256(enc.card)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    name = enc.name or Path(a.encoder).name
    run = _new_run_dir(a.runs, name)
    commit, dirty = _git_info()
    cfg = {"encoder": name, "encoder_kind": enc.kind, "encoder_grid": list(enc.grid), "encoder_card_sha256": card_sha,
           "dataset": _rel(ds.path), "manifest_sha256": _sha256(ds.path / "manifest.json"), "split": a.split,
           "n_train": a.n_train, "n_eval": a.n_eval, "seed": a.seed, "steps": a.steps, "thresholds": THRESHOLDS,
           "created": _now(), "git_commit": commit, "git_dirty": dirty, "torch_version": torch.__version__,
           "device": str(enc.device), "code_sha256": _sha256(Path(__file__))}
    (run / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"readout {name} on {_rel(ds.path)} → {run}", flush=True)
    ro = fit(enc, ds, n_train=a.n_train, seed=a.seed, steps=a.steps)
    ro.save(run / "heads.pt")
    res = evaluate(enc, ro, ds, a.split, n=a.n_eval, workers=a.workers)
    res["fit"] = ro.meta
    (run / "metrics.json").write_text(json.dumps(res, indent=2) + "\n")
    (run / "report.md").write_text(report(res, name))
    print(report(res, name))
    return 0 if res["verdict"]["verdict"] in (None, "PASS") else 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wam.readout",
                                 description="Track-relative readout of a frozen Encoder (world v2 SPEC §11).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    hide = argparse.SUPPRESS
    p = sub.add_parser("eval", help="fit the readout and write the §11.3 table; exit 0 on PASS (or val), 1 on FAIL")
    p.add_argument("encoder", help="Encoder Checkpoint name or Run directory")
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--n-train", type=int, default=N_TRAIN)
    p.add_argument("--data", default=str(DEFAULT_DIR), help="Dataset v2 directory")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--workers", type=int, default=None, help="render processes (default: all CPUs)")
    p.add_argument("--n-eval", type=int, default=EVAL_PICKS, help=hide)
    p.add_argument("--seed", type=int, default=0, help=hide)
    p.add_argument("--steps", type=int, default=MLP_STEPS, help=hide)
    p.add_argument("--root", type=Path, default=CHECKPOINTS, help=hide)
    p.add_argument("--runs", type=Path, default=RUNS_DIR, help=hide)
    a = ap.parse_args(argv)
    return {"eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
