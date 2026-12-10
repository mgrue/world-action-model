"""Readout recipe ticket: candidate readout heads over cached (C, 8, 8) grids (throwaway prototype).

    uv run python .scratch/world-v2-models/prototypes/02-readout-recipe/heads.py INPUT HEAD [--n-train N] [--steps S]

INPUT: vae-v1 | vae-v2 (cached Latents, see cache.py) | pixels (lossless space-to-depth: (192, 8, 8)).
HEAD:
  flat   the harness MLP (SPEC §11.2): per-feature standardised flat grid → 512 → 512 → K
  conv   CoordConv trunk (3 × Conv3x3, 128 ch, GELU) → attention pooling (softmax over the 64 cells,
         4 heads) → MLP 512 → 256 → K. Per-channel standardisation, so translation-equivariant up to
         the two coordinate channels.
  convflat  same trunk, flattened → MLP (no pooling)
One net per gate label group (lateral; relative heading as cos/sin), as the harness. Scores lateral and
relative heading on: gate (val, held-out Tracks), fresh (train Tracks, new Frames), fit (the first 4,096
fitted Frames). Diagnostics: |lateral| error (sign-free) and sign accuracy where |lateral| > 0.5 m.
Appends one JSON line per run to runs/proto-readout/results.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(os.environ.get("PROTO_OUT", "runs/proto-readout"))  # PROTO_OUT=runs/proto-readout/v1: the v1 set
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def wrapdeg(a):
    return np.degrees(np.abs((a + np.pi) % (2 * np.pi) - np.pi))


def load_input(name: str, st: str, n: int | None = None) -> torch.Tensor:
    """Raw rows on dev: uint8 Frames (N, 64, 64, 3) for pixels, else float32 Latents (N, C, 8, 8)."""
    f = OUT / (f"{st}_frames.npy" if name == "pixels" else f"{name}_{st}.npy")
    z = np.load(f, mmap_mode="r")
    return torch.from_numpy(np.ascontiguousarray(z[:n] if n else z)).to(dev)


class Prep:
    """Raw rows → standardised (B, C, 8, 8) float: pixels via space-to-depth (192, 8, 8); per feature
    (flat head, as the harness) or per channel (conv heads) statistics from the first 8,192 fit rows."""

    def __init__(self, pixels: bool, X: torch.Tensor, per_feature: bool, full: bool = False):
        self.pixels, self.full = pixels, full
        x = self.grid(X[:8192])
        dims = (0,) if per_feature else (0, 2, 3)
        self.mu, self.sd = x.mean(dims, keepdim=True), x.std(dims, keepdim=True) + 1e-6

    def grid(self, x):
        if self.pixels:
            x = x.permute(0, 3, 1, 2).float() / 127.5 - 1.0
            x = x if self.full else F.pixel_unshuffle(x, 8)
        return x

    def __call__(self, x):
        return (self.grid(x) - self.mu) / self.sd


def coords(B: int) -> torch.Tensor:
    g = torch.linspace(-1, 1, 8, device=dev)
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    return torch.stack([xx, yy])[None].expand(B, 2, 8, 8)


class Flat(nn.Module):
    def __init__(self, C, K):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(C * 64, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(),
                                 nn.Linear(512, K))

    def forward(self, x):
        return self.net(x)


class Conv(nn.Module):
    def __init__(self, C, K, w=128, heads=4, pool=True, norm=False, depth=3):
        super().__init__()
        self.pool, self.heads = pool, heads
        layers, c = [], C + 2
        for _ in range(depth):
            layers += [nn.Conv2d(c, w, 3, padding=1), *([nn.BatchNorm2d(w)] if norm else []), nn.GELU()]
            c = w
        self.trunk = nn.Sequential(*layers)
        if pool:
            self.att = nn.Conv2d(w, heads, 1)
            self.val = nn.Conv2d(w, w, 1)
            self.mlp = nn.Sequential(nn.Linear(w, 256), nn.GELU(), nn.Linear(256, K))
        else:
            self.mlp = nn.Sequential(nn.Flatten(), nn.Linear(w * 64, 512), nn.GELU(), nn.Linear(512, 256), nn.GELU(),
                                     nn.Linear(256, K))

    def forward(self, x):
        h = self.trunk(torch.cat([x, coords(len(x))], 1))
        if not self.pool:
            return self.mlp(h)
        a = self.att(h).flatten(2).softmax(-1)  # (B, H, 64)
        v = self.val(h).flatten(2)  # (B, w, 64)
        B, w = v.shape[:2]
        v = v.view(B, self.heads, w // self.heads, 64)
        pooled = (v * a[:, :, None]).sum(-1).reshape(B, w)
        return self.mlp(pooled)


class CNN(nn.Module):
    """Full-resolution pixel CNN (the positive control): stride-2 stem 64 → 32 → 16 → 8 with BatchNorm, then the
    conv head (BatchNorm trunk, attention pooling)."""

    def __init__(self, K):
        super().__init__()
        def blk(i, o, st):
            return [nn.Conv2d(i, o, 3, stride=st, padding=1), nn.BatchNorm2d(o), nn.GELU()]
        self.stem = nn.Sequential(*blk(3, 32, 2), *blk(32, 64, 1), *blk(64, 64, 2), *blk(64, 128, 2),
                                  *blk(128, 128, 1))
        self.head = Conv(128, K, norm=True, depth=2)

    def forward(self, x):
        return self.head(self.stem(x))


# Under the dihedral group the Track-relative labels are invariant to rotations; a reflection flips the
# sign of lateral and of relative heading (its sin column). Columns to negate on reflection, per group:
FLIP_COLS = {"lateral": [0], "rel_heading": [1], "abs_lateral": []}
# Decomposed targets live in frame coordinates, so they transform with the image: handled in aug_targets.


def dihedral(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    """uint8 Frames (B, 64, 64, 3): rotate by k·90° and optionally mirror left-right."""
    x = torch.rot90(x, k, (1, 2))
    return torch.flip(x, (2,)) if flip else x


def targets(lab, group):
    if group == "lateral":
        return np.asarray(lab["lateral_m"], np.float64)[:, None]
    if group == "abs_lateral":
        return np.abs(np.asarray(lab["lateral_m"], np.float64))[:, None]
    if group in ("car_axis", "road_axis"):  # axes mod π, as (cos 2a, sin 2a)
        th = np.asarray(lab["theta"], np.float64)
        a = th if group == "car_axis" else th - np.asarray(lab["rel_heading"], np.float64)
        return np.c_[np.cos(2 * a), np.sin(2 * a)]
    if group == "offset":  # centreline → car vector in the frame (m): lateral · right-of-travel normal; nose-free
        tau = np.asarray(lab["theta"], np.float64) - np.asarray(lab["rel_heading"], np.float64)
        lat = np.asarray(lab["lateral_m"], np.float64)
        return np.c_[-lat * np.sin(tau), lat * np.cos(tau)]
    if group in ("xy",):
        return np.c_[lab["x"], lab["y"]].astype(np.float64)
    r = np.asarray(lab["rel_heading" if group == "rel_heading" else "theta"], np.float64)
    return np.c_[np.cos(r), np.sin(r)]


HEAD_KW: dict = {}  # extra Conv kwargs (norm, depth), set from the CLI
AUG: dict = {"on": False}  # dihedral augmentation of raw pixel Frames during training


MONITOR: dict = {}  # optional {"X": gate rows, "Y": gate targets}: print held-out loss during training


def train(head, Xs, prep, Y, steps, seed=0, lr=1e-3, wd=1e-4, batch=256, group=None):
    torch.manual_seed(seed)
    C = prep(Xs[:2]).shape[1]
    net = (Flat(C, Y.shape[1]) if head == "flat" else CNN(Y.shape[1]) if head == "cnn"
           else Conv(C, Y.shape[1], pool=head == "conv", **HEAD_KW)).to(dev)
    mu, sd = Y.mean(0), Y.std(0) + 1e-6
    yraw = torch.tensor(Y, dtype=torch.float32, device=dev)
    mu_t = torch.tensor(mu, dtype=torch.float32, device=dev)
    sd_t = torch.tensor(sd, dtype=torch.float32, device=dev)
    aug = AUG["on"]
    if aug and group not in FLIP_COLS:
        raise ValueError(f"no dihedral rule for group {group!r}")
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    for s in range(steps):
        idx = torch.randint(len(Xs), (batch,), generator=g).to(dev)
        xb, yb = Xs[idx], yraw[idx].clone()
        if aug:  # eighths of the batch, one dihedral element each
            parts, m = [], batch // 8
            for j in range(8):
                sl = slice(j * m, (j + 1) * m if j < 7 else batch)
                parts.append(dihedral(xb[sl], j % 4, j >= 4))
                if j >= 4:
                    for c in FLIP_COLS[group]:
                        yb[sl, c] = -yb[sl, c]
            xb = torch.cat(parts)
        loss = ((net(prep(xb)) - (yb - mu_t) / sd_t) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if s % 2000 == 0 or s == steps - 1:
            msg = f"    step {s + 1}/{steps} loss {loss.item():.4f}"
            if MONITOR.get("Y") is not None:
                with torch.no_grad():
                    net.eval()
                    yg = torch.tensor((MONITOR["Y"] - mu) / sd, dtype=torch.float32, device=dev)
                    msg += f"  held-out {((net(prep(MONITOR['X'])) - yg) ** 2).mean().item():.4f}"
                    net.train()
            print(msg, flush=True)
    net.eval()

    def predict(X):
        with torch.no_grad():
            return np.concatenate([net(prep(X[i : i + 2048])).cpu().numpy() for i in range(0, len(X), 2048)]) * sd + mu
    return predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("head", choices=("flat", "conv", "convflat", "cnn"))
    ap.add_argument("--n-train", type=int, default=65_536)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--tag", default="")
    ap.add_argument("--groups", default="lateral,rel_heading")
    ap.add_argument("--norm", action="store_true", help="BatchNorm in the conv trunk")
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--joint", action="store_true", help="one net for all groups")
    ap.add_argument("--aug", action="store_true", help="dihedral augmentation (pixels only)")
    a = ap.parse_args()
    HEAD_KW.update(norm=a.norm, depth=a.depth)
    AUG["on"] = a.aug
    if (a.aug or a.head == "cnn") and a.input != "pixels":
        raise SystemExit("--aug and the cnn head need raw pixels")
    t0 = time.time()
    X = {st: load_input(a.input, st, a.n_train if st == "fit" else None) for st in ("fit", "gate", "fresh")}
    labs = {st: dict(np.load(OUT / f"{st}_labels.npz")) for st in ("fit", "gate", "fresh")}
    labs["fit"] = {k: v[: a.n_train] for k, v in labs["fit"].items()}
    prep = Prep(a.input == "pixels", X["fit"], a.head == "flat", full=a.head == "cnn")
    X["fitted"] = X["fit"][:4096]
    labs["fitted"] = {k: v[:4096] for k, v in labs["fit"].items()}
    print(f"[{a.input} {a.head} n={a.n_train} steps={a.steps}] loaded {tuple(prep(X['fit'][:2]).shape[1:])} ({time.time() - t0:.0f} s)",
          flush=True)

    res = {"input": a.input, "head": a.head, "norm": a.norm, "depth": a.depth, "aug": a.aug, "joint": a.joint, "n_train": a.n_train, "steps": a.steps, "lr": a.lr, "wd": a.wd,
           "tag": a.tag, "sets": {}}
    preds = {}
    groups = a.groups.split(",")
    res["groups"] = groups
    if a.joint:  # one net, all groups' columns (standardised per column), summed MSE
        tg = lambda lab: np.concatenate([targets(lab, g) for g in groups], 1)  # noqa: E731
        MONITOR.update(X=X["gate"][:2048], Y=tg({k: v[:2048] for k, v in labs["gate"].items()}))
        pr = train(a.head, X["fit"], prep, tg(labs["fit"]), a.steps, lr=a.lr, wd=a.wd, group="joint")
        widths = [targets({k: v[:1] for k, v in labs["gate"].items()}, g).shape[1] for g in groups]
        for st in ("gate", "fresh", "fitted"):
            out, i = pr(X[st]), 0
            for g, w in zip(groups, widths):
                preds.setdefault(st, {})[g] = out[:, i : i + w]
                i += w
        print(f"  joint done ({time.time() - t0:.0f} s)", flush=True)
    for group in ([] if a.joint else groups):
        MONITOR.update(X=X["gate"][:2048], Y=targets({k: v[:2048] for k, v in labs["gate"].items()}, group))
        pr = train(a.head, X["fit"], prep, targets(labs["fit"], group), a.steps, lr=a.lr, wd=a.wd,
                   group=group)
        for st in ("gate", "fresh", "fitted"):
            preds.setdefault(st, {})[group] = pr(X[st])
        print(f"  {group} done ({time.time() - t0:.0f} s)", flush=True)
    q = lambda e: [float(np.percentile(e, p)) for p in (50, 95, 99)]  # noqa: E731
    for st in ("gate", "fresh", "fitted"):
        lab, p = labs[st], preds[st]
        r = res["sets"][st] = {"zero_lateral": q(np.abs(lab["lateral_m"])),
                               "zero_rel_heading": q(wrapdeg(lab["rel_heading"])),
                               "mean_abs_lateral": q(np.abs(np.abs(lab["lateral_m"]) - np.abs(lab["lateral_m"]).mean()))}
        line = f"  {st:6s}"
        if "lateral" in p:
            lat = p["lateral"][:, 0]
            big = np.abs(lab["lateral_m"]) > 0.5
            r["lateral"] = q(np.abs(lat - lab["lateral_m"]))
            r["lateral_sign_acc"] = float(np.mean(np.sign(lat[big]) == np.sign(lab["lateral_m"][big])))
            line += f" lateral {r['lateral'][0]:.3f} / {r['lateral'][1]:.3f} / {r['lateral'][2]:.3f} m (sign {100 * r['lateral_sign_acc']:.1f} %)"
        if "abs_lateral" in p:
            r["abs_lateral"] = q(np.abs(p["abs_lateral"][:, 0] - np.abs(lab["lateral_m"])))
            line += f" |lat| {r['abs_lateral'][0]:.3f} / {r['abs_lateral'][1]:.3f} m (mean-pred p95 {r['mean_abs_lateral'][1]:.3f})"
        for gname, key in (("rel_heading", "rel_heading"), ("theta", "theta")):
            if gname in p:
                ang = np.arctan2(p[gname][:, 1], p[gname][:, 0])
                r[gname] = q(wrapdeg(ang - lab[key]))
                line += f" {gname} {r[gname][0]:.1f} / {r[gname][1]:.1f} / {r[gname][2]:.1f}°"
        if "car_axis" in p and "road_axis" in p:  # derived relative heading: car axis − road axis, in (−90°, 90°]
            ca = np.arctan2(p["car_axis"][:, 1], p["car_axis"][:, 0]) / 2
            ra = np.arctan2(p["road_axis"][:, 1], p["road_axis"][:, 0]) / 2
            der = (ca - ra + np.pi / 2) % np.pi - np.pi / 2
            th, rl = lab["theta"], lab["rel_heading"]
            ax = lambda e: np.degrees(np.abs((e + np.pi / 2) % np.pi - np.pi / 2))  # noqa: E731
            r["car_axis"], r["road_axis"] = q(ax(ca - th)), q(ax(ra - (th - rl)))
            r["rel_derived"] = q(wrapdeg(der - rl))
            line += (f" car axis {r['car_axis'][0]:.1f} / {r['car_axis'][1]:.1f}° road axis {r['road_axis'][0]:.1f} / "
                     f"{r['road_axis'][1]:.1f}° rel(derived) {r['rel_derived'][0]:.1f} / {r['rel_derived'][1]:.1f} / {r['rel_derived'][2]:.1f}°")
        if "offset" in p:
            off = p["offset"]
            r["offset_norm_err"] = q(np.abs(np.hypot(off[:, 0], off[:, 1]) - np.abs(lab["lateral_m"])))
            line += f" |offset| err {r['offset_norm_err'][0]:.3f} / {r['offset_norm_err'][1]:.3f} m"
            if "road_axis" in p and "theta" in p:
                # travel tangent: the road axis direction within 90° of the predicted nose
                ra = np.arctan2(p["road_axis"][:, 1], p["road_axis"][:, 0]) / 2
                thp = np.arctan2(p["theta"][:, 1], p["theta"][:, 0])
                tau = np.where(np.cos(ra - thp) >= 0, ra, ra + np.pi)
                latd = -off[:, 0] * np.sin(tau) + off[:, 1] * np.cos(tau)
                r["lat_derived"] = q(np.abs(latd - lab["lateral_m"]))
                tau_true = lab["theta"] - lab["rel_heading"]  # oracle travel direction: the nose-free part alone
                lato = np.abs(-off[:, 0] * np.sin(tau_true) + off[:, 1] * np.cos(tau_true) - lab["lateral_m"])
                r["lat_oracle_dir"] = q(lato)
                r["nose_acc"] = float(np.mean(np.cos(thp - lab["theta"]) > 0))
                line += (f" lat(derived) {r['lat_derived'][0]:.3f} / {r['lat_derived'][1]:.3f} / {r['lat_derived'][2]:.3f} m"
                         f" [oracle dir {r['lat_oracle_dir'][1]:.3f}] nose {100 * r['nose_acc']:.1f} %")
        if "xy" in p:
            r["xy"] = q(np.hypot(p["xy"][:, 0] - lab["x"], p["xy"][:, 1] - lab["y"]))
            line += f" xy {r['xy'][0]:.2f} / {r['xy'][1]:.2f} m"
        print(line + f"  (zero {r['zero_lateral'][1]:.2f} m / {r['zero_rel_heading'][1]:.1f}°)", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    with open(OUT / "results.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    print(f"done in {res['seconds']:.0f} s")


if __name__ == "__main__":
    main()
