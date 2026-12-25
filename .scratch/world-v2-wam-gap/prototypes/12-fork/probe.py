"""PROTOTYPE, throwaway: do an Encoder's frozen Latents hold the Fork? (ticket 12)

Trains two small heads on frozen Latents of train Fork Windows (entry 1..12, no Instruction given):
- the steer of both Branches (counterfactual Expert references, raw sign) from the three observed Frames;
- the road map (64 x 64) from the Frame at t.
Scores them on the 512 fixed val Fork Windows. ~2-3 min per Encoder and seed on the M1 Pro.

    caffeinate -i uv run python .scratch/world-v2-wam-gap/prototypes/12-fork/probe.py [ENCODER ...] [--seeds 0 1]
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from toycar.dataset import open_dataset
from toycar.observe import OBS_OFFSETS
from toycar.render import _ROAD, _classes
from wam import encoder as Enc
from wam import evaluate as E
from wam.compressor import pick_device
from wam.readout import GateHead

DATA, H = "data/step3-v2", 16
_splits: dict = {}


def split(name):
    if name not in _splits:
        _splits[name] = open_dataset(DATA, check=False).split(name)
    return _splits[name]


def job(args):
    name, rows = args
    es, cf, out = split(name), E.Counterfactual(H), []
    for e, t in rows:
        e, t = int(e), int(t)
        sign = 1.0 if es.arrays["direction"][e] == 0 else -1.0  # references are Direction-normalised: back to raw
        out.append((es.frames(e, [t + o for o in OBS_OFFSETS], "train"), cf.window(es, e, t) * sign,
                    _classes(es.track_spec(e), 64) == _ROAD))
    return [np.stack(x) for x in zip(*out)]


def load(name, idx, workers):
    """Frames (n, 3, 64, 64, 3), steer references (n, 2, H), road masks (n, 64, 64)."""
    jobs, out, t0 = [(name, idx[i:i + 100]) for i in range(0, len(idx), 100)], [], time.time()
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(job, jobs), 1):
            out.append(r)
            if i % 40 == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"{name} {i}/{len(jobs)}  {el:.0f} s  ETA {el / i * (len(jobs) - i):.0f} s", flush=True)
    return [np.concatenate(x) for x in zip(*out)]


class RoadHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 128, 3, padding=1),
                                 nn.GELU(), nn.Conv2d(128, 64, 1))

    def forward(self, z):
        return F.pixel_shuffle(self.net(z), 8)[:, 0]


def run(z, steer, road, zv, steer_v, road_v, seed, steps, dev):
    torch.manual_seed(seed)
    c = z.shape[2]
    head, rh = GateHead(3 * c, 2 * H).to(dev), RoadHead(c).to(dev)
    opt = torch.optim.AdamW([*head.parameters(), *rh.parameters()], 1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    y, m = torch.from_numpy(steer).float().flatten(1), torch.from_numpy(road).float()
    rng, t0 = np.random.default_rng(seed), time.time()
    for k in range(1, steps + 1):
        b = torch.from_numpy(rng.integers(len(z), size=256))
        q = z[b].to(dev)
        loss = F.mse_loss(head(q.flatten(1, 2)), y[b].to(dev)) \
            + F.binary_cross_entropy_with_logits(rh(q[:, -1]), m[b].to(dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if k % 500 == 0 or k == steps:
            el = time.time() - t0
            print(f"  seed {seed} step {k}/{steps}  loss {loss.item():.4f}  {el:.0f} s  "
                  f"ETA {el / k * (steps - k):.0f} s", flush=True)
    with torch.no_grad():
        p = head(zv.flatten(1, 2)).cpu().numpy().reshape(-1, 2, H)
        r = (rh(zv[:, -1]) > 0).cpu().numpy()
    right = [float((E.classify(p[:, b], steer_v[:, 0], steer_v[:, 1])[0] == b).mean()) for b in (0, 1)]
    return (f"right Branch outer {right[0]:.3f} inner {right[1]:.3f}  steer RMSE "
            f"{np.sqrt(((p - steer_v) ** 2).mean()):.3f}  road IoU {(r & road_v).sum() / (r | road_v).sum():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("encoders", nargs="*", default=["runs/proto-nose/20261214-1213-sup16", "vae-v2"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--windows", type=int, default=20_000)
    ap.add_argument("--steps", type=int, default=4_000)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    w = split("train").windows(horizon=H, future_frames=())
    w = w.subset(w.approaches_section)
    entry = E.fork_info(w).entry
    ok = np.nonzero((entry >= 1) & (entry <= E.MAX_ENTRY))[0]
    pick = np.sort(np.random.default_rng(0).choice(ok, min(a.windows, len(ok)), replace=False))
    x, steer, road = load("train", w.index[pick][:, :2], a.workers)
    val = E.subsets(open_dataset(DATA, check=False), H).fork.index[:, :2]
    xv, steer_v, road_v = load("val", val, a.workers)
    dev = pick_device(None)
    for name in a.encoders:
        enc = Enc.load(name, device=dev)
        z = torch.cat([enc.encode(x[i:i + 256]).cpu() for i in range(0, len(x), 256)])
        zv = enc.encode(xv).clone()
        for seed in a.seeds:
            print(f"{name} seed {seed}: {run(z, steer, road, zv, steer_v, road_v, seed, a.steps, dev)}", flush=True)


if __name__ == "__main__":
    main()
