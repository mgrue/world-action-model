"""PROTOTYPE, throwaway (world v2 models ticket 05, "An Encoder that keeps the nose").

Warm-start fine-tunes of `vae-v2` (runs/vae/20261210-1018-vae-v2) for nose-keeping Encoder candidates. Each writes a
Run directory that `wam.readout eval <run> --split val` and `wam.compressor eval <run>` read like a `vae` Run.

    uv run python .scratch/world-v2-models/prototypes/05-nose-encoder/pilot.py --name ft-lam30            # longer
    ... --name ft-lam100 --lam 100                                                                    # higher λ
    ... --name ft-nose --nose-w 100                                                                   # nose weight
    ... --name ft-idm --idm 0.05                                                                      # + IDM anchor
    ... --name ft-jepa --jepa 1 --idm 0.05                                                            # temporal JEPA + IDM
    ... --name ft-fwd --fwd 0.05                                      # round 2: VAE + action-conditioned forward prediction
    ... --name vae-z64 --init none --z 64 --steps 12000 --lr 1e-3     # round 2: from scratch, 64 channels per cell
    ... --name ft-seg --seg 0.1                                       # round 3: + local class-map target (no pose)
    ... --name sup16 --sup 1 --steps 10000 --workers 6                # round 3: CEILING diagnostic, pose-supervised

Signals (decided with the user): render-time masks as loss weights and recorded actions are allowed; no pose labels.
Batches come from worker processes (prefetch), so throughput is the model step, not the renderer.
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from toycar.dataset import open_dataset
from toycar.render import _classes
from wam import carcheck as cc
from wam import readout as R
from wam import compressor as C
from wam.data import ClipSampler, FrameSampler, idm_stats, idm_target
from wam.runs import _new_run_dir, _now, data_path

INIT = "runs/vae/20261210-1018-vae-v2"
DATA = "data/step3-v2"
GAP = 6
OUT = Path("runs/proto-nose")


# -- data workers ---------------------------------------------------------------------------------------------
def _nose_mask(es, frames: np.ndarray, eps: np.ndarray, cache: dict) -> np.ndarray:
    """Pixels that differ from the empty Track and sit closer to the lit nose colour than to the lit body colour."""
    out = np.zeros(frames.shape[:3], bool)
    for j, e in enumerate(eps):
        e = int(e)
        if e not in cache:
            if len(cache) > 256:
                cache.clear()
            lk = es.look(e, "train")
            cache[e] = (es.background(e, "train").base, cc.lit_colour(lk.body, lk).astype(np.float32),
                        cc.lit_colour(lk.nose, lk).astype(np.float32))
        base, body, nose = cache[e]
        f = frames[j].astype(np.float32)
        car = (frames[j] != base).any(-1)
        out[j] = car & (np.linalg.norm(f - nose, axis=-1) < np.linalg.norm(f - body, axis=-1))
    return out


def set_z(z: int) -> None:
    """Widen the `vae` kind to z channels inside this process (the prototype bypasses the latent contract's 16)."""
    C.Z = z
    C.LATENT_SHAPE = (z, C.GRID, C.GRID)
    C.Compressor.grid = C.LATENT_SHAPE


SEG_W = (1.0, 2.0, 1.0, 10.0, 30.0)  # grass, kerb, road, body, nose: CE class weights


def _class_map(es, frames: np.ndarray, eps: np.ndarray, nose: np.ndarray) -> np.ndarray:
    """(n, 64, 64) int64: grass 0 / kerb 1 / road 2 at the pixel centre (render classes), car pixels body 3 / nose 4."""
    out = np.empty(frames.shape[:3], np.int64)
    for j, e in enumerate(eps):
        out[j] = _classes(es.track_spec(int(e)), 64)
        car = (frames[j] != es.background(int(e), "train").base).any(-1)
        out[j][car] = 3
    out[nose] = 4
    return out


def worker(q, pairs: bool, seed: int, stream: int, batch: int, data: str, seg: bool = False, sup: bool = False) -> None:
    torch.set_num_threads(1)
    es = open_dataset(data_path(data), check=False).split("train")
    cache: dict = {}
    if pairs:
        s = ClipSampler(es, seed=seed, stream=stream, offsets=(0, GAP))
        stats = idm_stats(es, GAP)
    else:
        s = FrameSampler(es, seed=seed, stream=stream, displace=sup)
    while True:
        if pairs:
            b = s.sample(batch // 2)
            frames = np.concatenate([b["frames"][:, 0], b["frames"][:, 1]])  # [t | t + gap]
            car = np.concatenate([b["car_mask"][:, 0], b["car_mask"][:, 1]])
            eps = np.concatenate([b["episode"], b["episode"]])
            ex = b["executed"]  # (n, gap, 2)
            extra = {"y_idm": idm_target(ex, stats), "act": ex.reshape(len(ex), -1).astype(np.float32),
                     "speed": b["speed_reading"][:, :1].astype(np.float32)}
        else:
            b = s.sample(batch)
            frames, car, eps, extra = b["frames"], b["car_mask"], b["episode"], {}
            if sup:
                extra["y_sup"] = R.gate_targets(b["labels"]).astype(np.float32)
        nose = _nose_mask(es, frames, eps, cache)
        if seg:
            extra["cls"] = _class_map(es, frames, eps, nose)
        q.put({"frames": frames, "car": car, "nose": nose, **extra})


# -- heads ----------------------------------------------------------------------------------------------------
class IDMHead(nn.Module):
    """Step 10a's weak IDM head: two convs on the two (16, 8, 8) grids, avg + max pool, linear → mean steer."""

    def __init__(self, z: int = C.Z, width: int = 64) -> None:
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2 * z, width, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(width, width, 3, stride=2, padding=1), nn.GELU())
        self.out = nn.Linear(2 * width, 1)

    def forward(self, a, b):
        h = self.conv(torch.cat([a, b], 1)).flatten(2)
        return self.out(torch.cat([h.mean(-1), h.amax(-1)], -1))[:, 0]


class SegHead(nn.Module):
    """Weak, local: each Latent cell alone → its own 8 × 8 pixels' class logits (1 × 1 convs + pixel shuffle)."""

    def __init__(self, z: int, k: int = 5, width: int = 64) -> None:
        super().__init__()
        self.k = k
        self.net = nn.Sequential(nn.Conv2d(z, width, 1), nn.GELU(), nn.Conv2d(width, k * 64, 1))

    def forward(self, g):
        return F.pixel_shuffle(self.net(g), 8)  # (n, k, 64, 64)


class Predictor(nn.Module):
    """Action-conditioned temporal predictor: grid at t + the gap's actions + speed at t → target grid at t + gap."""

    def __init__(self, z: int = C.Z, cond: int = 2 * GAP + 1, width: int = 128, blocks: int = 4) -> None:
        super().__init__()
        self.inp = nn.Conv2d(z + cond, width, 3, padding=1)
        self.body = nn.Sequential(*[C.Res(width) for _ in range(blocks)])
        self.out = nn.Sequential(C._gn(width), nn.SiLU(), nn.Conv2d(width, z, 3, padding=1))

    def forward(self, g, cond):
        c = cond[:, :, None, None].expand(-1, -1, *g.shape[-2:])
        return self.out(self.body(self.inp(torch.cat([g, c], 1))))


# -- training -------------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--init", default=INIT)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lam", type=float, default=30.0)
    ap.add_argument("--nose-w", type=float, default=0.0, help="extra L1 weight on nose pixels")
    ap.add_argument("--idm", type=float, default=0.0, help="IDM loss weight (pairs batches)")
    ap.add_argument("--jepa", type=float, default=0.0, help="temporal JEPA loss weight; > 0 drops reconstruction")
    ap.add_argument("--fwd", type=float, default=0.0,
                    help="VAE + forward prediction weight: predict the stop-grad μ grid at t + 6 from μ_t + actions")
    ap.add_argument("--seg", type=float, default=0.0, help="local class-map CE weight (render masks as targets)")
    ap.add_argument("--sup", type=float, default=0.0,
                    help="CEILING diagnostic: train the encoder with the readout's gate head on Displaced Frames (pose "
                         "labels; > 0 drops reconstruction). Not a candidate")
    ap.add_argument("--z", type=int, default=16, help="channels per cell (with --init none)")
    ap.add_argument("--ema", type=float, default=0.996)
    ap.add_argument("--var-w", type=float, default=1.0, help="JEPA: per-channel std hinge weight")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stats-frames", type=int, default=16_384)
    ap.add_argument("--eval-frames", type=int, default=4096)
    a = ap.parse_args()

    dev = C.pick_device()
    torch.manual_seed(a.seed)
    if a.z != 16:
        set_z(a.z)
    if a.init == "none":
        icfg = {**C.DEFAULT_CONFIG, "arch": {**C.ARCH, "z": a.z}}
        model = C.VAE(icfg["arch"]).to(dev)
    else:
        init = Path(a.init)
        icfg = json.loads((init / "config.json").read_text())
        ck = C._read_weights(init / "checkpoint.pt")
        model = C.VAE(ck["arch"]).to(dev)
        model.load_state_dict(ck["state_dict"])
    pairs = a.idm > 0 or a.jepa > 0 or a.fwd > 0
    recon = a.jepa == 0 and a.sup == 0

    cfg = {**{k: v for k, v in icfg.items() if k not in ("provenance", "resumes")},
           "name": a.name, "data": DATA, "created": _now(), "prototype": "world-v2-models/05 pilot.py",
           "init": a.init, "pilot": vars(a), "steps": a.steps, "lam": a.lam, "lr": a.lr,
           "stats_frames": a.stats_frames}
    run = _new_run_dir(OUT, a.name)
    (run / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    so = open(run / "stdout.txt", "a")

    def log(msg: str) -> None:
        print(msg, flush=True)
        so.write(msg + "\n")
        so.flush()

    extra_params = []
    idm = pred = tgt = None
    if a.idm > 0:
        idm = IDMHead().to(dev)
        extra_params += list(idm.parameters())
    if a.jepa > 0 or a.fwd > 0:
        pred = Predictor(z=a.z).to(dev)
        extra_params += list(pred.parameters())
    seg = sup = None
    if a.seg > 0:
        seg = SegHead(a.z).to(dev)
        extra_params += list(seg.parameters())
    if a.sup > 0:
        sup = R.GateHead(a.z).to(dev)
        extra_params += list(sup.parameters())
    if a.jepa > 0:
        tgt = copy.deepcopy(model.enc).eval()
        for p in tgt.parameters():
            p.requires_grad_(False)
    trained = list(model.enc.parameters()) + (list(model.dec.parameters()) if recon else []) + extra_params
    opt = torch.optim.AdamW(trained, lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: C.lr_factor(s, a.steps, 200, 0.05))

    ctx = mp.get_context("spawn")
    q = ctx.Queue(maxsize=12)
    procs = [ctx.Process(target=worker, args=(q, pairs, a.seed, 100 + i, a.batch, DATA, a.seg > 0, a.sup > 0),
                         daemon=True)
             for i in range(a.workers)]
    for p in procs:
        p.start()

    gen = torch.Generator(device=dev).manual_seed(a.seed)
    std0 = None
    log(f"{run}: {a.name}, {a.steps} steps × {a.batch}, lr {a.lr}, λ {a.lam}, nose {a.nose_w}, idm {a.idm}, "
        f"jepa {a.jepa}, fwd {a.fwd}, z {a.z}, recon {recon}, on {dev}")
    with open(run / "log.csv", "w") as f:
        f.write("step,loss,rec,kl,idm,idm_r2,jepa,var,lr,frames_per_s,elapsed_s\n")
    sup_mu = sup_sd = None
    acc = np.zeros(6)
    n_acc = 0
    t0 = time.time()
    t_wait = 0.0
    model.train()
    for step in range(1, a.steps + 1):
        tw = time.time()
        b = q.get()
        t_wait += time.time() - tw
        x = C.to_x(torch.from_numpy(b["frames"]).to(dev))
        mu, logvar = model.encode(x)
        loss = torch.zeros((), device=dev)
        parts = np.zeros(6)
        if recon:
            car = torch.from_numpy(b["car"]).to(dev).float()
            nose = torch.from_numpy(b["nose"]).to(dev).float()
            w = (1.0 + a.lam * car + a.nose_w * nose)[:, None]
            z = mu + torch.randn(mu.shape, generator=gen, device=dev) * (0.5 * logvar).exp()
            rec = (w * (model.decode(z) - x).abs()).sum() / (w.sum() * 3)
            kl = C.kl_loss(mu, logvar)
            loss = loss + rec + 1e-3 * kl
            parts[0], parts[1] = rec.item(), kl.item()
        n = x.shape[0] // 2
        if idm is not None:
            y = torch.from_numpy(b["y_idm"]).to(dev)
            li = F.mse_loss(idm(mu[:n], mu[n:]), y)
            loss = loss + a.idm * li
            parts[2] = li.item()
        if seg is not None:
            cls = torch.from_numpy(b["cls"]).to(dev)
            ls = F.cross_entropy(seg(mu), cls, weight=torch.tensor(SEG_W, device=dev))
            loss = loss + a.seg * ls
            parts[3] = ls.item()
        if sup is not None:
            y = b["y_sup"]
            if sup_mu is None:  # column standardisation from the first batch (the readout standardises per column too)
                sup_mu, sup_sd = y.mean(0), y.std(0) + 1e-6
            yt = torch.from_numpy((y - sup_mu) / sup_sd).to(dev)
            lsup = ((sup(mu) - yt) ** 2).mean()
            loss = loss + a.sup * lsup
            parts[2] = lsup.item()
        if pred is not None:
            with torch.no_grad():
                tmu = tgt(x[n:]).chunk(2, dim=1)[0] if tgt is not None else mu[n:].detach()
                tz = (tmu - tmu.mean((0, 2, 3), keepdim=True)) / (tmu.std((0, 2, 3), keepdim=True) + 1e-4)
            cond = torch.cat([torch.from_numpy(b["act"]), torch.from_numpy(b["speed"])], 1).to(dev)
            lj = F.mse_loss(pred(mu[:n], cond), tz)
            if tgt is not None:
                sd = mu.std((0, 2, 3))
                if std0 is None:
                    std0 = sd.detach()
                lv = F.relu(0.5 * std0 - sd).mean() / std0.mean()
                loss = loss + a.jepa * lj + a.var_w * lv
            else:
                lv = torch.zeros((), device=dev)
                loss = loss + a.fwd * lj
            parts[3], parts[4] = lj.item(), lv.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if tgt is not None:
            with torch.no_grad():
                for pt, po in zip(tgt.parameters(), model.enc.parameters()):
                    pt.mul_(a.ema).add_(po.detach(), alpha=1 - a.ema)
        parts[5] = loss.item()
        acc += parts
        n_acc += 1
        if step % 100 == 0 or step == a.steps:
            m = acc / n_acc
            el = time.time() - t0
            fps = step * a.batch / el
            eta = el / step * (a.steps - step)
            with open(run / "log.csv", "a") as f:
                f.write(f"{step},{m[5]:.6f},{m[0]:.6f},{m[1]:.4f},{m[2]:.4f},{1 - m[2]:.4f},{m[3]:.4f},{m[4]:.4f},"
                        f"{sched.get_last_lr()[0]:.3e},{fps:.1f},{el:.1f}\n")
            log(f"  {step:5d}/{a.steps}  loss {m[5]:.4f}  rec {m[0]:.4f}  kl {m[1]:.2f}  idm {m[2]:.3f}  "
                f"jepa {m[3]:.3f}  var {m[4]:.3f}  {fps:4.0f} Frames/s  wait {t_wait / el:.0%}  "
                f"elapsed {el / 60:5.1f} min  ETA {eta / 60:5.1f} min")
            acc[:] = 0
            n_acc = 0
    for p in procs:
        p.terminate()
    train_s = time.time() - t0
    model.eval()
    es = open_dataset(data_path(DATA), check=False).split("train")
    log(f"trained in {train_s / 60:.1f} min; latent stats over {a.stats_frames} train Frames …")
    mean, std = C.latent_stats(model, es, a.stats_frames, a.seed, dev)
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "arch": model.arch,
                "latent_mean": mean, "latent_std": std}, run / "checkpoint.pt")
    metrics = {"train_s": round(train_s, 1), "latent_std": [round(float(v), 5) for v in std]}
    if recon:
        comp = C.Compressor(model, mean, std, device=dev)
        res = C.evaluate(comp, data_path(DATA), a.eval_frames, quiet=True)
        metrics["check"] = res["summary"]
        cl = res["summary"]["clean"]["all"]
        log(f"carcheck clean: {json.dumps(cl)}")
        try:
            cc.contact_sheet(run / "contact.png", f"{a.name}: clean {cl['verdict']}", res["clean"], res["probes"])
        except ImportError:
            pass
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    log(str(run))
    return 0


if __name__ == "__main__":
    sys.exit(main())
