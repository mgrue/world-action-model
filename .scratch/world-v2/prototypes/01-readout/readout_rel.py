"""World v2 ticket 01: Track-relative readout on the v1 encoders (throwaway prototype).

    uv run python .scratch/world-v2/prototypes/01-readout/readout_rel.py ENCODER [--train 65536]

ENCODER: vae-v1 | a Step 10a prototype name (c30k_idmonly, s8k_idmonly, s8k_frozen).

Same Frames and readouts as Step 10a ticket 01 (`probe_vae.py`): 65,536 train Frames (stream 7),
the Step 4 check's 4,096 val Frames (stream 5), clean + the 4 colour Probes; ridge (λ picked on a
20 % episode hold-out) and MLP 1024→512→512→K. Targets, all from the stored State + `track.project`:

  abs   x, y, cos θ, sin θ                              (the Step 10a Pose readout, recomputed)
  rel   lateral offset from the nearest Route (m), cos/sin of heading − Route tangent,
        cos/sin of 2π·Station/L, one-hot branch (outer / inner / shared)

Lateral and relative heading are also *derived* from the abs prediction (project the predicted
x, y onto the Track) to see whether a direct readout adds anything over "find the car, look it up".
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
P10 = HERE.parents[2] / "step10a-jepa" / "prototypes"
sys.path.insert(0, str(P10))
import probe_vae as PV  # noqa: E402
import jepa_proto as J  # noqa: E402

from toycar.dataset import open_dataset  # noqa: E402
from toycar.dataset import _BRANCH_ID  # noqa: E402
from toycar.physics import wrap  # noqa: E402
from toycar.render import render as render_state  # noqa: E402
from toycar.state import State  # noqa: E402
from wam import carcheck as cc  # noqa: E402
from wam import compressor as C  # noqa: E402

OUT = HERE / "out"
BR = {-1: 2, 0: 0, 1: 1}  # dataset branch id → class (outer, inner, shared); checked below


def rel_labels(track, st: np.ndarray, branch: list[int], d: np.ndarray | None) -> dict:
    """Per Frame, relative to the direction of travel (as the Expert's errors): lateral (m, + = right of
    travel), heading − travel tangent (rad), Station (m, cw), branch class. d = ±1 per Frame (cw / ccw);
    None = infer it from the heading (what a single Frame shows: the nose points one way)."""
    lat, rel, sta = [], [], []
    for i, (x, y, th, _) in enumerate(st):
        po, pi = track.outer.project(x, y), track.inner.project(x, y)
        route, p = (track.outer, po) if po.distance_m <= pi.distance_m else (track.inner, pi)
        tan = route.pose_at(p.station_m)[2]
        di = (1 if math.cos(th - tan) >= 0 else -1) if d is None else int(d[i])
        lat.append(di * p.lateral_m)
        rel.append(wrap(th - tan - (math.pi if di < 0 else 0.0)))
        sta.append(p.station_m)
    return {"lat": np.array(lat), "rel": np.array(rel), "sta": np.array(sta),
            "br": np.array([BR[b] for b in branch])}


def targets(st, rl, L) -> np.ndarray:
    a = 2 * np.pi * rl["sta"] / L
    return np.c_[st[:, 0], st[:, 1], np.cos(st[:, 2]), np.sin(st[:, 2]),
                 rl["lat"], np.cos(rl["rel"]), np.sin(rl["rel"]), np.cos(a), np.sin(a),
                 np.eye(3)[rl["br"]]]


def score(P, st, rl, track) -> dict:
    """Errors for every label from one prediction matrix (columns as in `targets`)."""
    L = track.length_m
    pos, head = PV.errors(P[:, :4], st)
    lat = np.abs(P[:, 4] - rl["lat"])
    rel = np.abs(np.degrees([wrap(v) for v in np.arctan2(P[:, 6], P[:, 5]) - rl["rel"]]))
    sp = (np.arctan2(P[:, 8], P[:, 7]) % (2 * np.pi)) / (2 * np.pi) * L
    sta = np.abs((sp - rl["sta"] + L / 2) % L - L / 2)
    br_acc = float((P[:, 9:12].argmax(1) == rl["br"]).mean())
    # derived: project the abs-predicted pose onto the Track
    d = rel_labels(track, np.c_[P[:, 0], P[:, 1], np.arctan2(P[:, 3], P[:, 2]), np.zeros(len(P))],
                   [-1] * len(P), None)
    dlat = np.abs(d["lat"] - rl["lat"])
    drel = np.abs(np.degrees([wrap(v) for v in d["rel"] - rl["rel"]]))
    zl, zr = np.abs(rl["lat"]), np.abs(np.degrees(rl["rel"]))  # "predict 0" baseline
    q = lambda a: {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "max": float(a.max())}
    return {"pos": q(pos), "head": q(head), "lat": q(lat), "rel": q(rel), "sta": q(sta),
            "lat_derived": q(dlat), "rel_derived": q(drel), "branch_acc": br_acc,
            "lat_zero": q(zl), "rel_zero": q(zr)}


def displace(es, frames, st: np.ndarray, stream: int) -> tuple[np.ndarray, list[int]]:
    """Move each car off its recorded pose: U(−2, 2) m along the nearest Route's normal, U(−30°, 30°)
    of heading; seeded per (episode seed, tick, stream). Returns new States and recomputed branch ids."""
    track = es.track
    out, br = st.copy(), []
    for j, ((e, t), (x, y, th, v)) in enumerate(zip(frames, st)):
        rng = np.random.default_rng([int(es.arrays["seed"][e]), t, stream])
        dl, dth = rng.uniform(-2.0, 2.0), np.radians(rng.uniform(-30.0, 30.0))
        po, pi = track.outer.project(x, y), track.inner.project(x, y)
        route, p = (track.outer, po) if po.distance_m <= pi.distance_m else (track.inner, pi)
        px, py, tan = route.pose_at(p.station_m)
        lat = p.lateral_m + dl  # along the cw right-hand normal (−sin, cos)
        out[j] = (px - lat * math.sin(tan), py + lat * math.cos(tan), wrap(th + dth), v)
        br.append(_BRANCH_ID[track.locate(out[j, 0], out[j, 1])[1]])
    return out, br


def render_states(es, frames, st, probe=None) -> np.ndarray:
    return np.stack([render_state(State(*map(float, s)), es.track, es.render_params(e, probe))
                     for (e, _), s in zip(frames, st)])


def dirs(es, frames) -> np.ndarray:
    """+1 cw / −1 ccw per Frame from the episode's Direction (DIRECTIONS = ("cw", "ccw"))."""
    return np.array([1 if es.arrays["direction"][e] == 0 else -1 for e, _ in frames])


def featurize(name: str):
    if name == "vae-v1":
        comp = C.load("vae-v1")
        return lambda u8: PV.encode(comp, u8)
    ck = torch.load(J.OUT / f"jepa_{name}" / "target.pt", map_location="cpu")
    a = ck["args"]
    dev = C.pick_device(None)
    enc = J.Encoder(a["width"], a["depth"], a["heads"], a["out_dim"]).to(dev)
    enc.load_state_dict(ck["target"])
    enc.eval()
    return lambda u8: J.encode_all(enc, u8, dev).reshape(len(u8), -1)


def mlp(Xtr, Ytr, Xev, seed=0, steps=4000):
    """PV.mlp_probe with K outputs (one net for every label)."""
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    ymu, ysd = Ytr.mean(0), Ytr.std(0) + 1e-6
    xt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    yt = torch.tensor((Ytr - ymu) / ysd, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(xt.shape[1], 512), torch.nn.GELU(), torch.nn.Linear(512, 512),
                              torch.nn.GELU(), torch.nn.Linear(512, Ytr.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(len(xt), (256,), generator=g)
        loss = ((net(xt[idx]) - yt[idx]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        return [net(torch.tensor((X - mu) / sd, dtype=torch.float32)).numpy() * ysd + ymu for X in Xev]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("encoder")
    ap.add_argument("--train", type=int, default=65536)
    ap.add_argument("--displace", action="store_true", help="car moved off its recorded pose (train + eval)")
    a = ap.parse_args()
    tag = a.encoder + ("-displaced" if a.displace else "")
    t0 = time.time()
    ds = open_dataset("data/step3-v1", check=False)
    tr_es, va_es = ds.split("train"), ds.split("val")
    track = tr_es.track
    L = track.length_m
    f = featurize(a.encoder)

    tr = PV.sample_frames(tr_es, a.train, 7)
    _, sttr, brtr = PV.labels(tr_es, tr)
    if a.displace:
        sttr, brtr = displace(tr_es, tr, sttr, 70)
    assert set(brtr) <= set(BR), set(brtr)
    rltr = rel_labels(track, sttr, brtr, dirs(tr_es, tr))
    Ytr = targets(sttr, rltr, L)
    Xtr = f(render_states(tr_es, tr, sttr))
    print(f"[{tag}] train {Xtr.shape} ({time.time() - t0:.0f} s)", flush=True)

    ev = cc.eval_frames(va_es, cc.N_FRAMES)
    _, stev, brev = PV.labels(va_es, ev)
    if a.displace:
        stev, brev = displace(va_es, ev, stev, 50)
    rlev = rel_labels(track, stev, brev, dirs(va_es, ev))
    Xev = {"clean": f(render_states(va_es, ev, stev))}
    for p in C.COLOUR_PROBES:
        Xev[p] = f(render_states(va_es, ev, stev, p))
    print(f"eval {len(ev)} × {len(Xev)} ({time.time() - t0:.0f} s)", flush=True)

    # ridge λ: same rule as Step 10a (pos p95 / 0.3 + head p95 / 10) on an episode hold-out
    eps = np.array([e for e, _ in tr])
    hold = np.isin(eps, np.random.default_rng(0).choice(len(tr_es), len(tr_es) // 5, replace=False))
    sel = {}
    for lam in PV.LAMBDAS:
        r = PV.Ridge().fit(Xtr[~hold], Ytr[~hold], lam)
        pos, head = PV.errors(r.predict(Xtr[hold])[:, :4], sttr[hold])
        sel[lam] = float(np.percentile(pos, 95)) / 0.3 + float(np.percentile(head, 95)) / 10
    lam = min(sel, key=sel.get)
    ridge = PV.Ridge().fit(Xtr, Ytr, lam)

    sections = {"all": np.ones(len(ev), bool), "fork": np.array(brev) != -1, "shared": np.array(brev) == -1,
                "kerb": np.abs(rlev["lat"]) >= cc.KERB_M}
    res = {"encoder": a.encoder, "displaced": a.displace, "lambda": lam, "n_train": len(tr), "n_eval": len(ev), "ridge": {}, "mlp": {}}
    conds = list(Xev)
    # one MLP per label group (a joint 12-output net reads abs pose ~3× worse than Step 10a's 4-output one)
    groups = [slice(0, 4), slice(4, 5), slice(5, 7), slice(7, 9), slice(9, 12)]  # abs, lat, rel, sta, branch
    per = [mlp(Xtr, Ytr[:, g], [Xev[c] for c in conds]) for g in groups]
    preds = {"ridge": [ridge.predict(Xev[c]) for c in conds],
             "mlp": [np.concatenate([p[i] for p in per], 1) for i in range(len(conds))]}
    for tier, Ps in preds.items():
        for c, P in zip(conds, Ps):
            res[tier][c] = score(P, stev, rlev, track)
            if c == "clean":
                for k, m in sections.items():
                    if k != "all":
                        res[tier][f"clean/{k}"] = score(P[m], stev[m], {kk: v[m] for kk, v in rlev.items()}, track)
    # spread of the labels themselves (what "predict the mean" would score)
    res["shared_frac"] = float(sections["shared"].mean())
    res["kerb_frac"] = float(sections["kerb"].mean())
    res["seconds"] = time.time() - t0
    OUT.mkdir(exist_ok=True)
    (OUT / f"{tag}.json").write_text(json.dumps(res, indent=1))
    for tier in ("mlp", "ridge"):
        s = res[tier]["clean"]
        print(f"{tier:5s} pos {s['pos']['p95']:.2f} m head {s['head']['p95']:.1f}° | lat {s['lat']['p50']:.3f}/"
              f"{s['lat']['p95']:.3f}/{s['lat']['max']:.2f} m (derived p95 {s['lat_derived']['p95']:.3f}, zero {s['lat_zero']['p95']:.3f}) "
              f"rel {s['rel']['p50']:.1f}/{s['rel']['p95']:.1f}/{s['rel']['max']:.0f}° "
              f"(derived p95 {s['rel_derived']['p95']:.1f}, zero {s['rel_zero']['p95']:.1f}) sta p95 {s['sta']['p95']:.2f} m br {s['branch_acc']:.4f}")
    print(f"done in {res['seconds']:.0f} s")


if __name__ == "__main__":
    main()
