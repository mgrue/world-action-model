"""Readout version 2 in the harness: the v1 regression (throwaway check script).

    uv run python .scratch/world-v2-models/prototypes/03-readout-v2/v1_regression.py

Fits `wam.readout.fit` (version 2, 65,536 Frames as the prototype's v1 run) for `vae-v1` on Dataset v1
(`data/step3-v1`, one fixed Track), then scores the gate head and the version 1 flat MLPs on the cached
displaced v1 val set (`runs/proto-readout/v1/gate_*`, from ticket 02's cache.py). The harness's `evaluate`
refuses Dataset v1, so this scores the cached set directly. Bar: at or below the flat MLP's 0.11 m / 3.9° p95.
"""

import json
import time
from pathlib import Path

import numpy as np

from toycar.dataset import open_dataset
from wam import encoder as E
from wam import readout as R

CACHE = Path("runs/proto-readout/v1")


def q(e):
    return [round(float(np.percentile(e, p)), 4) for p in (50, 95, 99)]


def main():
    t0 = time.time()
    enc = E.load("vae-v1")
    ds = open_dataset("data/step3-v1", check=False)
    ro = R.fit(enc, ds, n_train=65_536)
    fit_s = time.time() - t0
    fr = np.load(CACHE / "gate_frames.npy")
    lab = dict(np.load(CACHE / "gate_labels.npz"))
    z = np.concatenate([enc.encode(fr[i : i + 1024]).cpu().numpy() for i in range(0, len(fr), 1024)])
    p = ro.predict(z)
    out = {"fit": ro.meta, "frames": len(fr)}
    for name, lk, hk in (("v2 gate head", "lateral_m", "rel_heading"), ("v1 flat MLP", "flat_lateral_m", "flat_rel_heading")):
        lat = np.abs(p[lk] - lab["lateral_m"])
        head = np.degrees(np.abs(R._wrap(p[hk] - lab["rel_heading"])))
        out[name] = {"lateral_m": q(lat), "rel_heading_deg": q(head)}
        print(f"{name}: lateral p50/p95/p99 {q(lat)} m, rel. heading {q(head)}°", flush=True)
    out["parts"] = R.parts(p, lab)
    print(f"nose {100 * out['parts']['nose_acc']:.1f} %; fit {fit_s:.0f} s", flush=True)
    (Path(__file__).parent / "v1_regression.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
