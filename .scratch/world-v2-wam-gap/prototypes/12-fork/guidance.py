"""PROTOTYPE, throwaway: does action guidance raise offline `follow`? (ticket 12)

Samples the 256 `outer` / `inner` val Fork Windows at several `cfg_action`. ~1 min on the M1 Pro.

    uv run python .scratch/world-v2-wam-gap/prototypes/12-fork/guidance.py [RUN] [--cfg 1 2 4]
"""

import argparse
import time

import numpy as np

from toycar.dataset import open_dataset
from wam import evaluate as E
from wam import policy as P

ap = argparse.ArgumentParser()
ap.add_argument("run", nargs="?", default="runs/wam/20261216-2051-dagger-r3")
ap.add_argument("--cfg", type=float, nargs="+", default=[1.0, 2.0, 4.0])
ap.add_argument("--samples", type=int, default=2)
ap.add_argument("--steps", type=int, default=4, help="Euler steps (the closed loop's default)")
a = ap.parse_args()

ds = open_dataset("data/step3-v2", check=False)
w = E.subsets(ds, 16).fork
w = w.subset(np.nonzero(E.fork_info(w).instr != E.INSTR_IDS["any"])[0])
info, x = E.fork_info(w), E.inputs(w)
ref = E.window_references(w, E.references(ds, 16), info)
pol = P.load(a.run)
for i, c in enumerate(a.cfg, 1):
    t0 = time.time()
    act, _ = E.sample_chunks(pol, x, a.samples, 0, n_steps=a.steps, cfg_action=c)
    m = E.fork_metrics(act[..., 0] * info.sign[:, None, None], info.instr, ref)
    print(f"{i}/{len(a.cfg)}  cfg_action {c:g}  n {len(w)}  follow {m['follow']:.3f}  commit {m['commit']:.3f}  "
          f"{time.time() - t0:.0f} s", flush=True)
