"""Before the Latent cache is built (ticket 14): is DINOv3 repeatable and fast enough on this GPU?

The cache is built in batches of 1,024 Frames and spot-checked with a batch of 64, so both must agree within
`latents.SPOT_ATOL`. Exit 1 if they don't, or if encoding all 1.47M train Frames would take over 35 min.

    uv run python .scratch/world-v2-wam-gap/prototypes/14-dinov3-wam/preflight.py ENCODER [--device cuda] [--min-fps N]
"""

import argparse
import sys
import time

import numpy as np

from toycar.dataset import open_dataset
from wam import encoder as Enc
from wam.latents import CHUNK, SPOT_ATOL

ap = argparse.ArgumentParser()
ap.add_argument("encoder")
ap.add_argument("--device", default="cuda")
ap.add_argument("--min-fps", type=float, default=700)
a = ap.parse_args()
es = open_dataset("data/step3-v2", check=False).split("val")
f = np.concatenate([es.frames(e, range(0, 300, 10)) for e in range(35)])[:CHUNK]
enc = Enc.load(a.encoder, device=a.device)
big = enc.encode(f).cpu()
diff = max(float((enc.encode(f[i:i + 64]).cpu() - big[i:i + 64]).abs().max()) for i in range(0, CHUNK, 64))
n = 1 if a.device == "mps" else 8
t0 = time.time()
for _ in range(n):
    enc.encode(f).cpu()
fps = n * CHUNK / (time.time() - t0)
ok = diff <= SPOT_ATOL and fps >= a.min_fps
print(f"preflight {'ok' if ok else 'FAILED'}: batch 1,024 vs 64 differ by {diff:.2g} (limit {SPOT_ATOL:g}); "
      f"{fps:.0f} Frames/s (at least {a.min_fps:.0f}), so the cache encodes in {1_473_600 / fps / 60:.0f} min", flush=True)
sys.exit(not ok)
