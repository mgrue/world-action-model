"""Real-scale check of the Latent cache on this machine: the Step 7 recipe on sup16, 300 steps of a 32k Run,
with and without the cache at the same seed: the weights must be bit-identical (MPS), and the speed is
compared. Then the bigger network with the cache, for its speed.
    uv run python .scratch/world-v2-wam-gap/prototypes/10-parallel-rendering/check.py"""
import re, time
from pathlib import Path
import torch
from wam import train as T

OUT = Path("runs/latents-check")
ENC, STOP = "runs/proto-nose/20261214-1213-sup16", 300
base = {"steps": 32000, "seed": 0, "data": "data/step3-v2", "encoder": ENC, "periodic_every": 10**9}


def run(name, cfg):
    t0 = time.time()
    r = T.train({**cfg, "name": name}, OUT, _stop_at=STOP)
    ws = [float(m) for m in re.findall(r"step +\d+/\d+ .* ([\d.]+) W/s", (r / "stdout.txt").read_text())]
    print(f"{name}: {time.time() - t0:.0f} s wall, W/s per 100 steps {ws}", flush=True)
    return r, torch.load(r / "resume.pt", weights_only=True)


ra, a = run("plain", base)
rb, b = run("cached", {**base, "latent_cache": True})
for k in ("model", "ema", "opt"):
    sa, sb = a[k], b[k]
    if k == "opt":
        same = all(torch.equal(x, y) for s1, s2 in zip(sa["state"].values(), sb["state"].values())
                   for x, y in zip(s1.values(), s2.values()) if isinstance(x, torch.Tensor))
    else:
        same = all(torch.equal(sa[n], sb[n]) for n in sa)
    print(f"{k}: bit-identical {same}")
print("log rows identical (losses):", [l.split(",")[:6] for l in (ra / "log.csv").read_text().splitlines()]
      == [l.split(",")[:6] for l in (rb / "log.csv").read_text().splitlines()])
run("big-cached", {**base, "latent_cache": True, "model": {"d": 384, "depth": 12}})
