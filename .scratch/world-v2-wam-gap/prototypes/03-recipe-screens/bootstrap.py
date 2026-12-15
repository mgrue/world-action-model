"""Paired bootstrap of each Screen's dev closed loop against the first (the baseline): mean Δ crash Tick over the
same episodes (paired by spec seed), 10,000 resamples.
    uv run python -I bootstrap.py runs/drive/<baseline-dev> runs/drive/<screen-dev> [...]"""
import json, sys
import numpy as np


def crash_ticks(run):
    d = {}
    for line in open(f"{run}/episodes.jsonl"):
        L = json.loads(line)
        if L["role"] == "driver":
            d[L["spec"]["seed"]] = L["crash_tick"] if L["crash_tick"] is not None else L["steps"]
    return d


base, rng = crash_ticks(sys.argv[1]), np.random.default_rng(0)
for run in sys.argv[2:]:
    o = crash_ticks(run); k = sorted(set(base) & set(o))
    dlt = np.array([o[s] - base[s] for s in k], float)
    bs = np.array([dlt[rng.integers(0, len(k), len(k))].mean() for _ in range(10000)])
    print(f"{run.rstrip('/').split('/')[-1]:<40} n={len(k)} mean Δ crash Tick {dlt.mean():+7.2f}  "
          f"95% CI [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]  P(>0) {np.mean(bs > 0):.3f}")
