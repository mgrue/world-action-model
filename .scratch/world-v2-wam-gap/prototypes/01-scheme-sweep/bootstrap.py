"""Paired bootstrap of each sweep point against the default point of the same sweep, over the shared dev episodes.
Per episode: crash Tick (steps if no crash) and fractional laps. Prints mean diff, 95 % CI and P(diff > 0).
    uv run python -I bootstrap.py runs/drive/<sweep-run> [...]"""
import json, sys
import numpy as np

DEFAULT = {"execute_k=1", "n_samples=4", "n_steps=4", "cfg_action=1"}
rng = np.random.default_rng(0)
print("| sweep | point | Δ mean crash Tick (95 % CI) | P(>0) | Δ Frac. laps (95 % CI) | P(>0) |")
print("|---|---|---|---|---|---|")
for run in sys.argv[1:]:
    eps = {}
    for L in map(json.loads, open(f"{run}/episodes.jsonl")):
        if L["role"] != "driver":
            continue
        ct = L["crash_tick"] if L["crash_tick"] is not None else L["steps"]
        eps.setdefault(L["point"], {})[L["spec"]["seed"]] = (ct, L["fractional_laps"])
    base = next(p for p in eps if p in DEFAULT)
    for p, d in eps.items():
        if p == base:
            continue
        seeds = sorted(set(d) & set(eps[base]))
        x = np.array([d[s] for s in seeds], float) - np.array([eps[base][s] for s in seeds], float)
        bs = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        m = x.mean(0); pp = (bs > 0).mean(0)
        print(f"| {run.split('-sweep-')[-1]} | {p} vs {base} | {m[0]:+.1f} ({lo[0]:+.1f}, {hi[0]:+.1f}) | {pp[0]:.2f} "
              f"| {m[1]:+.3f} ({lo[1]:+.3f}, {hi[1]:+.3f}) | {pp[1]:.2f} |")
