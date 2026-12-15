"""Per sweep point: gate metrics (metrics.json) and crash modes (ticks.npz), for one or more sweep Run directories.
    uv run python -I points.py runs/drive/<sweep-run> [...]"""
import json, sys
import numpy as np


def corr(a, b):
    return np.corrcoef(a, b)[0, 1] if len(a) > 5 and a.std() > 0 and b.std() > 0 else np.nan


def analyse(run):
    z = np.load(f"{run}/ticks.npz")
    lines = [json.loads(l) for l in open(f"{run}/episodes.jsonl")]
    m = json.load(open(f"{run}/metrics.json"))
    o, os_ = z["offsets"], z["offsets_state"]
    rows = []
    for r in m["rows"]:
        if r["role"] != "driver":
            continue
        pt = r["point"]; t = r["metrics"]["total"]
        ct, sl, se, ag = [], [], [], []
        for i, L in enumerate(lines):
            if L["role"] != "driver" or L["point"] != pt:
                continue
            n = L["steps"]
            a = z["action_driver"][o[i]:o[i] + n, 0]; e = z["expert_steer"][o[i]:o[i] + n]
            lat = z["lateral_m"][os_[i]:os_[i] + n]
            ct.append(L["crash_tick"] if L["crash_tick"] is not None else n)
            sl.append(corr(a, lat)); se.append(corr(a, e))
            k = np.abs(e) > 0.1
            if k.any():
                ag.append(np.mean(np.sign(a[k]) == np.sign(e[k])))
        rows.append((run.rstrip("/").split("/")[-1], pt, len(ct), t["crash_rate"], np.median(ct), t.get("pace_ratio"),
                     t["frac_laps_mean"], np.nanmedian(sl), np.nanmedian(se), np.mean(ag), t.get("ms_per_replan"),
                     t.get("wall_s")))
    return rows


print("| sweep | point | n | crash | median crash Tick | Pace | Frac. laps | steer~lateral | steer~Expert | sign agree | ms/replan | wall s |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for run in sys.argv[1:]:
    for r in analyse(run):
        print("| {} | {} | {} | {:.1%} | {:.0f} | {:.3f} | {:.2f} | {:+.2f} | {:.2f} | {:.2f} | {:.1f} | {:.0f} |".format(*r))
