import json, sys
from pathlib import Path
import numpy as np
from wam import encoder as E, readout as R
from wam.closedloop import rerender

run = Path(sys.argv[1]); heads = sys.argv[2]
enc = E.load("vae-v2", device="cpu"); ro = R.Readout.load(heads, enc)
z = np.load(run / "ticks.npz"); lines = [json.loads(l) for l in open(run / "episodes.jsonl")]
o, os_ = z["offsets"], z["offsets_state"]
rows, tick_nose, tick_agree = [], [], []
for i, L in enumerate(lines):
    if L["role"] != "driver":
        continue
    n = L["steps"]
    fr = rerender(run, L["k"])[:n]
    p = ro.predict(R._encode(enc, fr))
    th = z["theta"][os_[i]:os_[i] + n]
    nose_ok = np.cos(p["nose_theta"] - th) > 0
    a = z["action_driver"][o[i]:o[i] + n, 0]; e = z["expert_steer"][o[i]:o[i] + n]
    m = np.abs(e) > 0.1
    ag = np.sign(a) == np.sign(e)
    tick_nose.append(nose_ok[m]); tick_agree.append(ag[m])
    rows.append((nose_ok.mean(), ag[m].mean() if m.any() else np.nan, n, nose_ok[: min(n, 8)].mean()))
r = np.array(rows)
print("per-episode nose accuracy p10/50/90", np.nanpercentile(r[:, 0], [10, 50, 90]).round(2), "mean", r[:, 0].mean().round(3))
ok = ~np.isnan(r[:, 1])
print("corr(nose acc, steer agreement) over episodes:", np.corrcoef(r[ok, 0], r[ok, 1])[0, 1].round(3))
for lo, hi in [(0, .5), (.5, .9), (.9, 1.01)]:
    s = (r[:, 0] >= lo) & (r[:, 0] < hi) & ok
    print(f"  nose acc [{lo},{hi}): n {s.sum():3d}, steer agreement {np.nanmean(r[s, 1]):.2f}, crash tick median {np.median(r[s, 2]):.0f}")
tn, ta = np.concatenate(tick_nose), np.concatenate(tick_agree)
print(f"tick level: steer agreement when nose right {ta[tn].mean():.3f} (n {tn.sum()}), when nose wrong {ta[~tn].mean():.3f} (n {(~tn).sum()})")
low = r[:, 1] < 0.2
print(f"episodes with steer agreement < 0.2: n {low.sum()}, their nose acc median {np.median(r[low, 0]):.2f}; others {np.median(r[~low & ok, 0]):.2f}")
