import json, sys, numpy as np
run = sys.argv[1]
z = np.load(f"{run}/ticks.npz"); lines = [json.loads(l) for l in open(f"{run}/episodes.jsonl")]
o, os_ = z["offsets"], z["offsets_state"]
idx = {(L["role"], L["k"]): i for i, L in enumerate(lines)}
res = {"cw": [], "ccw": []}; vv = []; lat_corr = []; first = []
for k in range(120):
    i = idx[("driver", k)]; j = idx[("reference", k)]; L = lines[i]; n = L["steps"]
    a = z["action_driver"][o[i]:o[i] + n]; e = z["expert_steer"][o[i]:o[i] + n]
    lat = z["lateral_m"][os_[i]:os_[i] + n]; rh = z["rel_heading"][os_[i]:os_[i] + n]
    res[L["spec"]["direction"]].append((a[:, 0].mean(), e.mean(), np.mean(np.abs(a[:, 0]) > 0.9)))
    ve = z["v"][os_[j]:os_[j] + n + 1]; vd = z["v"][os_[i]:os_[i] + n + 1]
    vv.append((vd[-1], ve[min(n, len(ve) - 1)], a[:, 1].mean(), z["action_exec"][o[j]:o[j] + n, 1].mean()))
    if n > 5:
        lat_corr.append((np.corrcoef(a[:, 0], e)[0, 1], np.corrcoef(a[:, 0], lat)[0, 1], np.corrcoef(e, lat)[0, 1]))
    first.append((a[0, 0], e[0]))
for d, r in res.items():
    r = np.array(r); print(d, "mean steer driver %.2f expert %.2f, share |steer|>0.9: %.2f" % (*r.mean(0),))
v = np.array(vv); print("speed at crash tick: driver %.2f, expert at same tick %.2f; mean throttle driver %.2f expert %.2f" % tuple(np.median(v, 0)))
c = np.array(lat_corr); print("per-episode corr median: steer~expert %.2f, steer~lateral %.2f, expert~lateral %.2f" % tuple(np.nanmedian(c, 0)))
f = np.array(first); print("first-Tick sign agreement %.2f" % np.mean(np.sign(f[:, 0]) == np.sign(f[:, 1])))
