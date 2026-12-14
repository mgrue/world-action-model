import json, sys, numpy as np
run = sys.argv[1]
z = np.load(f"{run}/ticks.npz")
lines = [json.loads(l) for l in open(f"{run}/episodes.jsonl")]
drv = [i for i, l in enumerate(lines) if l["role"] == "driver"]
o, os_ = z["offsets"], z["offsets_state"]
ct, agree, agree_big, corr_e, corr_d, v_end, lat_c, rh_c, curv_c, outward, dist0, exp_v = [], [], [], [], [], [], [], [], [], [], [], []
steer_abs, exp_abs, first_bad = [], [], []
for i in drv:
    L = lines[i]; n = L["steps"]
    a = z["action_driver"][o[i]:o[i] + n]; e = z["expert_steer"][o[i]:o[i] + n]
    s = slice(os_[i], os_[i] + n + 1)
    lat, rh, cu, v = z["lateral_m"][s], z["rel_heading"][s], z["curvature"][s], z["v"][s]
    ct.append(L["crash_tick"] if L["crash_tick"] is not None else n)
    m = np.abs(e) > 0.1
    if m.any():
        agree.append(np.mean(np.sign(a[m, 0]) == np.sign(e[m])))
    big = np.abs(e) > 0.4
    if big.any():
        agree_big.append(np.mean(np.sign(a[big, 0]) == np.sign(e[big])))
    steer_abs.append(np.abs(a[:, 0]).mean()); exp_abs.append(np.abs(e).mean())
    v_end.append(v[-1]); exp_v.append(v[0])
    lat_c.append(lat[-1]); rh_c.append(np.degrees(rh[-1])); curv_c.append(cu[-1])
    # outward: lateral on the outside of the curve (sign convention: curvature>0 turns left; lateral>0 left?)
    if abs(cu[-1]) > 1e-3:
        outward.append(-np.sign(cu[-1]) * np.sign(lat[-1]))
    dist0.append(z["dist0_m"][i])
    # first Tick where |rel heading| > 30 deg
    b = np.where(np.abs(np.degrees(rh)) > 30)[0]
    first_bad.append(b[0] if len(b) else -1)
ct = np.array(ct)
pct = lambda x: np.percentile(x, [10, 50, 90]).round(2)
print("episodes", len(drv), "crash tick p10/50/90", pct(ct), "s:", (pct(ct) / 15).round(2))
print("steer sign agreement with shadow expert (|e|>0.1): mean", np.mean(agree).round(3), "p10/50/90", pct(agree))
print("  where |e|>0.4:", np.mean(agree_big).round(3), "n eps", len(agree_big))
print("mean |steer| driver", np.mean(steer_abs).round(3), "expert", np.mean(exp_abs).round(3))
print("speed at start / at crash p50", np.median(exp_v).round(2), np.median(v_end).round(2))
print("|lateral| at crash p50", np.median(np.abs(lat_c)).round(2), "|rel heading| at crash p50/p90", pct(np.abs(rh_c)))
print("crash on curve:", np.mean(np.abs(curv_c) > 1e-3).round(2), "outward (+1) share among curve crashes:", np.mean(np.array(outward) > 0).round(2) if outward else None)
print("start dist p50", np.median(dist0).round(3))
fb = np.array(first_bad); print("first Tick |rel heading|>30°: p10/50/90", pct(fb[fb >= 0]), "share", np.mean(fb >= 0).round(2))
ag = np.array(agree)
print("agreement histogram (0-.2,.2-.4,.4-.6,.6-.8,.8-1):", np.histogram(ag, bins=[0, .2, .4, .6, .8, 1.0001])[0])
