# Scheme sweep on the sup16 WAM: results

WAM `runs/wam/20261214-2250-diag-sup16`, closed loop on the v2 `dev` set, 60 episodes per point, no training. Queue: [`queue.sh`](queue.sh) (log `runs/sweep-sup16.log`), 2026-12-15 08:30–10:01, **≈ 1.5 GPU-hours**.

Runs: `runs/drive/20261215-0830-sup16-sweep-replan`, `…-0840-sup16-sweep-samples`, `…-0900-sup16-sweep-steps`, `…-0920-sup16-sweep-cfg`.

Default Scheme: execute_k=1, n_samples=4, select coherence ρ=0.9, n_steps=4, cfg 1/1, per_replan seeds.

## Per point ([`points.py`](points.py))

| sweep | point | n | crash | median crash Tick | Pace | Frac. laps | steer~lateral | steer~Expert | sign agree | ms/replan | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| replan | execute_k=1 | 60 | 100.0% | 92 | 0.143 | 0.51 | -0.16 | 0.55 | 0.70 | 36.9 | 333 |
| replan | execute_k=2 | 60 | 100.0% | 104 | 0.135 | 0.48 | -0.21 | 0.56 | 0.73 | 36.4 | 149 |
| replan | execute_k=4 | 60 | 100.0% | 81 | 0.100 | 0.36 | -0.09 | 0.50 | 0.68 | 36.5 | 56 |
| replan | execute_k=8 | 60 | 100.0% | 60 | 0.069 | 0.25 | -0.15 | 0.49 | 0.63 | 36.8 | 21 |
| replan | execute_k=16 | 60 | 100.0% | 38 | 0.048 | 0.17 | -0.14 | 0.40 | 0.65 | 36.7 | 8 |
| samples | n_samples=1 | 60 | 100.0% | 100 | 0.121 | 0.43 | -0.24 | 0.65 | 0.76 | 11.7 | 89 |
| samples | n_samples=4 | 60 | 100.0% | 92 | 0.143 | 0.51 | -0.16 | 0.55 | 0.70 | 36.8 | 332 |
| samples | n_samples=8 | 60 | 100.0% | 94 | 0.156 | 0.56 | -0.07 | 0.49 | 0.68 | 87.1 | 773 |
| steps | n_steps=2 | 60 | 98.3% | 108 | 0.136 | 0.48 | -0.20 | 0.60 | 0.75 | 21.1 | 209 |
| steps | n_steps=4 | 60 | 100.0% | 92 | 0.143 | 0.51 | -0.16 | 0.55 | 0.70 | 39.4 | 351 |
| steps | n_steps=10 | 60 | 100.0% | 76 | 0.117 | 0.42 | -0.17 | 0.55 | 0.68 | 90.4 | 639 |
| cfg | cfg_action=1 | 60 | 100.0% | 92 | 0.143 | 0.51 | -0.16 | 0.55 | 0.70 | 39.0 | 348 |
| cfg | cfg_action=1.5 | 60 | 100.0% | 92 | 0.149 | 0.53 | -0.15 | 0.53 | 0.69 | 78.5 | 698 |
| cfg | cfg_action=2 | 60 | 98.3% | 94 | 0.167 | 0.60 | -0.15 | 0.51 | 0.69 | 77.6 | 782 |
| cfg | cfg_action=3 | 60 | 100.0% | 104 | 0.130 | 0.46 | -0.15 | 0.55 | 0.70 | 78.5 | 658 |

The default point repeats in all four sweeps with identical numbers: per_replan seeds make a run deterministic, so the repeats give no noise estimate. The noise check is a paired bootstrap over the 60 shared episodes instead.

## Against the default, paired bootstrap ([`bootstrap.py`](bootstrap.py), 10 000 resamples)

| sweep | point | Δ mean crash Tick (95 % CI) | P(>0) | Δ Frac. laps (95 % CI) | P(>0) |
|---|---|---|---|---|---|
| replan | execute_k=2 vs execute_k=1 | -12.4 (-54.5, +25.5) | 0.29 | -0.026 (-0.176, +0.115) | 0.37 |
| replan | execute_k=4 vs execute_k=1 | -49.5 (-86.9, -14.4) | 0.00 | -0.152 (-0.300, -0.015) | 0.01 |
| replan | execute_k=8 vs execute_k=1 | -78.0 (-119.6, -41.9) | 0.00 | -0.264 (-0.424, -0.122) | 0.00 |
| replan | execute_k=16 vs execute_k=1 | -98.2 (-137.8, -61.8) | 0.00 | -0.338 (-0.492, -0.200) | 0.00 |
| samples | n_samples=1 vs n_samples=4 | -25.4 (-60.8, +5.3) | 0.06 | -0.079 (-0.202, +0.033) | 0.09 |
| samples | n_samples=8 vs n_samples=4 | +8.1 (-32.4, +48.9) | 0.66 | +0.053 (-0.098, +0.206) | 0.76 |
| steps | n_steps=2 vs n_steps=4 | +12.0 (-29.1, +55.4) | 0.71 | -0.027 (-0.187, +0.139) | 0.37 |
| steps | n_steps=10 vs n_steps=4 | -32.6 (-66.0, -1.5) | 0.02 | -0.093 (-0.218, +0.025) | 0.06 |
| cfg | cfg_action=1.5 vs cfg_action=1 | +3.9 (-29.0, +36.8) | 0.60 | +0.024 (-0.103, +0.152) | 0.65 |
| cfg | cfg_action=2 vs cfg_action=1 | +24.5 (-7.2, +55.3) | 0.94 | +0.085 (-0.026, +0.190) | 0.93 |
| cfg | cfg_action=3 vs cfg_action=1 | -6.0 (-40.9, +27.8) | 0.36 | -0.046 (-0.181, +0.080) | 0.24 |

## Reading

- **No Scheme stops the crashes.** Every point crashes on 98–100 % of episodes; steer vs lateral corr. stays at −0.07 to −0.24 (the Expert's −0.51). The sampling isn't the gap: the trained network is.
- **Replanning every Tick is best and the trend is monotone.** execute_k 4, 8, 16 are clearly worse (crash Tick −50, −78, −98; CIs exclude 0). execute_k=2 is within noise.
- **More samples and more guidance help a little, not clearly.** cfg_action=2 is the best point (+24.5 crash Ticks, +0.085 laps, P ≈ 0.94, CI includes 0), but cfg 3 is worse again and cfg costs 2× the time per replan (≈ 78 ms vs 39 ms). n_samples=8: +8 Ticks, P 0.66, 2.3× the time.
- **More steps hurt:** n_steps=10 −33 crash Ticks (CI excludes 0). n_steps=2 is within noise at half the time.

## Chosen Scheme

**The default** (execute_k=1, n_samples=4, coherence ρ=0.9, n_steps=4, cfg 1/1). No point clearly beats it: the only candidate, cfg_action=2, has a CI that includes 0, isn't monotone in cfg, and doubles the Screen cost. A Screen or full Run that gets close to the `gate` can re-check cfg_action=2 as a cheap extra point.
