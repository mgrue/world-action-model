# Scheme sweep on the sup16 WAM

Labels: wayfinder:task
Status: closed
Assignee: mgrue
Blocked by:
Parent: ../MAP.md

## Question

Is part of the gap the drive-time sampling, not the trained network? Sweep the Scheme of the existing WAM on `sup16` (`runs/wam/20261214-2250-diag-sup16`) on the `dev` set, with no training: `wam.closedloop eval <run> --sweep samples`, `--sweep steps`, `--sweep replan` (and `cfg` if cheap). Pick the Scheme the Screens and full Runs on this map use.

AFK, overnight-queueable. Budget ≈ 2 GPU-hours.

## Check

- Per sweep point: median crash Tick, Pace ratio, steer vs lateral corr. (`crash_modes.py`, `steer_bias.py`), next to the default Scheme on the same `dev` episodes.
- A chosen Scheme for the rest of the map: the default unless a point clearly beats it, with the reason.
- GPU time used, added to the map's budget line.

## Comments

### Resolution (2026-12-15)

Four sweeps on the `dev` set, 60 episodes per point, ≈ 1.5 GPU-hours (08:30–10:01). Tables and reading: [prototypes/01-scheme-sweep/RESULTS.md](../prototypes/01-scheme-sweep/RESULTS.md).

1. **The Scheme isn't the gap.** All 15 points crash on 98–100 % of episodes. Steer vs lateral corr. stays between −0.07 and −0.24 (the Expert's is −0.51).
2. **Chosen Scheme: the default** (execute_k=1, n_samples=4, coherence ρ=0.9, n_steps=4, cfg 1/1, per_replan seeds). The Screens and full Runs on this map use it.
3. **Replan every Tick.** execute_k 4/8/16 are clearly worse (mean crash Tick −50/−78/−98, CIs exclude 0), and n_steps=10 is worse too (−33).
4. **The best other point is cfg_action=2:** +24.5 crash Ticks and +0.085 laps, P ≈ 0.94, but its CI includes 0. It isn't monotone (cfg 3 is worse) and it doubles the time per replan. It's not adopted. A Run that gets close to the `gate` can re-check it as one extra point.
5. **Noise:** the default repeats exactly across sweeps because per_replan seeds are deterministic. The noise check is a paired bootstrap over episodes ([`bootstrap.py`](../prototypes/01-scheme-sweep/bootstrap.py)).
