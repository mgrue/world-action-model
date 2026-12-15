# Scheme sweep on the sup16 WAM

Labels: wayfinder:task
Status: open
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
