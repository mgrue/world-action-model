# Recipe Screens on sup16

Labels: wayfinder:prototype
Status: open
Assignee: mgrue
Blocked by: 01-scheme-sweep-on-the-sup16-wam.md
Parent: ../MAP.md

## Question

Which recipe change helps most with pose-readable Latents? Four Screens on `sup16` (8k steps each, `--steps 8000`), then each on the `dev` set with the Scheme from [Scheme sweep on the sup16 WAM](01-scheme-sweep-on-the-sup16-wam.md):

1. **baseline**: the unchanged Step 7 recipe;
2. **no video stream**: `--set video_stream=false` (does the video loss take capacity from the Actions?);
3. **horizon 8**: `--set horizon=8` (is the correction diluted by the far future?);
4. **bigger network**: `--set d=384 --set depth=12` (is capacity the limit?).

HITL: the winner is confirmed with the user. `action_loss_weight=4` is in reserve if no video stream wins narrowly.

- Before queueing: check that `select=coherence` works without the video stream (coherence may score imagined Frames). If not, use the Scheme sweep's best non-coherence selection for all four, so they stay comparable.
- Budget ≈ 5–6 GPU-hours (≈ 1 h per Screen, ≈ 2 h for the bigger network, ≈ 15 min of `dev` closed loop each). A `queue.sh` for an overnight run.

## Check

- A table: per Screen, `dev` median crash Tick, steer vs lateral corr., Pace ratio, then EMA val action loss and k ≤ 4 steer RMSE as the sanity check; Windows/s.
- The ranking by the map's rule, and the winner (or "none beats the baseline") agreed with the user.
- GPU time used.
