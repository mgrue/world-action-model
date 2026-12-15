# Recipe Screens on sup16

Labels: wayfinder:prototype
Status: closed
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

## Comments

### Resolution (2026-12-15)

Four Screens at 8k steps on `sup16`, each with a `dev` closed loop (60 episodes, default Scheme), ≈ 4.7 GPU-hours (16:04–20:48). Tables and reading: [prototypes/03-recipe-screens/RESULTS.md](../prototypes/03-recipe-screens/RESULTS.md).

1. **Winner: the bigger network** (`--set d=384 --set depth=12`, 26.1 M params), agreed with the user. Median crash Tick 61 vs the baseline's 27, mean Δ +38.9 Ticks (95 % CI [+24, +56]), steer vs Expert 0.38 vs 0.08.
2. **No video stream is worse** (Δ −10.2, CI [−18, −3]): the video loss helps the Actions, so `action_loss_weight=4` isn't needed. **Horizon 8 helps a little** (Δ +9.9, CI [+0.4, +20]); not combined with the winner.
3. **No Screen has the correction reflex:** steer vs lateral −0.08 to +0.10 (the Expert's −0.51). All crash on 100 % of `dev` episodes, and all drive worse than the full 32k baseline (median crash Tick 92). Whether capacity raises the final level or only the speed of learning is the question for [The Screen winner at full length](05-the-screen-winner-at-full-length.md).
4. **Cost of the winner:** 38 Windows/s, half the baseline's, so 32k steps ≈ 7.5 h and 64k ≈ 15 h on the M1 Pro (plus ≈ 30 min eval).
5. **Process:** `select=coherence` works without the video stream (it compares Action Chunks only). `wam.policy train` exits 1 on a FAIL verdict, so the first `queue.sh` skipped the closed loops; `dev-all.sh` ran them, and `queue.sh` now checks for the checkpoint.
