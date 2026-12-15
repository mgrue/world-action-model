# DAgger on sup16

Labels: wayfinder:prototype
Status: open
Assignee:
Blocked by: 04-a-pose-state-token-run-on-sup16.md
Parent: ../MAP.md

## Question

Does training on the states the WAM itself reaches, labelled by the Expert, fix the weak correction reflex? Start from the full WAM on `sup16` (`runs/wam/20261214-2250-diag-sup16`; `gate` crashes 98.3 %, steer vs lateral −0.15 against the Expert's −0.51). Run a few DAgger rounds (Ross, Gordon & Bagnell 2011):
1. let the current WAM drive;
2. label each visited state with the Expert's clean Action Chunk;
3. add those Windows to the training data;
4. fine-tune or retrain, then repeat.

The Expert is a privileged controller, so labels are free; the closed loop already runs it as a shadow Expert.

Blocked by the Pose State Token Run only for sequencing (one job at a time, and its reading sets the expectations). DAgger on `sup16` is informative whatever that Run shows, because `sup16` already reads the pose well (nose 99.8 %, 0.22 m / 8.3°).

HITL: the design choices below are agreed with the user before any GPU time; the reading too. New code goes in `src/` with tests. Budget: set in the ticket (a rough first guess is ≈ 8 GPU-hours for 3 rounds).

To decide in the ticket:
- **Where the rollouts drive:** fresh training-distribution episodes (new seeds, the `train` Look), never the `dev`, `gate` or robustness sets.
- **Rounds:** how many, and how many episodes per round.
- **Which states count:** every Tick up to the crash, or only states the Expert can still recover from (`toycar.expert.recoverable`).
- **The video target:** the future Frames after the Expert's Chunk from each visited state, simulated forward and rendered, or `video_loss_weight` only on the original data.
- **Training:** aggregate with Dataset v2 and the mixing ratio, fine-tune from the current weights or retrain, and the step count. Ranked by the closed loop on `dev` like the Screens.
- **Storage:** DAgger Windows as an extra store next to Dataset v2, leaving the recorded splits and their hashes untouched.

Not in this ticket: **distillation**, the same loop with the Pose State Token WAM as the labeller in place of the Expert (see "Not yet specified").

## Check

- Per round: `dev` closed loop (crash rate, median crash Tick, Pace, steer vs lateral corr.) next to round 0, the `sup16` WAM as it is.
- The final WAM's `gate` verdict next to the `sup16` baseline.
- A reading:
  - **the correction reflex rises and crashes fall:** missing recovery data was a main cause. DAgger on `vae-v2` and RL fine-tuning come next.
  - **little change:** the recipe can't use the recovery labels. Compare with the Pose State Token Run's reading.
- GPU time used.
