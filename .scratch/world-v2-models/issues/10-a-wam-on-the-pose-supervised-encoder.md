# A WAM on the pose-supervised Encoder

Labels: wayfinder:task
Status: open
Assignee: mgrue
Blocked by: 08-wam-v2-on-vae-v2.md
Parent: ../MAP.md

## Question

Is `wam-v2`'s failure the Encoder's or the WAM's? Train the same 194-Token WAM with the same Step 7 recipe on **`sup16`**: the pose-supervised 16 × 8 × 8 ceiling Encoder from [An Encoder that keeps the nose](05-an-encoder-that-keeps-the-nose.md), which passes readout version 2 on val (lateral p95 0.222 m, rel. heading p95 8.3°, nose 99.8 %). Compare its §9 offline gates with `wam-v2` (steer RMSE 0.54, commit 0.51) and run its closed-loop `gate` set.

AFK. **A diagnostic, never the destination's Encoder:** pose labels stay ruled out for the promoted Encoder ([Redraw the destination after the Encoder plateau](06-redraw-the-destination-after-the-encoder-plateau.md)).

- `sup16` lives in `runs/proto-nose/20261214-1213-sup16` (VAE checkpoint format, no trained decoder). The WAM trainer needs it as a Checkpoint with a card. Either freeze it under a clearly diagnostic name (for example `diag-sup16`, `--force`, marked as a diagnostic on the card, `can_decode` effectively meaningless), or train it against a scratch `--root`. Imagined Frames won't decode.
- Budget: ≈ 3 h 50 training + eval, ≈ 55 min for the gate set. On the single M1 Pro, run it after [Closed loop for wam-v2](09-closed-loop-for-wam-v2.md), or in parallel at a slower pace.

## Check

- §9 offline gates and the action loss curve, next to `wam-v2` and `wam-v1`.
- The closed-loop `gate` verdict.
- A reading:
  - **passes / near the gates:** the Encoder is the bottleneck, and the WAM can drive random Tracks from a pose-rich Observation;
  - **fails like `wam-v2`:** the WAM recipe or the Observation (no State, random Tracks) is the bottleneck, whatever the Encoder.

## Comments

- 2026-12-14, from [Closed loop for wam-v2](09-closed-loop-for-wam-v2.md): every Driver crashes on the v2 `gate` set, so compare **survival** as well as the gates. Crash Tick median: `wam-v2` 25, zero-steer 16, `wam-v1` 17. `wam-v1` is no reference here: its absolute State only fits the v1 Track. Re-run `crash_modes.py` and `steer_bias.py` from [the results](../prototypes/09-closed-loop-wam-v2/RESULTS.md) on the `sup16` run. The telling number is the steer's correlation with the lateral offset: `wam-v2` 0.02, the Expert −0.62.
