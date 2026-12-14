# Redraw the destination after the Encoder plateau

Labels: wayfinder:grilling
Status: closed
Assignee: mgrue
Blocked by: 05-an-encoder-that-keeps-the-nose.md
Parent: ../MAP.md

## Question

[An Encoder that keeps the nose](05-an-encoder-that-keeps-the-nose.md) closed without an Encoder. No label-free recipe passes thresholds version 2, and the user ruled out pose-label heads. A pose-supervised 16 × 8 × 8 grid passes, which shows the format can hold the pose. **What does this map find its way to now?**

Branches to grill, one at a time:

- **A revised destination within world v2.** For example: answer "can a WAM drive held-out Tracks?" on a label-free Encoder that fails the readout (the closed loop judges, not the screen), or end the map on the negative Encoder result plus a write-up.
- **A fresh effort with world changes.** Zoom, an ego-centric crop or a bigger car would make the car and its nose more than a few pixels. These are out of scope here (world v2 is certified and fixed), so they'd mean a new map and a new world version, not a resumption.
- What happens to the open fog: `wam-v2`, closed loop on world v2, the comparison with the fixed-Track results, and the optional items.

## Check

The map's Destination, Not yet specified and Out of scope sections are rewritten with the user (or the map is closed and a successor named). Each fog patch is either kept, graduated, or ruled out of scope with a reason.

### Resolution (2026-12-14)

Decided with the user (grilling). **This map stays in world v2. The destination keeps its question, but the Encoder becomes the best label-free one, with its failed screen on record. The closed loop is the judge.**

1. **Revise within world v2.** No world v3 effort is charted now. The readout reads one Frame, but the WAM sees three (t − 6, t − 3, t), and motion can settle the nose flip that dominates the readout's failure: with the true direction, `vae-v2` reads lateral at 0.61 m p95, inside the 1.55 m Crash margin. So the closed loop may pass where the single-Frame screen fails, and that's worth measuring before changing the world.
2. **The Encoder is `vae-v2`.** It's the Step 4 recipe unchanged on Dataset v2, so the comparison with `vae-v1` / `wam-v1` changes one thing, the world. It also decodes, so the closed loop's imagined Frames work. The ticket 05 fine-tunes' gains sit inside the plateau's spread.
3. **Promote `vae-v2` and take its `test` verdict.** It goes to `checkpoints/vae-v2` (a new name), with one readout version 2 run on `test`. The verdict is expected to be FAIL and gets recorded as a finding, not a blocker.
4. **Attribution only on a FAIL.** If `wam-v2` fails the closed-loop gate, a second WAM on `sup16` (the pose-supervised ceiling from ticket 05, diagnostic only, never promoted as the answer) separates "the Encoder's blurry pose" from "the WAM on random Tracks". It's kept as fog and graduates only after the gate verdict.
5. **The SPEC §17 optionals are out of scope**: the Track-count knee, the split `future_target` Encoder and the last-Action ablation. Each is a multi-hour training job, and the knee and the ablation are better asked in a follow-up effort once `wam-v2`'s verdict is known.

**Changed on the map:** the Destination (first item), Not yet specified, Out of scope. New tickets: [Promote vae-v2 with its test verdict](07-promote-vae-v2-with-its-test-verdict.md) → [wam-v2 on vae-v2](08-wam-v2-on-vae-v2.md) → [Closed loop for wam-v2](09-closed-loop-for-wam-v2.md).
