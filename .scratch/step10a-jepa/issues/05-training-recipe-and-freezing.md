# Training recipe and freezing

Labels: wayfinder:grilling
Status: open
Assignee:
Blocked by: 03-architecture-and-objective.md, 09-jepa-objective-that-keeps-the-car.md
Parent: ../MAP.md

## Question

How is `jepa-v1` trained to completion and frozen?

- Data: `FrameSampler` / `frame_dataset` on the train Split as for `vae-v1`; batch, steps, wall-clock budget on MPS.
- Optimiser, learning-rate and weight-decay schedules; EMA momentum schedule; seeds; resumability.
- Monitoring during training: loss, collapse diagnostics, a cheap probe every N steps.
- Freezing: per-channel feature stats on how many train Frames, then the ticket-04 check, then promote. What happens on a failed check (Step 4 rule: reopen architecture, no seed rerolls?).

Check: a complete recipe with an expected training time, and the freeze-and-promote sequence.

## Comments
- From 09: the recipe is **IDM only**: `PairSampler` (Frames t, t + 6 of one train episode, uniform over valid starts), `IDMHead` (2 convs + avg/max pool, 74 k params, discarded), target = normalised mean `executed` steer over the gap, loss weight 10 (only a scale with no other term), the AdamW / LR / weight-decay schedules of the prototype. No EMA, predictor or masking needed (the prototype still builds them; drop them). ≈ 335 Frames/s on MPS (an extra full-Frame pass); 30k steps ≈ 3 h 15 min. The 30k confirmation `c30k_idmonly` decides the step count.
