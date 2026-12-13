# An Encoder that keeps the nose

Labels: wayfinder:prototype
Status: open
Assignee: mgrue
Blocked by: 03-readout-version-2-in-the-harness.md, 04-readout-threshold-revision.md
Parent: ../MAP.md

## Question

Which Encoder recipe, trained on Dataset v2, keeps the car's nose as well as its position? Its Latents should pass readout version 2 under thresholds version 2 (lateral p95 ≤ 0.4 m / p99 ≤ 0.8 m, relative heading p95 ≤ 13° / p99 ≤ 24°) on val, and it becomes the Encoder that `wam-v2` builds on.

`vae-v2` (the Step 4 recipe unchanged) keeps the car but loses the nose:
- carcheck heading p95 40°;
- readout version 2 (harness, val): nose right on 85.4 % of gate Frames, lateral p95 2.79 m (0.61 m with the true direction), relative heading p95 23°; on the Look Probes the nose drops to 73 % (`cyan_car`, `white_road`) and the axes degrade on textured grass (`checker_grass` car axis p95 56°).

Candidates, cheapest first:
- **The VAE recipe, fixed:** weight the nose / car region more, or train longer (the loss was still falling at 12 k steps);
- **an IDM-anchored Encoder:** inverse dynamics kept the car in Step 10a, and motion needs the nose;
- **an action-conditioned temporal JEPA** with IDM as an anchor (SPEC §17).

Measure each on val with readout version 2 and the carcheck, next to `vae-v2` and the pixel CNN positive control. Promote the chosen one as a new Checkpoint; names are never reused.

## Check

- A table: candidates × carcheck (position / heading p95, PSNR where it decodes) × readout version 2 on val (gate cell, nose accuracy, Look Probes).
- Plus training time per candidate.
- Then a recommendation, with the user:
  - **(a)** one candidate passes thresholds version 2 on val: promote it, take its `test` verdict, and graduate `wam-v2` from the fog;
  - **(b)** none passes: bring the gap to the user before spending more.

## Comments

- Budget: the VAE recipe on Dataset v2 takes ≈ 155 min. Readout version 2 fit + val eval ≈ 12 min per Encoder (measured in [Readout version 2 in the harness](03-readout-version-2-in-the-harness.md): encoding 131 k Frames ≈ 7 min, head 2.5 min).
- The nose is a two-colour pattern that is random per Look (body and nose colours both random), and only a few pixels. A reconstruction loss weights it by its pixel share.
- Thresholds version 2 are set ([Readout threshold revision](04-readout-threshold-revision.md)). Report each candidate's fitted-vs-gate gap: a narrow fail with a small gap may mean the 8,000-step head under-reads it, and goes to the user (the budget is frozen). Nose accuracy is reported, not gated; lateral p99 ≤ 0.8 m needs it at ≈ 98.5 %.
