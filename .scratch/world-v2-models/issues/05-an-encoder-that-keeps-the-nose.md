# An Encoder that keeps the nose

Labels: wayfinder:prototype
Status: open
Assignee:
Blocked by: 03-readout-version-2-in-the-harness.md, 04-readout-threshold-revision.md
Parent: ../MAP.md

## Question

Which Encoder recipe, trained on Dataset v2, keeps the car's nose as well as its position? Its Latents should pass readout version 2 under thresholds version 2 on val, and it becomes the Encoder that `wam-v2` builds on.

`vae-v2` (the Step 4 recipe unchanged) keeps the car but loses the nose:
- carcheck heading p95 40°;
- readout version 2 (prototype): nose right on 84.7 % of gate Frames, lateral p95 2.67 m (0.62 m with the true direction), relative heading p95 23°.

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

- Budget: the VAE recipe on Dataset v2 takes ≈ 155 min. Readout version 2 fit + val eval ≈ 10 min (estimate; [Readout version 2 in the harness](03-readout-version-2-in-the-harness.md) records the real figure).
- The nose is a two-colour pattern that is random per Look (body and nose colours both random), and only a few pixels. A reconstruction loss weights it by its pixel share.
