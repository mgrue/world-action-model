# Readout recipe on random Tracks

Labels: wayfinder:prototype
Status: open
Assignee: mgrue
Blocked by:
Parent: ../MAP.md

## Question

Which readout recipe reads the car's Track-relative pose (lateral, relative heading) from a frozen Encoder's Latent grid on held-out random Tracks? And how does it enter world v2's certified readout harness?

The flat MLP recipe (world v2 SPEC §11.2) sits at or below predict-0 on three very different inputs: `vae-v1` (16 dB), `vae-v2` (38 dB, car placed at 0.52 m by the decoder) and lossless pixels. So the Encoder isn't the bottleneck yet ([vae-v2 results](../prototypes/01-vae-v2/RESULTS.md)).

- **Prototype** candidate recipes in `prototypes/02-readout-recipe/`, on the existing Latents (`runs/vae/20261210-1018-vae-v2`, `vae-v1`) and the lossless space-to-depth pixel control as a **positive control**: a recipe that can't read lossless pixels is ruled out. Candidates to try, cheapest first:
  - more training Frames (`--n-train`; 65,536 is ≈ 14 per train Track);
  - a convolutional or attention head over the (C, 8, 8) grid instead of the flattened grid. Lateral is a *local relation* between car and road, so it should be roughly translation-equivariant, and a flat MLP has to learn it separately at every grid position;
  - other heads that turn up while measuring.
- **Measure** on val only (`test` stays untouched until the threshold revision). Report the gate cell, fresh Frames of train Tracks, **and the fitted Frames themselves**, so fitting and generalising can be told apart. Rows: `vae-v1`, `vae-v2` run, pixel control, predict-0. Also check that the chosen recipe still reads `vae-v1` on v1 data at its Step 10a level (lateral 0.11 m / heading 3.9° p95 on displaced v1 Frames): it must not lose the v1 result.
- **Decide with the user** how the recipe enters the harness. SPEC §16 freezes the readout harness, and only the threshold revision is allowed. Options include a recipe version alongside the thresholds version, a second gated row, or redrawing the boundary in SPEC §16. This is a scope call on a certified interface, so it needs the user.

## Check

A table of candidate recipes × inputs (gate cell, fresh train-Track Frames, fitted Frames), with the pixel control and predict-0. Then one of:

- **(a)** A recipe reads the pose well from the pixel control and from the `vae-v2` run. Specify it precisely enough to implement as a readout change in `src/` with tests, record how it enters the harness, and graduate the threshold revision and the next Encoder decision from the fog.
- **(b)** No readout recipe in budget reads lossless pixels. Then the Track-relative readout as a gate is in question: bring that to the user before anything else.

## Comments

- From [vae-v2](01-vae-v2.md): the readout reads the Branch on held-out Tracks (92 % vs 72.5 % majority) but not the car. On v1 (one fixed Track) the same flat recipe read `vae-v1` at 0.11 m, maybe because, with the road fixed, lateral is a fixed function of where the car sits in the grid.
- `vae-v2` also loses the nose (carcheck heading p95 40°). Relative heading may stay capped by that Encoder even with a working readout, so judge recipes on lateral first and on the pixel control for heading.
- Budget: one readout fit + val eval ≈ 8 min on MPS (≈ 3.5 min of it ridge + MLP). Encoding 65 k training Frames ≈ 4 min per Encoder; cache the Latents and labels once in the prototype.
