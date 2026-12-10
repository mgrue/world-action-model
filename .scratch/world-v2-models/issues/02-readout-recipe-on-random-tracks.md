# Readout recipe on random Tracks

Labels: wayfinder:prototype
Status: closed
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

### Resolution (2026-12-10)

Prototype in [prototypes/02-readout-recipe](../prototypes/02-readout-recipe/RESULTS.md): candidate heads on cached val Frames and Latents (`vae-v1`, the `vae-v2` run, lossless pixels), scored on the gate cell, fresh train-Track Frames and the fitted Frames.

**Found:**
1. **The targets were the bottleneck, not the input or the head.** Lateral and relative heading are *relations* between car and road. Supervised directly, every head memorises instead of generalising: flat MLP, conv / attention over the grid, a full-resolution pixel CNN, 65 k or 131 k Frames, 16 k steps. Relative heading, for example, reaches 0.6° p95 on fitted Frames and 43° on the gate cell. A conv head *does* find the car's absolute position from `vae-v2` (p95 1.09 m vs the flat MLP's 3.66 m).
2. **Decomposed targets read.** Predict four local, frame-coordinate parts with one joint head: car axis (mod 180°), road axis at the car (mod 180°), centreline→car offset vector, and nose (θ). Derive relative heading = car axis − road axis, and lateral = offset · the right-hand normal of the road axis pointed by the nose.

| val, gate cell (p50 / p95 / p99) | lateral (m) | rel. heading (°) | nose |
|---|---|---|---|
| predict-0 | 0.98 / 1.91 / 2.04 | 15.2 / 29.6 / 58.2 | — |
| flat MLP (harness), `vae-v2` | 1.03 / 2.54 / 3.20 | 15.2 / 37.4 / 56.6 | — |
| decomposed joint conv, `vae-v2` | 0.23 / 2.67 / 3.63 (true direction: p95 0.62) | 6.6 / 23.0 / 43.2 | 84.7 % |
| decomposed joint conv, `vae-v1` | 0.70 / 3.15 / 3.64 | 15.0 / 30.6 / 61.0 | 55.2 % |
| decomposed joint, pixel CNN (positive control) | 0.093 / 0.335 / 0.788 | 3.5 / 12.0 / 21.3 | 99.3 % |

3. **Positive control: passes, but only with a pixel trunk.** The same targets on raw 64 × 64 pixels with a small CNN read well on held-out Tracks. The grid head can't read space-to-depth pixels (lateral p95 2.58 m): turning raw 8 × 8-pixel patches into "car here, pointing this way" is an Encoder's job. So space-to-depth controls the targets, not the grid head.
4. **`vae-v2`'s lateral tail is its nose.** The sign flips with the nose, which reads right on 84.7 % of gate Frames. That's the carcheck finding (heading p95 40°). `vae-v1` on v2 fails, as it should (negative control).
5. **v1 kept and improved:** `vae-v1` on displaced v1 Frames reads 0.068 m / 2.5° p95 (flat MLP on the same set: 0.114 m / 4.0°, the Step 10a level).
6. **Nothing passes thresholds version 1 yet,** not even pixels at 8 k steps (0.335 m / 12.0°).

**Decided (with the user):** outcome **(a)**.
- **Readout version 2.** The decomposed joint conv head becomes the gate. It is frozen *together with* thresholds version 2, once. SPEC §16's one allowed readout change widens from "thresholds" to "recipe + thresholds, once". The flat MLP stays as a reported row, so certificate check 6 still reproduces.
- **Lateral is gated with the predicted nose,** as the label is defined. An Encoder that loses the nose fails the lateral gate; nose accuracy is reported alongside.
- Filed:
  - [Readout version 2 in the harness](03-readout-version-2-in-the-harness.md): the implementation, which specifies the recipe;
  - [Readout threshold revision](04-readout-threshold-revision.md);
  - [An Encoder that keeps the nose](05-an-encoder-that-keeps-the-nose.md).
