# Readout threshold revision

Labels: wayfinder:grilling
Status: open
Assignee:
Blocked by: 03-readout-version-2-in-the-harness.md
Parent: ../MAP.md

## Question

What are the readout bars for thresholds version 2, and how much training budget does readout version 2 get? Both are frozen together with readout version 2, once (SPEC §16, as amended by [Readout recipe on random Tracks](02-readout-recipe-on-random-tracks.md)).

- **Bars.** Thresholds version 1 (lateral p95 ≤ 0.25 / p99 ≤ 0.5 m, relative heading p95 ≤ 8° / p99 ≤ 16°) were ≈ 2× `vae-v1`'s displaced-v1 reference on one fixed Track. Random Tracks and Looks, held-out Tracks, and a derived readout change what "reads the pose" can mean.
  - Anchor the bars on the harness numbers from [Readout version 2 in the harness](03-readout-version-2-in-the-harness.md): `vae-v2`, `vae-v1`, predict-0.
  - Also anchor them on the pixel CNN positive control (prototype: 0.335 m / 12.0° p95 at 8 k steps, still improving).
  - And on what closed loop needs: the 1.55 m Crash margin, the Expert's errors.
- **Budget.** Whether the fixed 8,000 steps / 131,072 Frames stay, or grow, given that the positive control was still improving.
- **Nose.** Lateral is gated with the predicted nose (decided). Is nose accuracy also gated, or only reported?

## Check

- `THRESHOLDS = {"version": 2, ...}` and the recipe budget are decided, with a reason for each bar.
- SPEC §11.3 and `wam.readout` are updated, and a test pins the values.
- Then nothing about the readout changes again in this map.
- `test` stays untouched until an Encoder is up for its verdict.

## Comments

- The prototype's `vae-v2` numbers (gate, val): lateral 0.23 / 2.67 m (p50 / p95, nose 84.7 %; 0.62 m p95 with the true direction), relative heading 6.6 / 23.0°. Under any bar near version 1, `vae-v2` fails. That's expected: the Encoder loses the nose, and [An Encoder that keeps the nose](05-an-encoder-that-keeps-the-nose.md) is the next question.
