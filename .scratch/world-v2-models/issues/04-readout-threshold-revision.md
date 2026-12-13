# Readout threshold revision

Labels: wayfinder:grilling
Status: closed
Assignee: mgrue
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
- Harness numbers (readout version 2, val, gate cell; from [Readout version 2 in the harness](03-readout-version-2-in-the-harness.md)), p50 / p95 / p99:
  - `vae-v2`: lateral 0.225 / 2.787 / 3.652 m, relative heading 6.5 / 23.0 / 48.2°, nose 85.4 %; lateral with the true direction p95 0.614 m.
  - `vae-v1`: lateral 0.702 / 3.149 / 3.647 m, relative heading 15.0 / 30.9 / 57.0°, nose 54.9 %.
  - predict-0: 0.978 / 1.913 / 2.038 m, 15.1 / 29.6 / 58.2°.
  - v1 reference (displaced v1 Frames, `vae-v1`): 0.067 m / 2.45° p95 (thresholds version 1 were ≈ 2× the flat MLP's 0.11 m / 3.9°).
- Budget cost: the gate head takes 150 s per 8,000 steps on MPS; encoding the training Frames takes ≈ 3.5 min per 65 k. Reports: [vae-v2](../prototypes/03-readout-v2/report-vae-v2-val.md), [vae-v1](../prototypes/03-readout-v2/report-vae-v1-val.md).

### Resolution (2026-12-13)

Decided with the user (grilling). Code, test and SPEC are updated, and readout version 2 is now frozen. The sweep is in [prototypes/04-readout-budget/RESULTS.md](../prototypes/04-readout-budget/RESULTS.md).

1. **What a pass means: a screen, checked against driving.** A pass means the Encoder keeps the pose the Frames show, close to what is readable from raw pixels. The bars are anchored on the pixel CNN positive control and checked against the Crash margin so they aren't stricter than driving needs. Closed loop has its own gates. Purely driving-based bars (≈ 0.5 m / 15°) would be too loose to separate candidates in [An Encoder that keeps the nose](05-an-encoder-that-keeps-the-nose.md): `vae-v2` with the true direction reads 0.62 m.
2. **Budget: 8,000 head steps, unchanged.** On `vae-v2` and `vae-v1`, 16k and 32k steps don't improve the gate cell, and 32k memorises (fitted heading p95 11.5 → 7.9° while gate p99 43 → 50°). Only the pixel CNN gains (0.335 → 0.246 m), because it learns its own perception. The risk that a good Encoder is under-read at 8k can't be measured until one exists. Ticket 05 reports each candidate's fitted-vs-gate gap. A narrow fail with a small gap goes to the user, not into a budget change.
3. **Bars: thresholds version 2 = lateral p95 ≤ 0.4 m / p99 ≤ 0.8 m, relative heading p95 ≤ 13° / p99 ≤ 24°.** That's ≈ 1.5× the pixel CNN at 32k steps (0.246 / 0.538 m, 8.8 / 15.7°), rounded.
   - Version 1 sat on the anchor, and the control itself failed two of its bars.
   - 2× (≈ 0.5 m / 18°) comes close to `vae-v2` without its nose and would let a blurry car axis pass.
   - 0.4 m ≈ 0.6 px, ¼ of the 1.55 m Crash margin; p99 0.8 m ≈ ½ of it.
   - `vae-v2` fails every bar.
4. **The nose is report-only.** Lateral is gated with the predicted nose: a flip costs 2·|lateral|, and over half the gate Frames have |lateral| > 0.4 m, so lateral p99 ≤ 0.8 m needs the nose right on ≈ 98.5 % of the Frames where it matters. A fifth bar would almost never decide a verdict. Nose accuracy stays in the parts table.
5. **No Encoder kind is excluded by design.** SPEC's "IDM-only at its v1 level would fail heading (9–12°), deliberately" is dropped. That was a v1 measurement on one Track with the old readout, and an IDM-anchored Encoder that reaches 13° / 24° on v2 has earned its place.

**Changed:**
- `THRESHOLDS = {"version": 2, …}` in `src/wam/readout.py`.
- `tests/test_wam_readout.py`: `test_frozen_readout_version_2` pins `RECIPE` (version 2, 131,072 Frames, 8,000 steps), `THRESHOLDS` and the four gated keys; the verdict boundary test runs on the new bars.
- World v2 SPEC §11 (note, §11.1, §11.3) and §16 (dated note: the one-time revision is used up).
- README.
- `test` stays untouched.
