# Readout recipe on random Tracks (results)

Ticket: [Readout recipe on random Tracks](../../issues/02-readout-recipe-on-random-tracks.md). Run 2026-12-10, Apple M1 Pro, MPS.

- Code: [cache.py](cache.py) (Frames, labels, Latents cached once in gitignored `runs/proto-readout/`), [heads.py](heads.py) (candidate heads). Raw numbers, one JSON line per run: [results-v2.jsonl](results-v2.jsonl), [results-v1.jsonl](results-v1.jsonl).
- Sets, all Displaced Frames under the train Look:
  - **fit**: `FrameSampler(train, seed 0, stream 13, displace)` in 1,024-chunks, so the first 65,536 are exactly the harness's training Frames; 131,072 cached.
  - **gate**: val `eval_picks(4096, stream 10)`, the gate cell on val.
  - **fresh**: train `eval_picks(4096, stream 11)`, new Frames of the fitted Tracks.
  - **fitted**: the first 4,096 fit Frames themselves.
- Inputs: `vae-v1`, the `vae-v2` run (`runs/vae/20261210-1018-vae-v2`), lossless pixels (space-to-depth (192, 8, 8) for grid heads; raw 64 × 64 for the pixel CNN).
- Only val was touched; `test` stays untouched.

## What failed, and why

Five findings, in the order they turned up:

1. **Car and labels are aligned.** The car's pixel centroid sits 0.08 m (median) from the label pose. Its pixel axis matches θ to 2.9° (median, mod 180°). Car, road and background colours are random per Look.
2. **The flat MLP half-memorises.** `vae-v2` fitted Frames: lateral p95 1.21 m. Gate: 2.54 m, at or below predict-0.
3. **A conv / attention head on the grid finds the car but not the pose.** Absolute position from `vae-v2` drops to p50 0.43 m / p95 1.09 m on held-out Tracks (flat MLP: 3.66 m p95). Lateral and relative heading stay at predict-0.
4. **Trained longer, the conv head only memorises.** At 16 k steps on relative heading it reaches 0.6° p95 on fitted Frames and 43° on the gate cell, even on fresh Frames of the fitted Tracks (41°). Doubling the Frames to 131 k changes nothing.
5. **So the *targets* are the bottleneck, not the input or the head size.** Lateral and relative heading are *relations* between car and road: a difference of two orientations, a signed offset whose sign depends on the nose. Supervised only on the relation, every head finds memorising easier than generalising.

## The recipe that reads: decomposed targets, one joint head

Train the head on parts that are each local and in frame coordinates, then **derive** the gated labels from them:

| target | value | needs the nose |
|---|---|---|
| car axis | (cos 2θ, sin 2θ): θ mod 180° | no |
| road axis at the car | (cos 2τ, sin 2τ), τ = θ − rel. heading: the travel tangent mod 180° | no |
| offset | centreline → car vector in metres: lateral · (−sin τ, cos τ) | no |
| nose | (cos θ, sin θ) | yes |

- **Derived relative heading** = car axis − road axis, wrapped to (−90°, 90°].
- **Derived lateral** = offset · right-hand normal of τ̂, where τ̂ is the road-axis direction within 90° of the predicted nose. The nose only supplies the sign.
- **One joint net** (all 7 columns, standardised, summed MSE). Trained per target, the pixel CNN never left the plateau on offset and nose (loss 1.0, even on fitted Frames). Joint, the axis targets teach the trunk to find the car, and the rest follows.
- **Grid head** ("conv"): per-channel standardised (C, 8, 8) + 2 coordinate channels → 3 × [Conv3×3 128, GELU] → attention pooling (4 heads, softmax over the 64 cells) → Linear 128→256, GELU → Linear 256→7. AdamW lr 1e-3, wd 1e-4, cosine over 8,000 steps × 256, on 131,072 fit Frames.
- **Fit cost**: ≈ 5 min on MPS for the head, plus ≈ 1 min encoding.

## The table (val; lateral m, relative heading °, p50 / p95 [/ p99])

Bars, thresholds version 1: lateral p95 ≤ 0.25 / p99 ≤ 0.5 m; relative heading p95 ≤ 8° / p99 ≤ 16°.

| recipe × input | gate: lateral | gate: rel. heading | fresh: lat. p95 / head. p95 | fitted: lat. p95 / head. p95 | nose (gate) |
|---|---|---|---|---|---|
| predict-0 | 0.98 / 1.91 / 2.04 | 15.2 / 29.6 / 58.2 | 1.91 / 29.5 | 1.90 / 29.4 | — |
| flat MLP (harness), `vae-v2`, 65 k | 1.03 / 2.54 / 3.20 | 15.2 / 37.4 / 56.6 | 2.33 / 36.7 | 1.21 / 26.3 | — |
| flat MLP, `vae-v1`, 65 k (harness run) | 1.01 / 2.20 / 2.82 | 15.6 / 33.6 / 59.5 | 2.17 / 33.3 | — | — |
| flat MLP, pixels (s2d), 65 k | 0.98 / 1.97 / 2.24 | 15.2 / 30.7 / 58.8 | 2.01 / 31.2 | 1.87 / 29.7 | — |
| conv, direct targets, `vae-v2`, 65 k | 0.98 / 2.00 / 2.36 | 15.2 / 29.6 / 58.7 | 2.01 / 29.7 | 1.91 / 29.5 | — |
| conv, direct, rel. heading only, `vae-v2`, 16 k steps | — | 14.6 / 42.9 / 59.7 | — / 41.4 | — / 0.6 | — |
| conv, direct targets, `vae-v1` / pixels (s2d), 65 k | ≈ predict-0 | ≈ predict-0 | ≈ predict-0 | ≈ predict-0 | — |
| **decomposed joint, conv, `vae-v2`, 131 k** | **0.23 / 2.67 / 3.63** | **6.6 / 23.0 / 43.2** | 2.05 / 21.5 | 0.43 / 15.6 | 84.7 % |
| — same, with the true travel direction | 0.62 (p95) | — | 0.60 | 0.43 | — |
| decomposed joint, conv, `vae-v1`, 131 k | 0.70 / 3.15 / 3.64 | 15.0 / 30.6 / 61.0 | — | 0.87 / 29.6 | 55.2 % |
| decomposed joint, conv + BatchNorm, pixels (s2d), 131 k | 0.92 / 2.58 / 3.36 | 15.1 / 29.6 / 57.5 | — | 2.64 / 29.5 | 49.8 % |
| **decomposed joint, pixel CNN (64 × 64), 131 k** | **0.093 / 0.335 / 0.788** | **3.5 / 12.0 / 21.3** | 0.31 / 11.4 | 0.23 / 8.9 | 99.3 % |

Parts on the gate cell (decomposed joint, p50 / p95):

| input | car axis (°) | road axis (°) | \|offset\| error (m) |
|---|---|---|---|
| `vae-v2` | 4.5 / 17.3 | 4.4 / 16.4 | 0.18 / 0.58 |
| pixel CNN | 2.4 / 8.0 | 2.4 / 9.2 | 0.09 / 0.31 |
| `vae-v1` | 15.7 / 43.9 | 7.1 / 32.9 | 0.34 / 1.13 |

**v1 regression** (displaced v1 Frames, same displacement distribution as world v2 ticket 01; v1 val = gate, 65,536 fit Frames):

| `vae-v1` on v1 | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) |
|---|---|---|
| flat MLP (Step 10a reference: 0.11 / 3.9 p95) | 0.031 / 0.114 / 0.260 | 1.2 / 4.0 / 8.0 |
| decomposed joint, conv | 0.020 / 0.068 / 0.115 | 0.8 / 2.5 / 4.0 |

## Reading

1. **The decomposition is the fix.** On `vae-v2`, gate-cell lateral p50 falls from 0.98 m to 0.23 m and relative heading p50 from 15° to 6.6°. Fitted-vs-gate gaps shrink from memorising to ordinary.
2. **The positive control passes, but only with a pixel trunk.** On raw pixels, a small CNN with the same targets reads lateral at 0.34 m and relative heading at 12° p95 on held-out Tracks, with the nose right 99.3 % of the time. It was still improving at 8 k steps.
   - The *grid* head can't read space-to-depth pixels. A lossless 8 × 8 grid of raw 8 × 8-pixel patches isn't readable by three 3 × 3 convs: decoding a patch into "car here, axis this way" is an Encoder's job.
   - So space-to-depth is a fair control for the targets, not for the grid head.
3. **`vae-v2`'s tail is its nose.** The lateral p95 (2.67 m) comes from sign flips: the nose reads right on 84.7 % of gate Frames. With the true travel direction, p95 is 0.62 m. This is the carcheck's nose finding (heading p95 40°) seen through the readout. A better Encoder (the map's fog) is what fixes it, not the readout.
4. **`vae-v1` on v2 fails**, as it should (16 dB reconstructions). It works as a negative control: the new recipe doesn't read pose from an Encoder that lost it.
5. **The v1 result is kept, and improved**: 0.068 m / 2.5° vs the flat MLP's 0.114 m / 4.0°.
6. **No input passes thresholds version 1 yet**, not even pixels at 8 k steps (0.335 m / 12.0° p95). Whether the bars or the training budget move is the threshold-revision ticket's question.
