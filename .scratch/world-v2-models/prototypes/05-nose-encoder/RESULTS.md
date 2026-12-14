# An Encoder that keeps the nose: round 1 (results)

Ticket: [An Encoder that keeps the nose](../../issues/05-an-encoder-that-keeps-the-nose.md). Run 2026-12-13/14, Apple M1 Pro, MPS.

- Script: [pilot.py](pilot.py), queue: [queue.sh](queue.sh). Each pilot is a **4,000-step warm-start fine-tune of `vae-v2`** (`runs/vae/20261210-1018-vae-v2`), batch 128, lr 3e-4 (200-step warmup, cosine to 5 %), seed 0, `train` Look. Then readout version 2 on val (`wam.readout eval <run> --split val`, harness defaults) and, where it decodes, the carcheck (4,096 val Frames).
- Runs (gitignored): `runs/proto-nose/20261213-*-ft-*`, `20261214-0031-ft-jepa`; readouts in `runs/proto-nose/readout/`. Reports: [ft-lam30](readout-ft-lam30-val.md), [ft-nose](readout-ft-nose-val.md), [ft-lam100](readout-ft-lam100-val.md), [ft-idm](readout-ft-idm-val.md), [ft-jepa](readout-ft-jepa-val.md).
- Signals (with the user): render-time masks as loss weights and recorded actions are allowed, pose labels are not.
- Throughput: data from 4 worker processes, 320 Frames/s with reconstruction (vs 165 for `vae-v2`, whose renderer ran in series with the model step).

| candidate | what changes |
|---|---|
| `ft-lam30` | control: the unchanged recipe, 4k more steps |
| `ft-nose` | + weight 100 on nose pixels (≈ 15 px / Frame, lit-colour classified inside the car region): the nose gets ≈ 25 % of the loss |
| `ft-lam100` | car-region weight λ 30 → 100 |
| `ft-idm` | + 0.05 × IDM loss (mean steer over 6 Ticks from the two Frames' μ grids, Step 10a's weak head); batches of 64 pairs |
| `ft-jepa` | no reconstruction: EMA target encoder (0.996), action-conditioned conv predictor (grid at t + 6 executed actions + speed reading → batch-standardised target grid at t + 6), + 0.25 × IDM, per-channel std hinge |

## Table (val; readout gate cell = held-out Tracks × training Looks)

Thresholds version 2: lateral p95 ≤ 0.4 / p99 ≤ 0.8 m, relative heading p95 ≤ 13 / p99 ≤ 24°. **Every candidate fails every bar.**

| candidate | train min | carcheck pos / head p95 | PSNR all / car | lateral p50/p95/p99 (m) | rel. heading p50/p95/p99 (°) | nose | car axis p95 | road axis p95 | lateral true dir p95 | train-Tracks rel. heading p95 | Look Probes nose (min) | worst Probe car axis p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `vae-v2` (baseline) | 155 | 0.51 m / 39.8° | 38.1 / 30.8 | 0.23 / 2.79 / 3.65 | 6.5 / 23.0 / 48.2 | 85.4 % | 17.8 | 16.6 | 0.61 | 21.3 | 73 % (white_road) | 56° (checker_grass) |
| `ft-lam30` | 30 | 0.51 m / 38.9° | 38.5 / 31.5 | 0.22 / 2.58 / 3.60 | 6.2 / 22.3 / 49.1 | 86.4 % | 16.4 | 15.8 | 0.63 | 21.1 | 73 % (white_road) | 62° (checker_grass) |
| `ft-nose` | 26 | 0.53 m / 38.4° | 37.9 / 31.5 | 0.21 / 2.57 / 3.64 | 6.2 / 20.8 / 41.7 | 87.5 % | 15.4 | 16.1 | 0.62 | 20.2 | 74 % (white_road) | 56° (checker_grass) |
| `ft-lam100` | 26 | 0.54 m / 44.0° | 37.5 / 32.0 | 0.20 / 2.49 / 3.63 | 5.9 / 20.6 / 39.5 | 88.7 % | 14.8 | 15.7 | 0.62 | 19.9 | 76 % (white_road) | 56° (checker_grass) |
| `ft-idm` | 26 | 0.51 m / 39.5° | 38.1 / 30.8 | 0.26 / 2.96 / 3.69 | 6.2 / 20.7 / 37.1 | 79.4 % | 14.3 | 16.7 | 0.68 | 20.8 | 65 % (cyan_car) | 50° (decor) |
| `ft-jepa` | 14 | — (no decoder) | — | 0.31 / 2.10 / 3.55 | 7.0 / 24.6 / 43.4 | 91.2 % | 17.2 | 17.0 | 0.92 | 22.6 | 83 % (decor) | 48° (decor) |

Gate-cell extras (reported): branch accuracy 92.4 / 92.3 / 92.8 / 93.1 / 94.3 / 94.6 %, curvature ahead p50 0.071 / 0.070 / 0.072 / 0.071 / 0.067 / **0.034** 1/m, |offset| error p95 0.58 / 0.59 / 0.58 / 0.58 / 0.63 / 0.81 m, absolute position p95 3.66 / 3.62 / 3.23 / 3.15 / 1.97 / 1.97 m (same row order). Pixel CNN positive control (ticket 04, 32k): 0.246 m / 8.8° p95, nose 99.8 %.

"Train-Tracks rel. heading p95" is the readout's train Tracks × training Looks cell (fresh Frames of the fitted Tracks), the harness's closest stand-in for the fitted-vs-gate gap. In every row it is within 1–3° of the gate cell, so the head isn't memorising Tracks: the information isn't readable from the Latents at all.

## Findings

1. **Loss weighting barely moves the Latents.** With a quarter of the loss on 15 nose pixels, the nose goes 86.4 → 87.5 % (λ 100: 88.7 %), car axis p95 16.4 → 15.4°, and the decoded heading (carcheck) doesn't change (38–44°). Car PSNR rises by < 1 dB. A reconstruction VAE at 16 × 8 × 8 doesn't hold the nose when asked to, at least not within 4k fine-tune steps.
2. **Two more bottlenecks than the nose.** Every VAE variant reads lateral at **0.62 m p95 even with the true direction** (bar 0.4), with |offset| p95 ≈ 0.58 m. The **road axis stays at 15.7–17.0°** p95 in all six rows; no candidate targeted it. With a perfect nose and car axis, relative heading would still fail 13°.
3. **IDM sharpens the car axis (14.3°) but loses the nose (79 %).** That fits steer being readable from the car's motion without its orientation sign.
4. **The temporal JEPA is the only real change.** It has the best nose (91.2 %, Probes ≥ 83 %), halves curvature-ahead error (0.034 vs 0.071 1/m) and has the best absolute position. But its offset gets worse (0.81 m p95), so lateral with the true direction is 0.92 m. It learns where the road goes and the car's motion, and loses the fine offset that reconstruction kept. It ran 14 min.
5. **Why reconstruction Latents resist the grid head** (ticket 02): the head reads semantic grids, not compressed patches. Lossless space-to-depth pixels on the same grid head sit at predict-0. A VAE Latent is a compressed patch code. Weighting the loss changes what the code stores, not whether the pose is laid out where three 3 × 3 convs can read it.

## Outcome

**(b) none passes**: the gap goes to the user before more compute. Best rows against the bars: lateral p95 2.1 m (JEPA) / 2.5 m (λ 100) vs 0.4; relative heading p95 20.6° vs 13.

# Round 2 (2026-12-14)

With the user: VAE + action-conditioned forward prediction, and more channels. Queue: [queue2.sh](queue2.sh); readout of the wide VAE through [readout_wide.py](readout_wide.py) (widens the `vae` kind in-process, the harness unchanged). Reports: [ft-fwd05](readout-ft-fwd05-val.md), [ft-fwd20](readout-ft-fwd20-val.md), [vae-z64](readout-vae-z64-val.md).

| candidate | what changes |
|---|---|
| `ft-fwd05`, `ft-fwd20` | reconstruction kept (λ 30), + 0.05 / 0.2 × forward prediction: the round 1 conv predictor maps μ_t + the 6 executed actions + speed reading to the stop-grad, batch-standardised μ grid at t + 6. 4k warm-start, batches of 64 pairs |
| `vae-z64` | the Step 4 recipe from scratch with **64 channels per cell** (4× the Latent), 12k steps, lr 1e-3. A capacity test |

| candidate | train min | carcheck pos / head p95 | PSNR all / car | lateral p50/p95/p99 (m) | rel. heading p50/p95/p99 (°) | nose | car axis p95 | road axis p95 | lateral true dir p95 | train-Tracks rel. heading p95 | curv. ahead p50 | Look Probes nose (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `vae-v2` (baseline) | 155 | 0.51 m / 39.8° | 38.1 / 30.8 | 0.23 / 2.79 / 3.65 | 6.5 / 23.0 / 48.2 | 85.4 % | 17.8 | 16.6 | 0.61 | 21.3 | 0.071 | 73 % (white_road) |
| `ft-fwd05` | 28 | 0.50 m / 38.9° | 38.5 / 31.4 | 0.22 / 2.64 / 3.63 | 6.3 / 22.1 / 41.7 | 86.0 % | 16.8 | 16.1 | 0.64 | 20.8 | 0.071 | 73 % (white_road) |
| `ft-fwd20` | 27 | 0.50 m / 38.4° | 38.2 / 30.6 | 0.24 / 2.42 / 3.58 | 7.1 / 24.7 / 44.6 | 88.4 % | 20.4 | 16.4 | 0.68 | 22.7 | 0.056 | 75 % (white_road) |
| `vae-z64` | 80 | 0.45 m / 39.7° | 38.2 / 30.3 | 0.23 / 2.35 / 3.58 | 6.5 / 23.6 / 48.6 | 87.8 % | 17.1 | 17.4 | 0.67 | 22.3 | 0.074 | 75 % (white_road) |

## Findings

1. **Nothing moves the gate cell.** Across round 1 and round 2, eight Encoders land on one plateau: nose 79–91 %, car axis p95 14–20°, road axis 16–17°, lateral with the true direction 0.61–0.92 m, relative heading p95 20.6–24.7°. Bars: 0.4 m / 13°.
2. **Capacity isn't the bottleneck.** `vae-z64` has 4× the Latent and decodes the same picture: car PSNR 30.3 dB, carcheck heading p95 39.7°, nose 87.8 %. Even with room to spare, the reconstruction objective doesn't keep the nose sharp.
3. **Forward prediction pulls toward the road ahead, not the pose.** At 0.2 it improves curvature ahead (0.056 vs 0.071 1/m) and the nose a little (88.4 %), but the car axis gets worse (20.4°). The predictor's loss (0.07 standardised) is mostly the predictable background.
4. **The 8 × 8 grid format can carry the pose, if it's trained for it.** The pixel CNN positive control is a stride-2 stem 64 → 8 × 8 followed by the same gate head (ticket 02, `heads.py`), and it reads 0.246 m / 8.8° p95. What separates it from every candidate is the training signal: it's trained on the pose targets. No label-free signal tried (pixels, a weighted nose, IDM, temporal JEPA, forward prediction, 4× capacity) lays the pose out like that.

## Outcome

**(b) again**: no candidate passes, and none is close. Brought to the user.

# Round 3 (2026-12-14)

With the user: a class-map target from render masks (a candidate, no pose labels), and a pose-supervised **ceiling diagnostic** (not a candidate). Queue: [queue3.sh](queue3.sh). Reports: [ft-seg](readout-ft-seg-val.md), [sup16](readout-sup16-val.md).

| run | what changes |
|---|---|
| `ft-seg` | reconstruction kept (λ 30), + 0.1 × a weak, local class-map loss: a 1 × 1 conv head maps each Latent cell alone to its 8 × 8 pixels' classes (grass / kerb / road / body / nose; CE weights 1 / 2 / 1 / 10 / 30). Targets come from render masks, not pose labels. 4k warm-start |
| `sup16` | **ceiling, not a candidate.** The `vae-v2` encoder (z = 16) trained end to end with a GateHead on the readout's gate targets, on Displaced Frames, with no reconstruction. 10k steps, then frozen and read by the unchanged harness with a fresh head. Shows whether a 16 × 8 × 8 grid can pass thresholds version 2 at all |

| run | train min | carcheck pos / head p95 | PSNR all / car | lateral p50/p95/p99 (m) | rel. heading p50/p95/p99 (°) | nose | car axis p95 | road axis p95 | lateral true dir p95 | train-Tracks rel. heading p95 | Look Probes nose (min) | held-out Looks lat. / rel. head. p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `vae-v2` (baseline) | 155 | 0.51 m / 39.8° | 38.1 / 30.8 | 0.23 / 2.79 / 3.65 | 6.5 / 23.0 / 48.2 | 85.4 % | 17.8 | 16.6 | 0.61 | 21.3 | 73 % (white_road) | — |
| `ft-seg` | 27 | 0.52 m / 39.9° | 38.0 / 30.8 | 0.22 / 2.86 / 3.75 | 6.1 / 21.7 / 38.5 | 82.2 % | 17.1 | 12.5 | 0.60 | 20.4 | 67 % (cyan_car) | 3.04 m / 31.0° |
| `sup16` (ceiling) | 35 | — (no decoder) | — | 0.065 / **0.222 / 0.503** | 2.4 / **8.3 / 15.6** | 99.8 % | 4.9 | 6.7 | 0.22 | 8.5 | 97.9 % (checker_grass) | 0.51 m / 15.2° |
| pixel CNN control (32k, ticket 04) | — | — | — | — / 0.246 / — | — / 8.8 / — | 99.8 % | | | | | | |

`sup16` Look Probes: all pass the gate bars except `checker_grass` (lateral p95 1.63 m, rel. heading p95 67°, road axis 69°), `decor` (0.60 m / 13.7°) and `wedge_nose` (0.33 m / 15.0°). Probes are reported, not gated.

## Findings

1. **`ft-seg` doesn't move the gate cell.** The class-map target sharpens the road axis (p95 16.6° → 12.5°), the first label-free signal to do so, but the nose gets worse (82.2 %) and lateral p95 stays at 2.86 m. Caveat: the seg head's per-class accuracy wasn't logged, so whether the 1 × 1 head actually learned the 15-pixel nose class (mean CE 0.20, dominated by background) is unknown.
2. **The 16 × 8 × 8 grid can pass.** `sup16` passes thresholds version 2 on val in the gate cell: lateral 0.222 / 0.503 m, rel. heading 8.3 / 15.6°, nose 99.8 %. A fresh 8k-step head reads it, and train-Tracks ≈ gate cell (8.5° vs 8.3°), so it generalises across Tracks without memorising. It beats the pixel CNN control (0.246 m / 8.8°).
3. **So the missing ingredient is the training signal, not the format, capacity or readout.** Nine label-free Encoders (pixels, weighted nose, longer, IDM, temporal JEPA, forward prediction, 4× capacity, class maps) sit on one plateau; only pose supervision lays the pose out readably.
4. `sup16` is weaker off the training Looks (held-out Looks 0.51 m / 15.2°, `checker_grass` fails), and it has no decoder, so no carcheck and no decoded picture.

## Outcome

**(b)**: no candidate within the allowed signals passes. The ceiling diagnostic passes, which turns the question into the user's: whether pose supervision may be used for training an Encoder.
