# A pretrained Encoder kind and its readout screen: results (2026-12-21)

`wam.dino` (e830d8f): a frozen timm DINO ViT-S, patch tokens of the last block at 16 × 16 (bilinear upscale), 2 × 2 fold to 8 × 8, label-free PCA to C = 32, per-channel normalisation. Readout version 2 on val. Queue [queue.sh](queue.sh), log `runs/dino-08.log`.

Bar (agreed before the readout): lateral p95 ≤ 1.0 m **and** nose ≥ 95 % on the `gate` cell (held-out Tracks × training Looks).

| val, `gate` cell | plateau (9 label-free) | DINOv3 S/16 split | DINOv2 S/14 split | DINOv2 S/14 plain | `sup16` |
|---|---|---|---|---|---|
| lateral p95 | 2.10–2.96 m | 3.38 m | 3.33 m | 3.44 m | 0.22 m |
| rel. heading p95 | 20.6–24.7° | 20.8° | 22.4° | 23.7° | 8.3° |
| nose | 79–91 % | 59.4 % | 64.1 % | 55.0 % | 99.8 % |
| lateral with the true direction, p95 | 0.60–0.92 m | **0.52 m** | 0.59 m | 0.60 m | 0.22 m |
| car axis p95 | 14.3–20.4° | 17.6° | 18.2° | 20.4° | 4.9° |
| branch | 92.2–96.7 % | **96.8 %** | 96.3 % | 96.0 % | 97.3 % |
| predict-0 lateral p95 | | 1.91 m | | | |

Readouts: `runs/readout/20261220-2302-20261220-2302-dinov3-s16-split`, `…-2354-dinov2-s14-split`, `runs/readout/*-20261221-0041-dinov2-s14-plain`.

**All three fail the bar.** Frozen DINO features place the car and its axis as well as the best label-free Encoders (lateral with the true direction 0.52 m, car axis 17.6°) and read the scene better (branch 96.8 %), but they barely tell the car's front from its back (nose 55–64 %, chance 50 %). A wrong nose flips the lateral sign, so lateral p95 is worse than predicting 0. The nose is the plateau's bottleneck too (79–91 %); DINO is worse at it. The split PCA helps a little over plain (nose 64 vs 55 %, lateral with the true direction about equal).

PCA (split): the car half holds 44 % (DINOv3) / 26 % (DINOv2) of the within-episode residual variance, the background half 12 % / 29 %.

GPU time: Mac ≈ 2.5 h (three builds × 5 min, three readouts × 45 min, checks and a smoke build).

## Nose-aimed variant (2026-12-21)

DINOv2 S/14 reg4, split PCA, **block 8 of 12** and **nearest-neighbour upscaling** (`--interp nearest`, 736f8f6). Queue [variant.sh](variant.sh), log `runs/dino-08-variant.log`, readout `runs/readout/20261221-0654-20261221-0654-dinov2-s14-split-b8-nearest`. Decision rule agreed beforehand: unless the nose moves clearly above 80 %, resolve as "doesn't beat the plateau".

| val, `gate` cell | DINOv2 S/14 split (last block, bilinear) | same, block 8, nearest |
|---|---|---|
| lateral p95 | 3.33 m | 3.17 m |
| rel. heading p95 | 22.4° | 22.6° |
| nose | 64.1 % | **74.1 %** |
| lateral with the true direction, p95 | 0.59 m | 0.61 m |
| car axis p95 | 18.2° | 18.4° |
| branch | 96.3 % | 95.6 % |

The nose responds (+10 points) but stays below the plateau (79–91 %) and far from the bar (95 %); lateral p95 still fails (3.17 m against 1.0 m). Position, axis and branch are unchanged. PCA: the car half holds 28 % of the within-episode residual variance.

GPU time: Mac ≈ 0.7 h (build 4 min, readout 36 min); ticket 08 in all ≈ 3.2 h.
