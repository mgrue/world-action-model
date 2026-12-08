# Ticket 01 results: Track-relative readout on the v1 encoders

Prototype: `readout_rel.py` (raw numbers in `out/*.json`, log in `out/run.log`).

    uv run python .scratch/world-v2/prototypes/01-readout/readout_rel.py ENCODER [--displace]

## Setup

- Encoders: `vae-v1`, Step 10a `c30k_idmonly`, `s8k_idmonly`, `s8k_frozen` (frozen random target).
- Frames: 65,536 train (stream 7), the Step 4 check's 4,096 val Frames (stream 5); clean + 4 colour Probes. Same as Step 10a ticket 01.
- Readout: ridge (λ by the Step 10a rule on an episode hold-out) and MLP 1024→512→512→K, **one MLP per label group** (a joint 12-output net read abs pose ~3× worse than Step 10a; per-group reproduces Step 10a's abs numbers).
- Labels (from the stored State, nearest Route by `project`):
  - **lateral** (m): signed offset from the nearest Route's centreline, + = right of the direction of travel.
  - **relative heading** (°): heading − Route tangent in the direction of travel.
  - **Station** (m): regressed as cos / sin of 2π·s / L, scored as circular distance.
  - **branch**: outer / inner / shared, one-hot, scored as accuracy.
- **derived**: lateral / relative heading computed by projecting the abs-predicted x, y, θ onto the Track (Direction from the predicted nose).
- **zero**: predict lateral 0, relative heading 0.
- Frame sets:
  - **recorded**: as driven in `data/step3-v1`.
  - **displaced**: each car moved U(−2, 2) m along the road normal and turned U(−30°, 30°), seeded per Frame, for train and eval alike; labels recomputed.

## Recorded Frames (MLP, clean, p50 / p95 / max)

| | pos (m) | heading (°) | lateral (m) | rel. heading (°) | branch |
|---|---|---|---|---|---|
| zero | | | 0.01 / 0.21 / 1.06 | 0.3 / 3.5 / 60 | |
| vae-v1 | 0.09 / 0.23 / 2.70 | 0.4 / 1.7 / 15 | 0.01 / 0.03 / 0.78 | 0.4 / 3.6 / 34 | 99.7 % |
| c30k_idmonly | 0.08 / 0.22 / 2.85 | 0.5 / 2.3 / 14 | 0.01 / 0.05 / 0.95 | 0.4 / 3.3 / 33 | 99.7 % |
| s8k_idmonly | 0.07 / 0.19 / 3.81 | 0.5 / 2.9 / 14 | 0.02 / 0.08 / 0.94 | 0.4 / 3.4 / 38 | 99.6 % |
| s8k_frozen | 0.22 / 0.55 / 2.65 | 1.4 / 6.1 / 179 | 0.03 / 0.22 / 1.04 | 0.3 / 3.6 / 63 | 98.7 % |

Relative heading is at the zero baseline for every encoder: the Expert never leaves the line, so this set can't measure it.

## Displaced Frames (MLP, clean, p50 / p95 / max)

| | pos (m) | heading (°) | lateral (m) | rel. heading (°) | branch |
|---|---|---|---|---|---|
| zero | | | 0.96 / 1.89 / 2.59 | 15.7 / 29.3 / 98 | |
| vae-v1 | 0.16 / 0.40 / 1.34 | 1.0 / 3.3 / 12 | 0.03 / 0.11 / 1.94 | 1.1 / 3.9 / 49 | 99.8 % |
| c30k_idmonly | 0.29 / 0.85 / 4.23 | 1.9 / 7.1 / 72 | 0.06 / 0.23 / 3.07 | 2.6 / 9.2 / 75 | 99.8 % |
| s8k_idmonly | 0.25 / 0.66 / 2.16 | 2.5 / 8.8 / 124 | 0.06 / 0.25 / 4.73 | 3.4 / 12.3 / 85 | 99.7 % |
| s8k_frozen | 0.50 / 1.15 / 2.59 | 10.3 / 33.6 / 177 | 0.52 / 1.76 / 3.69 | 15.5 / 29.5 / 179 | 99.1 % |

Direct vs derived (displaced, MLP, p95):

| | lateral direct | derived | rel. heading direct | derived |
|---|---|---|---|---|
| vae-v1 | 0.11 | 0.32 | 3.9 | 4.4 |
| c30k_idmonly | 0.23 | 0.61 | 9.2 | 9.3 |
| s8k_idmonly | 0.25 | 0.49 | 12.3 | 10.4 |
| s8k_frozen | 1.76 | 1.01 | 29.5 | 35.3 |

Ridge (reported only), displaced, p95: lateral 1.57 / 1.18 / 1.16 / 1.88 m, rel. heading 26.5 / 26.7 / 27.8 / 32.1°, all near the zero baseline (1.89 m / 29.3°).

## Colour Probes (displaced, MLP, lateral p95 m / rel. heading p95 ° / branch acc)

| | no_kerb | brown_grass | light_road | blue_car |
|---|---|---|---|---|
| vae-v1 | 0.30 / 9.1 / 99.4 % | 1.58 / 25.9 / 94.2 % | 1.58 / 27.6 / 70.6 % | 2.31 / 42.1 / 90.2 % |
| c30k_idmonly | 0.62 / 17.5 / 99.5 % | 1.92 / 34.2 / 93.4 % | 1.78 / 35.1 / 92.8 % | 2.49 / 43.4 / 83.6 % |
| s8k_idmonly | 0.53 / 17.6 / 99.6 % | 1.64 / 34.1 / 94.7 % | 2.41 / 53.0 / 71.2 % | 2.79 / 45.9 / 86.0 % |
| s8k_frozen | 5.86 / 30.1 / 94.6 % | 13.07 / 164.6 / 82.0 % | 8.94 / 32.8 / 28.2 % | 2.93 / 30.2 / 62.2 % |

Station (displaced, MLP, p95): 0.26 / 0.40 / 0.34 / 0.43 m: readable on the one Track.
