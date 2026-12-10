# Readout version 2 in the harness (results)

Ticket: [Readout version 2 in the harness](../../issues/03-readout-version-2-in-the-harness.md). Run 2026-12-10, Apple M1 Pro, MPS. Only val was touched; `test` stays untouched.

- Code: `src/wam/readout.py` (`RECIPE`, `gate_targets`, `derive`, `GateHead`, `parts`, `heads.pt` format 2), `tests/test_wam_readout.py` (20 tests), world v2 SPEC §11 and §16 amended.
- Harness runs (gitignored; the code was uncommitted at run time, identical to the Resolve commit):
  - `runs/readout/20261210-1752-20261210-1018-vae-v2`, full report: [report-vae-v2-val.md](report-vae-v2-val.md);
  - `runs/readout/20261210-1804-vae-v1`, full report: [report-vae-v1-val.md](report-vae-v1-val.md).
- v1 regression: [v1_regression.py](v1_regression.py) → [v1_regression.json](v1_regression.json).

## Gate cell, val (p50 / p95 / p99)

| input × readout | lateral (m) | rel. heading (°) | nose | lateral, true direction p95 (m) |
|---|---|---|---|---|
| predict-0 | 0.978 / 1.913 / 2.038 | 15.1 / 29.6 / 58.2 | — | — |
| `vae-v2`, version 2 (gate head) | **0.225 / 2.787 / 3.652** | **6.5 / 23.0 / 48.2** | 85.4 % | 0.614 |
| `vae-v2`, version 1 (flat MLP, reported) | 1.033 / 2.569 / 3.167 | 15.3 / 37.6 / 56.6 | — | — |
| `vae-v1`, version 2 (gate head) | 0.702 / 3.149 / 3.647 | 15.0 / 30.9 / 57.0 | 54.9 % | 1.436 |
| `vae-v1`, version 1 (flat MLP, reported) | 1.005 / 2.197 / 2.817 | 15.6 / 33.6 / 59.5 | — | — |
| *prototype, `vae-v2`* | *0.23 / 2.67 / 3.63* | *6.6 / 23.0 / 43.2* | *84.7 %* | *0.62* |
| *prototype, `vae-v1`* | *0.70 / 3.15 / 3.64* | *15.0 / 30.6 / 61.0* | *55.2 %* | — |

Gate-head parts on the gate cell (p50 / p95):

| input | car axis (°) | road axis (°) | \|offset\| error (m) |
|---|---|---|---|
| `vae-v2` | 4.6 / 17.8 | 4.4 / 16.6 | 0.177 / 0.580 |
| `vae-v1` | 15.8 / 45.0 | 7.3 / 33.1 | 0.335 / 1.132 |

- **The harness matches the prototype** within seed noise on both Encoders. The p50s and the nose agree to within 1 %; p99s move by a few degrees (`vae-v2` relative heading p99 48.2° vs 43.2°).
- **Version 1 reproduces bit for bit.** The flat MLP and ridge rows equal the pre-change harness runs exactly (`runs/readout/20261210-1307-…-vae-v2`, `20261210-1313-vae-v1`): they train on the first 65,536 Frames of the same draw.
- **Look Probes** (`vae-v2`, full table in the report): nose accuracy drops to 73 % on `cyan_car` and `white_road`, and the axes' p95 doubles or triples on `checker_grass` and `decor` (car axis 56° / 47°).

## v1 regression

`vae-v1` on displaced v1 val Frames (the cached ticket 02 set, 4,096 Frames), fitted through `wam.readout.fit` on Dataset v1 with 65,536 Frames:

| readout | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) |
|---|---|---|
| version 2 (gate head) | 0.020 / **0.067** / 0.115 | 0.77 / **2.45** / 3.99 |
| version 1 (flat MLP) | 0.032 / 0.113 / 0.276 | 1.16 / 4.00 / 7.76 |

Nose 100 %. At or below the flat MLP (bar: 0.11 m / 3.9°) and at the prototype's 0.068 m / 2.5°.

## Wall time (M1 Pro, MPS for the Encoder and the gate head)

| step | `vae-v2` | `vae-v1` |
|---|---|---|
| encode 131,072 training Frames | 453 s | 405 s |
| flat MLPs (CPU) + ridge | 67 s | 64 s |
| gate head, 8,000 steps | 150 s | 150 s |
| **fit** | **670 s** | **619 s** |
| val eval (16 cells × 4,096) | 80 s | 61 s |
| **total** | **≈ 12.5 min** | **≈ 11.5 min** |

Encoding dominates. The ticket's "≈ 1 min encoding 131 k Frames" was the prototype's cached-Frames figure; the harness renders the Frames too.
