# Readout threshold revision: budget sweep

Ticket: [Readout threshold revision](../../issues/04-readout-threshold-revision.md). Script: [sweep.sh](sweep.sh), which reuses ticket 02's
[heads.py](../02-readout-recipe/heads.py) on its cached Frames and Latents (`runs/proto-readout/`, tag `budget`).
Decomposed joint targets, 131,072 training Frames, val. Run 2026-12-10, M1 Pro / MPS.

## Gate cell (held-out Tracks × training Looks), p50 / p95 / p99

| input, head | steps | lateral (m) | rel. heading (°) | nose | lateral, true dir. p95 | fitted rel. heading p95 | time |
|---|---|---|---|---|---|---|---|
| `vae-v2`, grid conv | 8k (ticket 02) | 0.230 / 2.672 / 3.634 | 6.6 / 23.0 / 43.2 | 84.7 % | 0.619 | — | 298 s |
| `vae-v2`, grid conv | 16k | 0.221 / 2.703 / 3.661 | 6.3 / 22.8 / 42.8 | 85.8 % | 0.621 | 11.5 | 318 s |
| `vae-v2`, grid conv | 32k | 0.230 / 2.838 / 3.745 | 6.6 / 24.1 / 50.0 | 85.2 % | 0.646 | 7.9 | 631 s |
| `vae-v1`, grid conv | 8k (ticket 02) | 0.695 / 3.149 / 3.636 | 15.0 / 30.6 / 61.0 | 55.2 % | 1.426 | — | — |
| `vae-v1`, grid conv | 32k | 0.750 / 3.269 / 3.671 | 15.3 / 42.8 / 64.2 | 54.1 % | 1.474 | 20.8 | 622 s |
| pixel CNN (64 × 64) | 8k (ticket 02) | 0.093 / 0.335 / 0.788 | 3.5 / 12.0 / 21.3 | 99.3 % | 0.319 | — | — |
| pixel CNN (64 × 64) | 32k | **0.073 / 0.246 / 0.538** | **2.5 / 8.8 / 15.7** | **99.8 %** | 0.243 | 2.9 | 3,007 s |
| predict-0 | — | 0.978 / 1.913 / 2.038 | 15.1 / 29.6 / 58.2 | — | — | — | — |

## Findings

1. **The grid head doesn't gain from more steps.** On `vae-v2` and `vae-v1`, 16k and 32k steps don't improve the gate cell. At 32k the fitted
   error keeps falling (`vae-v2` rel. heading p95 11.5 → 7.9°) while the gate cell gets worse (p99 43 → 50°): memorisation. The budget
   stays at 8,000 steps.
2. **The pixel CNN keeps improving** (0.335 → 0.246 m, 12.0 → 8.8° p95), because it learns its own perception from raw pixels. At 32k it sits
   on thresholds version 1 and fails two of the four (lateral p99 0.538 > 0.5, heading p95 8.8 > 8). It becomes the anchor for thresholds
   version 2: ≈ 1.5× its numbers, rounded, i.e. 0.4 / 0.8 m and 13 / 24°.
