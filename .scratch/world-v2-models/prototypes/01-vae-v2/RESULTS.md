# vae-v2: the Step 4 VAE recipe on Dataset v2 (results)

Ticket: [vae-v2: the Step 4 VAE recipe on Dataset v2](../../issues/01-vae-v2.md). Run 2026-12-10, Apple M1 Pro, MPS.

- Run: `runs/vae/20261210-1018-vae-v2` (gitignored, **not promoted**). The Step 4 recipe unchanged: arch 32/64/128/128, 2 blocks, 8 × 8 × 16 Latent, λ = 30 car-region weight, KL 1e-3, 12,000 steps × 128, seed 0. Data `data/step3-v2`, train split, `train` Look.
- Readout runs: `runs/readout/20261210-1307-20261210-1018-vae-v2`, `runs/readout/20261210-1313-vae-v1`. Full tables: [vae-v2](readout-vae-v2-val.md), [vae-v1](readout-vae-v1-val.md).
- Carcheck: the training run's end-of-training eval (4,096 v2 val Frames, [stdout](train-vae-v2-stdout.txt)); `vae-v1` via `wam.compressor eval vae-v1 --data data/step3-v2` ([log](evals.log)).
- Contact sheet: [contact-vae-v2.png](contact-vae-v2.png).

## Training

| | `vae-v2` (Dataset v2) | `vae-v1` (Dataset v1) |
|---|---|---|
| wall time | 154.8 min | ≈ 84 min |
| throughput | 161–165 Frames/s | 304 Frames/s |
| rec loss, step 1k / 4k / 12k | 0.0715 / 0.0388 / 0.0220 | 0.0300 / 0.0154 / 0.0074 |
| val rec, step 12k | 0.0225 | 0.0071 |
| KL, step 12k | 2.87 | 1.10 |

The loss was still falling slowly at 12k (0.0229 → 0.0220 over the last 2k steps). Val tracks train throughout: no Track overfitting. Throughput halved against v1, probably from per-batch compositing over the cached background (not profiled).

## Carcheck on v2 val (clean Latents, 4,096 Frames)

Gate: position p95 ≤ 0.3 m, max ≤ 0.6 m; heading p95 ≤ 10°, max ≤ 30°.

| Encoder | found | pos p95 / max (m) | head p95 / max (°) | PSNR all / car / bg (dB) | verdict |
|---|---|---|---|---|---|
| `vae-v2` clean | 100 % | 0.515 / 0.818 | 39.8 / 177.9 | 38.1 / 30.8 / 38.5 | FAIL |
| `vae-v2` noisy (+0.1·N) | 100 % | 0.517 / 0.855 | 44.6 / 172.8 | 35.8 / 29.7 / 36.1 | FAIL |
| `vae-v1` clean | 100 % | 0.398 / 1.293 | 180 / 180 | 15.7 / 13.8 / 15.8 | FAIL |

Look Probes (`vae-v2`, report only): position p95 0.48–0.72 m, heading p95 37–65°. Worst: `checker_grass` (26.4 dB, pos p95 0.72 m) and `white_road` (heading p95 65°).

**What the contact sheet shows.** The car is kept: a body-coloured blob in the right place on every Track and Look, and backgrounds, kerbs and decor reconstruct cleanly. The **nose** is what goes: the two-colour body/nose pattern smears, so the heading estimate flips (worst rows 137–178°). That is a different failure from Step 10a's JEPA (car dropped) and from `vae-v1` on v2 (16 dB, nothing readable).

## Readout on v2 val (development split, no verdict)

Gate cell = held-out Tracks × training Looks. Thresholds version 1: lateral p95 ≤ 0.25 m / p99 ≤ 0.5 m, relative heading p95 ≤ 8° / p99 ≤ 16°.

| | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) | branch acc. | abs. pos p95 (m) |
|---|---|---|---|---|
| `vae-v2` MLP, gate cell | 1.03 / 2.57 / 3.17 | 15.3 / 37.6 / 56.6 | 92.4 % | 3.66 |
| `vae-v2` MLP, train Tracks × train Looks | 0.87 / 2.33 / 3.01 | 14.8 / 37.3 / 59.8 | 95.1 % | 2.51 |
| `vae-v2` ridge, gate cell | 0.98 / 1.92 / 2.10 | 15.2 / 29.9 / 58.7 | 79.9 % | 9.67 |
| `vae-v1` MLP, gate cell | 1.01 / 2.20 / 2.82 | 15.6 / 33.6 / 59.5 | 74.7 % | 20.27 |
| `vae-v1` MLP, train Tracks × train Looks | 0.95 / 2.17 / 2.69 | 15.1 / 33.3 / 59.1 | 85.2 % | 12.86 |
| pixel control (space-to-depth, 16 k Frames; PLAN.md Part 4) | — / 2.35 / — | — | — | — |
| predict-0 / majority class | 0.98 / 1.91 / 2.04 | 15.1 / 29.6 / 58.2 | 72.5 % | — |

Every Look and Probe row of `vae-v2` sits at lateral p95 2.4–2.7 m, heading p95 35–39°: the readout reads the same nothing everywhere.

## Reading

1. **The car is in the Latents.** The decoder places it at 0.52 m p95 on held-out Tracks, yet the MLP's absolute position p95 is 3.66 m (2.51 m on fresh Frames of train Tracks).
2. **The readout doesn't carry over even within the train Tracks.** The "train Tracks × training Looks" cell scores fresh Frames (pick stream 11) of the Tracks the readout was fitted on (stream 13, 65,536 Frames ≈ 14 per Track). There the MLP's lateral p95 is 2.33 m, no better than the gate cell and worse than predict-0. The error on the fitted Frames themselves wasn't measured; the MLP (1024 → 512 → 512, 4,000 steps × 256 ≈ 16 epochs) may well memorise them.
3. **The failure doesn't depend on the input.** A 16 dB `vae-v1`, a 38 dB `vae-v2` and lossless pixels all land at or below predict-0. A better Encoder alone can't pass this readout.
4. **The readout reads some of the road.** On held-out Tracks, branch accuracy is 92 % against 72.5 % majority. Curvature-ahead p50 is 0.024 1/m on train Tracks but 0.071 on held-out (baseline 0.084), so that part is mostly memorised Tracks. It picks up Track-level features but not the car's pose relative to them.
5. **Separately, `vae-v2` loses the nose.** Heading p95 is 40° on the carcheck. Even with a working readout, relative heading would be capped by the Encoder.

## Decision

Outcome **(c)**, with the user: the readout recipe is the bottleneck. `vae-v2` is **not promoted**. File a ticket on the readout recipe, a certified interface (HITL). The nose loss stays on the map as fog for a later Encoder.
