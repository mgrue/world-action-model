# Promote vae-v2 with its test verdict

Labels: wayfinder:task
Status: closed
Assignee: mgrue
Blocked by: 06-redraw-the-destination-after-the-encoder-plateau.md
Parent: ../MAP.md

## Question

Promote `runs/vae/20261210-1018-vae-v2` to `checkpoints/vae-v2` (a new name, never overwritten) through the existing `wam.compressor` promote path, and run readout version 2 on `test` once. What is its verdict under thresholds version 2?

AFK. The verdict is expected to be FAIL ([An Encoder that keeps the nose](05-an-encoder-that-keeps-the-nose.md)). It's recorded as a finding, not a blocker ([Redraw the destination after the Encoder plateau](06-redraw-the-destination-after-the-encoder-plateau.md)).

## Check

- `checkpoints/vae-v2` committed, and it loads as `Encoder(kind="vae")`.
- The `test` readout report (gate cell, parts table, Look Probes) is linked from the ticket.
- The val-vs-test gap is noted, with `test` used only this once.

### Resolution (2026-12-14)

Done (AFK). **`checkpoints/vae-v2` is promoted. Its readout version 2 verdict on `test` is FAIL, the expected finding.**

- **Promotion.** `python -m wam.compressor promote runs/vae/20261210-1018-vae-v2 --name vae-v2 --force`. `--force` was needed because the carcheck clean gate fails (heading p95 ≈ 40°), and the card records `"verdict": "FAIL", "forced": true`, as decided in [Redraw the destination after the Encoder plateau](06-redraw-the-destination-after-the-encoder-plateau.md). Card: git `4917a853`, `data/step3-v2`. It loads as `Encoder(kind="vae")`: (16, 8, 8) Latents, `can_decode` True.
- **`test` readout** (`python -m wam.readout eval vae-v2 --split test`, run once, ≈ 10 min). Report: [readout-vae-v2-test.md](../prototypes/07-vae-v2-test/readout-vae-v2-test.md), metrics: [json](../prototypes/07-vae-v2-test/readout-vae-v2-test-metrics.json), run `runs/readout/20261214-1553-vae-v2`.

| gate cell (held-out Tracks × training Looks) | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) | nose | car axis p95 | road axis p95 | lateral, true direction p95 |
|---|---|---|---|---|---|---|
| bars (thresholds version 2) | — / ≤ 0.4 / ≤ 0.8 | — / ≤ 13 / ≤ 24 | | | | |
| **`test`** | 0.233 / **2.765 / 3.693** | 6.5 / **22.2 / 36.6** | 84.5 % | 16.7° | 16.1° | 0.62 m |
| `val` (ticket 03) | 0.225 / 2.787 / 3.652 | 6.5 / 23.0 / 48.2 | 85.4 % | 17.8° | 16.6° | 0.61 m |
| predict-0 (`test`) | 0.976 / 1.914 / 2.054 | 15.3 / 29.5 / 51.3 | | | | |

**Verdict: FAIL** on all four bars.

- **Val vs `test`:** the val numbers carry over (p95 within 0.03 m and 0.8°; only rel. heading p99 is lower on `test`, 36.6° vs 48.2°). No val overfit, and the plateau is a property of the Encoder. The fitted cell is identical by construction (same train picks).
- **Look Probes on `test`:** the nose drops to 72–83 % (`white_road` 71.8 %), and the axes degrade most on `checker_grass` (car axis p95 53.5°) and `decor` (43.2°). The v1 colour Probes hold (nose 81–86 %).
- `test` has now been used once, for `vae-v2`.
