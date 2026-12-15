# A WAM on the pose-supervised Encoder: results

Ticket: [A WAM on the pose-supervised Encoder](../../issues/10-a-wam-on-the-pose-supervised-encoder.md). 2026-12-15.

## Runs

| Run | What | Command |
|---|---|---|
| `runs/wam/20261214-2250-diag-sup16` | the WAM, Step 7 recipe unchanged, on `sup16` (214.3 min) | `caffeinate -i uv run python -m wam.policy train --name diag-sup16 --encoder runs/proto-nose/20261214-1213-sup16 --data data/step3-v2` |
| `runs/drive/20261215-0236-20261214-2250-diag-sup16` | closed-loop `gate` set, default Scheme (1,088 s) | `caffeinate -i uv run python -m wam.closedloop eval runs/wam/20261214-2250-diag-sup16` |

Crash-mode scripts: [`crash_modes.py`, `steer_bias.py`](../09-closed-loop-wam-v2/).

## Offline (§9, val): FAIL, better than `wam-v2`

| | rmse steer / throttle (≤ 0.15) | commit (≥ 0.9) | follow (≥ 0.9) | k ≤ 4 steer | best-of-16 steer | EMA val action loss |
|---|---|---|---|---|---|---|
| WAM on `sup16` | **0.405** / 0.442 | **0.770** | 0.509 | 0.296 | 0.128 | 0.286 |
| `wam-v2` (`vae-v2`) | 0.543 / 0.515 | 0.512 | 0.690 | 0.567 | 0.205 | 0.489 |
| predict zero | 0.621 / 0.498 | | | | | |
| `wam-v1` (v1, State Token) | 0.063 / 0.019 | 0.990 | 1.000 | | | ≈ 0.008 |

## Closed loop (v2 `gate` set): FAIL

| Gate (threshold) | WAM on `sup16` | `wam-v2` | Expert |
|---|---|---|---|
| crashes (≤ 5 %) | **98.3 %** (CI 94.1–99.5) | 100 % | 0 % |
| Pace ratio (≥ 0.85) | **0.176** | 0.026 | 1.000 |
| followed (≥ 95 %) | **87.5 %** (12 wrong Passages, now not vacuous) | 98.3 % (vacuous) | 100 % |
| balance (30–70 %) | 66.7 % PASS (CI 35–88, only 12 `any` Passages) | n/a | 46.3 % |
| Fractional laps (report) | **0.62** | 0.09 | 3.57 |

| Behaviour | WAM on `sup16` | `wam-v2` | zero-steer | Expert |
|---|---|---|---|---|
| crash Tick p10 / 50 / 90 | 35 / **127** / 398 (8.5 s median) | 9 / 25 / 54 (1.7 s) | 6 / 16 / 29 | no crash |
| steer ~ shadow Expert, per-episode corr. (median) | **0.63** | 0.00 | | |
| steer sign agreement (\|e\| > 0.1) | **74 %** | 45 % | | |
| steer ~ lateral offset, corr. (median) | **−0.15** | 0.02 | | −0.51 (shadow) |
| crashes on arcs / of those outward | 84 % / **79 %** | 57 % / 39 % | | |
| Passages (outer / inner / wrong) | 28 / 17 / 12 | 1 / 0 / 0 | | 201 / 213 / 0 |
| Fork flips | 53 / 93 approaches | 8 / 15 | | |

## Reading

Neither of the ticket's two clean outcomes; **both bottlenecks are real**:

1. **The Encoder was the first bottleneck.** With the pose readable in its Latents, the same recipe steers *with* the Expert (corr. 0.00 → 0.63), survives 5× longer (median 1.7 → 8.5 s), reaches the Forks and follows the Instruction mostly. The steer is no longer the Direction prior (mean ±0.28, the data's own). The offline gap to `wam-v2` says the same (k ≤ 4 steer 0.57 → 0.30).
2. **With the Encoder fixed, the WAM still fails the gate.** 98 % crash. Most crashes are off the outside of arcs (84 % on arcs, 79 % of those outward): the car corrects too little and too late. Its steer's correlation with the lateral offset is −0.15, against the Expert's −0.51, so the feedback is about a third as strong. The full-horizon steer RMSE (0.41) is still ≈ 3× the gate, and the action loss is ≈ 35× `wam-v1`'s. It's still falling slowly, with a train/val gap opening.

So, on this map's question: **no. A WAM trained on world v2 with the Step 7 recipe doesn't drive held-out random Tracks from the Observation alone.** With the label-free Encoder it crashes within ≈ 2 s, and even with a pose-supervised Encoder (labels ruled out for the real one) it crashes within ≈ 8 s. The fixed-Track `wam-v1` had the pose handed to it as a State Token, which neither v2 WAM gets. The remaining gap with a pose-rich Encoder belongs to the WAM recipe or the State-free Observation, and this map's runs don't separate those two.
