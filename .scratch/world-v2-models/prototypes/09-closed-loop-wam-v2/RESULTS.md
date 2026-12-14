# Closed loop for wam-v2: results

Ticket: [Closed loop for wam-v2](../../issues/09-closed-loop-for-wam-v2.md). 2026-12-14.

## Runs

| Run | Driver | Command |
|---|---|---|
| `runs/drive/20261214-2224-wam-v2` | `wam-v2` (on `vae-v2`), Expert reference | `caffeinate -i uv run python -m wam.closedloop eval wam-v2` |
| `runs/drive/20261214-2228-wam-v1` | `wam-v1`, privileged legacy Driver (State input) | `caffeinate -i uv run python -m wam.closedloop eval wam-v1` |
| `runs/drive/20261214-2231-saboteur-zero-steer` | zero-steer saboteur (a floor) | `uv run python -m wam.closedloop eval saboteur:zero-steer` |

All three runs use the v2 `gate` set (120 held-out Tracks, seeds 9100000–9100119, 20 per Instruction × Direction) and the default Scheme (execute_k 1, 4 samples, coherence ρ 0.9, 4 flow steps, cfg 1/1, per_replan seeds).

## Gate verdict: FAIL

| Gate (threshold) | `wam-v2` | `wam-v1` (privileged) | Expert |
|---|---|---|---|
| crashes (≤ 5 %) | **100 %** (CI 96.9–100) | 100 % | 0 % |
| Pace ratio (≥ 0.85) | **0.026** | 0.018 | 1.000 |
| followed (≥ 95 %) | 98.3 % (vacuous, see below) | 98.3 % (vacuous) | 100 % |
| balance (30–70 %) | **n/a** (no `any` Passage) | n/a | 46.3 % |
| Fractional laps (report) | 0.09 | 0.06 | 3.57 |
| verdict | **FAIL** | FAIL | (reference) |

Survival, since every Driver crashes (crash Tick p10 / 50 / 90 at 15 Hz):

| Driver | crash Tick p10 / 50 / 90 | Pace ratio | Steer sign agreement | Mean throttle | Arc crashes outward |
|---|---|---|---|---|---|
| zero-steer saboteur | 6 / 16 / 29 | 0.014 | n/a | n/a | n/a |
| `wam-v1` (privileged) | 7 / 17 / 37 | 0.018 | 0.49 | 0.90 | 77 % |
| `wam-v2` | 9 / **25** / 54 | 0.026 | 0.45 | 0.36 | 39 % |

- `followed` passes only vacuously: one Passage happened in 120 episodes. It counts episodes without a wrong Passage, and the car crashes before reaching the Fork.
- Road (`wam-v2`): Outward offset on arcs mean −0.09 m, p95 0.93 m; |relative heading| p95 38.2°; dist mean 0.56 m, p95 1.22 m. The Outward offset has no meaning when every episode crashes in its first seconds.
- Per-Look-Probe breakdown: not run. The Look Probes are robustness conditions (`heldout_look`), and robustness runs only on a gate pass.

## Failure modes

Scripts: `crash_modes.py`, `steer_bias.py`, `nose_vs_steer.py` (run with `uv run python <script> runs/drive/20261214-2224-wam-v2 [runs/readout/20261214-1553-vae-v2]`).

1. **It crashes at once.** Crash Tick p10 / 50 / 90 = 9 / 25 / 54, which is 0.6 / 1.7 / 3.6 s. 57 % of crashes are on arcs, 61 % of those on the inside, and 38 are Island crashes. The car speeds up from 2.85 to ≈ 5.0 m/s by the crash, a little below the Expert at the same Tick (5.56).
2. **The steer ignores the pose.** The per-episode correlation of steer with the shadow Expert's steer is 0.00 (median), and with the lateral offset 0.02 (the Expert: −0.62). The steer sign agrees with the shadow Expert on 45 % of Ticks where |expert| > 0.1, which is chance. In 28 / 120 episodes it agrees on less than 20 %.
3. **It drives on the Direction prior.** Mean steer is +0.40 on cw and −0.40 on ccw Tracks. Dataset v2 has +0.28 / −0.28, so it's the same sign, the data's convention, and not a bug. It just turns harder than the data. The shadow Expert, correcting back, averages −0.12 / +0.11. The WAM learned the marginal "this Direction turns this way" and not the feedback from the Observation, so it oversteers into the inside of arcs.
4. **Nose flips are not the cause.** On the Frames the car actually saw (re-rendered), the `vae-v2` readout heads read the nose right on 86.5 % of Ticks. The steer agrees with the Expert on 52 % of Ticks where the nose reads right and on 54 % where it reads wrong. The per-episode correlation of nose accuracy with steer agreement is 0.05. The 28 anti-steering episodes have a median nose accuracy of 100 %. These checks use real Frames, not imagined ones: whatever the imagined future shows, the Action doesn't follow the nose the Latents carry.

## `wam-v1` is no reference on random Tracks

`wam-v1`'s privileged State is the absolute pose (x, y, cos θ, sin θ, v) on the one v1 Track it was trained on, so it means nothing on a new Track. It crashes faster than `wam-v2` (median 17 Ticks, like zero-steer). It runs at nearly full throttle (0.90 against the Expert's 0.63) and goes off the outside on 77 % of its arc crashes: it replays the fixed Track's speed. So the ticket's "privileged legacy Driver" comparison carries no information on the v2 sets. The useful references here are the Expert (ceiling), the zero-steer saboteur (floor), and later `sup16` (the attribution).

## Reading

`wam-v2` fails the gate as decisively as the offline gates predicted (steer RMSE 0.54 vs predict-zero 0.62). It survives ≈ 1.5× longer than zero-steer (median 25 vs 16 Ticks), and no Driver here finishes a lap. It doesn't drive a degraded version of the Expert's line. It drives open-loop on the Direction prior and crashes within ≈ 2 s. The Latents carry the nose most of the time, and lateral within 0.62 m p95 given the true direction ([Promote vae-v2 with its test verdict](../../issues/07-promote-vae-v2-with-its-test-verdict.md)). Yet the WAM's steer is uncorrelated with the pose even where the readout reads it. So the label-free WAM objective did not learn to extract the feedback the Latents partly hold. That points beyond the Encoder alone, to the WAM recipe or the State-free Observation. [A WAM on the pose-supervised Encoder](../../issues/10-a-wam-on-the-pose-supervised-encoder.md) separates the two.
