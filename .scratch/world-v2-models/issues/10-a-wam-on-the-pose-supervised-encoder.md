# A WAM on the pose-supervised Encoder

Labels: wayfinder:task
Status: closed
Assignee: mgrue
Blocked by: 08-wam-v2-on-vae-v2.md
Parent: ../MAP.md

## Question

Is `wam-v2`'s failure the Encoder's or the WAM's? Train the same 194-Token WAM with the same Step 7 recipe on **`sup16`**: the pose-supervised 16 × 8 × 8 ceiling Encoder from [An Encoder that keeps the nose](05-an-encoder-that-keeps-the-nose.md), which passes readout version 2 on val (lateral p95 0.222 m, rel. heading p95 8.3°, nose 99.8 %). Compare its §9 offline gates with `wam-v2` (steer RMSE 0.54, commit 0.51) and run its closed-loop `gate` set.

AFK. **A diagnostic, never the destination's Encoder:** pose labels stay ruled out for the promoted Encoder ([Redraw the destination after the Encoder plateau](06-redraw-the-destination-after-the-encoder-plateau.md)).

- `sup16` lives in `runs/proto-nose/20261214-1213-sup16` (VAE checkpoint format, no trained decoder). The WAM trainer needs it as a Checkpoint with a card. Either freeze it under a clearly diagnostic name (for example `diag-sup16`, `--force`, marked as a diagnostic on the card, `can_decode` effectively meaningless), or train it against a scratch `--root`. Imagined Frames won't decode.
- Budget: ≈ 3 h 50 training + eval, ≈ 55 min for the gate set. On the single M1 Pro, run it after [Closed loop for wam-v2](09-closed-loop-for-wam-v2.md), or in parallel at a slower pace.

## Check

- §9 offline gates and the action loss curve, next to `wam-v2` and `wam-v1`.
- The closed-loop `gate` verdict.
- A reading:
  - **passes / near the gates:** the Encoder is the bottleneck, and the WAM can drive random Tracks from a pose-rich Observation;
  - **fails like `wam-v2`:** the WAM recipe or the Observation (no State, random Tracks) is the bottleneck, whatever the Encoder.

## Comments

- 2026-12-14, from [Closed loop for wam-v2](09-closed-loop-for-wam-v2.md): every Driver crashes on the v2 `gate` set, so compare **survival** as well as the gates. Crash Tick median: `wam-v2` 25, zero-steer 16, `wam-v1` 17. `wam-v1` is no reference here: its absolute State only fits the v1 Track. Re-run `crash_modes.py` and `steer_bias.py` from [the results](../prototypes/09-closed-loop-wam-v2/RESULTS.md) on the `sup16` run. The telling number is the steer's correlation with the lateral offset: `wam-v2` 0.02, the Expert −0.62.
- 2026-12-14, with the user: go. The WAM trains on `sup16` **straight from its Run directory** (`--encoder runs/proto-nose/20261214-1213-sup16`; `Enc.card_of` reads a Run's `config.json`). So nothing diagnostic is frozen under `checkpoints/`, and the WAM stays a Run and is never promoted. Smoke (`runs/wam/20261214-2237-smoke-sup16`, 200 steps): loads, trains at 81 Windows/s (as on `vae-v2`), evaluates. The "imagined future" pose rows mean nothing on `sup16`: its decoder was never trained for it. Full run: `caffeinate -i uv run python -m wam.policy train --name diag-sup16 --encoder runs/proto-nose/20261214-1213-sup16 --data data/step3-v2`, the Step 7 recipe unchanged, started 22:49, ≈ 3 h 50.
- 2026-12-15, **training results** (`runs/wam/20261214-2250-diag-sup16`, 214.3 min training, ≈ 82.9 Windows/s). Step 7 loss check PASSES. **§9 offline gates FAIL**, but better than `wam-v2` on every action metric except follow:

  | | rmse steer / throttle (≤ 0.15) | commit (≥ 0.9) | follow (≥ 0.9) | any balance | two-sided | k ≤ 4 steer | best-of-16 steer | EMA val action loss |
  |---|---|---|---|---|---|---|---|---|
  | WAM on `sup16` | **0.405 / 0.442** | **0.770** | **0.509** | 0.517 | 0.961 | 0.296 | 0.128 | 0.286 |
  | `wam-v2` (on `vae-v2`) | 0.543 / 0.515 | 0.512 | 0.690 | 0.547 | 1.000 | 0.567 | 0.205 | 0.489 |
  | predict zero (v2) | 0.621 / 0.498 | | | | | | | |
  | `wam-v1` (v1, State Token) | 0.063 / 0.019 | 0.990 | 1.000 | 0.468 | 0.996 | | | ≈ 0.008 train |

  - The action loss curve sits below `wam-v2`'s from 2k steps on (EMA val 0.43 vs 0.63 at 8k, 0.34 vs 0.58 at 16k, 0.286 vs 0.489 at 32k). It's still falling (0.303 → 0.286 over the last 8k steps), and a small train/val gap opens (0.25 / 0.29). Still ≈ 35× `wam-v1`'s.
  - The near-term steer (k ≤ 4) halves (0.30 vs 0.57), so the pose in the Latents is used for the next Actions. The full-horizon RMSE stays far from 0.15.
  - The imagined-future pose rows mean nothing here (`sup16`'s decoder is untrained).
- 2026-12-15, **closed loop** (`runs/drive/20261215-0236-20261214-2250-diag-sup16`, 1,088 s): FAIL, 98.3 % crashes, Pace 0.176, 0.62 Fractional laps, followed 87.5 %. Full tables: [results](../prototypes/10-wam-on-sup16/RESULTS.md).

### Resolution (2026-12-15)

**Both bottlenecks are real. The Encoder is the first, and the WAM recipe or the State-free Observation is the second.**

1. **Offline: FAIL, better than `wam-v2`.** Steer RMSE 0.405 (against 0.543 and predict-zero 0.621), commit 0.77 (against 0.51), k ≤ 4 steer 0.30 (against 0.57), EMA val action loss 0.286 (against 0.489). Still ≈ 3× the steer gate and ≈ 35× `wam-v1`'s loss.
2. **Closed loop: FAIL, but it drives.** Crashes 98.3 %, median crash 8.5 s (`wam-v2` 1.7 s), 0.62 Fractional laps (0.09), Pace 0.176 (0.026). It reaches the Forks: 57 Passages, 12 of them wrong, followed 87.5 %.
3. **What changed.** The steer follows the Expert (per-episode corr. 0.63 against 0.00; sign agreement 74 % against 45 %) instead of the Direction prior. So pose-readable Latents are what `wam-v2` was missing first.
4. **What's still missing.** Its crashes are mostly off the outside of arcs (84 % on arcs, 79 % of those outward). Its correction for the lateral offset is about a third of the Expert's (corr. −0.15 against −0.51): too little, too late. No Encoder change on this map closes that.
5. **The destination's answer is: no.** With the Step 7 recipe, a WAM on world v2 doesn't drive held-out random Tracks from the Observation alone. Not on `vae-v2` (crashes in ≈ 2 s), and not even on a pose-supervised Encoder (≈ 8 s). Separating the WAM recipe from the missing State is beyond this map's runs.

The diagnostic WAM stays a Run (`runs/wam/20261214-2250-diag-sup16`), never promoted.
