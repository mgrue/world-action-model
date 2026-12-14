# wam-v2 on vae-v2

Labels: wayfinder:prototype
Status: closed
Assignee: mgrue
Blocked by: 07-promote-vae-v2-with-its-test-verdict.md
Parent: ../MAP.md

## Question

Train the 194-Token WAM (world v2 SPEC §10) on the frozen `vae-v2` Checkpoint with the Step 7 recipe on Dataset v2. Does the recipe need changes, and what budget is needed? Promote the result as `wam-v2`.

HITL: the budget, any recipe change and the promotion are decided with the user.

- Budget reference: `wam-v1` took ≈ 3 h 04 min, and the 194-Token model adds ≈ +40 min (SPEC §17). The latent-stacking fallback exists (§10.1).
- Offline metrics: the Step 7 action gates (rmse, commit, follow, balance, two-sided) on val, next to `wam-v1`'s.

## Check

- A training run with its offline metrics on val, a short smoke drive, and the wall-clock time.
- A recommendation with the user: promote as `wam-v2` (new name, never reused), or the recipe change to try first.

## Comments

- 2026-12-14, smoke run (300 steps, `runs/proto-wam/20261214-1619-smoke-v2`): **79.4 Windows/s** on `vae-v2` / Dataset v2, against ≈ 93 for `wam-v1` (32k × 32 / 11,041 s). The 194-Token model is ≈ 15 % slower. Rendering isn't the bottleneck (≈ 870 Frames/s needed).
- `python -m wam.policy train` had no way to pick the Encoder (it always used the recipe default `vae-v1`). Added `--encoder` with a test (`test_cli_encoder`) and a README line; commit `2a14451`.
- 2026-12-14, with the user: **the Step 7 recipe unchanged** (32k steps, batch 32, lr 3e-4, the `wam-v1` ModelConfig with the 194-Token Observation), so the comparison changes only the world and the Encoder. Run: `caffeinate -i uv run python -m wam.policy train --name v2 --encoder vae-v2 --data data/step3-v2` → `runs/wam/20261214-1623-v2`, started 16:23, ≈ 3 h 50 with evals.
- 2026-12-14, **run results** (`runs/wam/20261214-1623-v2`, 225.8 min training + eval, finished ≈ 20:15). The Step 7 loss check PASSES (EMA val video 2.01 → 0.094, action 2.32 → 0.489), but **the §9 offline gates FAIL**:

  | | rmse steer / throttle (≤ 0.15) | commit (≥ 0.9) | follow (≥ 0.9) | any balance | two-sided |
  |---|---|---|---|---|---|
  | `wam-v2` (val, Dataset v2) | **0.543 / 0.515** | **0.512** | **0.690** | 0.547 | 1.000 |
  | baseline: predict zero (v2) | 0.621 / 0.498 | | | | |
  | `wam-v1` (v1, privileged State Token) | 0.063 / 0.019 | 0.990 | 1.000 | 0.468 | 0.996 |

  - The action loss is ≈ 50× `wam-v1`'s at every step (train 0.47 vs 0.008 at 32k; 0.84 vs 0.12 at 2k). Train ≈ val (0.47 / 0.49), so nothing is overfit. The loss is still falling slowly (0.52 → 0.47 over the last 8k steps), but nowhere near the gates: steer RMSE in the periodic evals went 0.73 → 0.62 → 0.57 → 0.51.
  - Steer RMSE is barely better than always predicting zero (0.54 vs 0.62), and best-of-16 reaches 0.21. The Fork commit is near chance.
  - Imagined future: the pose drifts quickly (heading median 13.7° at k = 2, 81° at k = 16; the vae floor is ≈ 0.2 m).
  - **Not a like-for-like comparison:** `wam-v1` had a privileged State Token (x, y, cos θ, sin θ, v; `wam.legacy`). `wam-v2` must read the pose from `vae-v2` Latents, whose readout fails (lateral p95 2.77 m, heading p95 22°). So the gap mixes the loss of the State with random Tracks and the Encoder.

### Resolution (2026-12-14)

Decided with the user. **`checkpoints/wam-v2` is promoted with `--force`: the agreed Step 7 recipe on `vae-v2` fails the §9 offline gates.**

1. **Recipe and budget.** The Step 7 recipe was kept unchanged (32k steps, batch 32, lr 3e-4, the `wam-v1` ModelConfig with the 194-Token Observation). It trained in 225.8 min at 79.5 Windows/s; the val and periodic evals bring the total to ≈ 3 h 50. `--encoder` was added to `wam.policy train` (`2a14451`).
2. **Offline verdict: FAIL** (see the comment above). Steer RMSE 0.543 against a 0.15 gate (predict-zero 0.621, `wam-v1` 0.063), throttle 0.515, Fork commit 0.512, follow 0.690. The action loss is ≈ 50× `wam-v1`'s throughout, with no overfit, and it was still falling slowly. Doubling the steps won't close a 3× RMSE gap.
3. **Why it isn't attributable yet.** `wam-v1` drove with a privileged State Token (`wam.legacy`). `wam-v2` must read the pose from Latents that the readout shows don't carry it (`test` lateral p95 2.77 m). The gap mixes losing the State, random Tracks and the Encoder.
4. **Promotion.** `python -m wam.policy promote runs/wam/20261214-1623-v2 --name wam-v2 --force`: card `verdict FAIL, forced true`, Encoder `vae-v2`, git `2a144511` (clean), `train_s` 13,546. It loads as a v2 `Policy` on `vae-v2`.
5. **Next, with the user:** the closed loop runs **only the v2 `gate` set**. Robustness runs only if the gate passes, so ≈ 3 h aren't spent on a model expected to crash. **The attribution graduates now**, without waiting for the closed-loop FAIL, because the offline FAIL is unambiguous: [A WAM on the pose-supervised Encoder](10-a-wam-on-the-pose-supervised-encoder.md).
