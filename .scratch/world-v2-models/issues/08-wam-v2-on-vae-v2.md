# wam-v2 on vae-v2

Labels: wayfinder:prototype
Status: open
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
