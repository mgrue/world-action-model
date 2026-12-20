# A Pose State Token Run on sup16

Labels: wayfinder:prototype
Status: open
Assignee: mgrue
Blocked by: 02-a-pose-state-token-switch.md, 03-recipe-screens-on-sup16.md
Parent: ../MAP.md

## Question

Does the unchanged Step 7 recipe drive when it gets the exact pose? Train the WAM on `sup16` with the Pose State Token switch on: first an 8k Screen, ranked against the baseline Screen of [Recipe Screens on sup16](03-recipe-screens-on-sup16.md) on `dev`, then the full 32k-step Run and its `gate` set closed loop (a privileged Driver).

HITL: the reading is agreed with the user. Budget ≈ 6 GPU-hours.

## Design (agreed with the user, 2026-12-20)

Redrawn after [DAgger on sup16](09-dagger-on-sup16.md): the best `sup16` WAM is now the bigger network plus DAgger, so the Pose State Token is tested on that setup, not on the plain Step 7 recipe, and compared with DAgger round 3 (`runs/wam/20261216-2051-dagger-r3`) instead of the old baseline. No 8k Screen.

1. **Stage A (rented):** the bigger network (d=384, depth 12) **with the Pose State Token, from scratch, 64k steps**, on Dataset v2 plus the three DAgger rounds already collected (`data/dagger-sup16/round-{1,2,3}`, 25 % per batch). Then `dev` on the Mac.
2. **Stage B (rented, while A's `dev` runs):** **one DAgger round from its own drives**: 240 rollouts by the Stage A WAM (round index 4, fresh Tracks; rollout workers now pass the true States to a Pose State Token WAM), labelled like ticket 09, store `data/dagger-sup16-pose/round-4`; fine-tune 16k steps, lr 1e-4, warm-up 500, on Dataset v2 plus rounds 1–4. Then `dev` and the `gate` on the Mac.
3. **Reading, fixed in advance, against round 3 on the same 120 `gate` episodes** (crashes 22.5 %, followed 72.5 %, 27 % of scored `outer`/`inner` Fork passages wrong), separately for crashes and for the Fork:
   - **pose is the gap:** clearly better (paired Δ crash Tick CI above 0, or the wrong-passage rate halved) **and** close to the gate (crashes ≤ 10 %, or followed ≥ 90 %);
   - **partly:** clearly better but not close;
   - **not the gap:** within noise of round 3: the recipe or the data is the cause, whatever the input.

Budget estimate: rented ≈ 1.5 h + 1.1 h ≈ $1.05; Mac ≈ 2 × 1.3 h `dev` + 3.1 h `gate` ≈ 5.7 h. Script: [prototypes/04-pose-token/run.sh](../prototypes/04-pose-token/run.sh).

## Check

- The Screen row next to the four recipe Screens, and the full Run's §9 offline gates and `gate` verdict next to the `sup16` baseline (98.3 % crashes, median 8.5 s, steer vs lateral −0.15).
- A reading:
  - **passes or comes close:** the recipe can drive from an exact pose, and the gap is reading the pose from Latents precisely or quickly enough;
  - **fails like the baseline:** the recipe or the data is the cause, whatever the input; [DAgger on sup16](09-dagger-on-sup16.md), next, tests the data.
- GPU time used.
