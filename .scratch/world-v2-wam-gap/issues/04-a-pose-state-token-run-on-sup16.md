# A Pose State Token Run on sup16

Labels: wayfinder:prototype
Status: closed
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

## Comments

### Resolution (2026-12-20)

**The missing State is not the gap, for crashes or for the Fork: a WAM that gets the exact pose still fails the `gate` with 15.0 % crashes and 83.3 % followed, within noise of DAgger round 3 by the rule fixed in advance.** Reading agreed with the user. [Results](../prototypes/04-pose-token/RESULTS.md).

| `gate` (120) | DAgger round 3 | **Pose B** |
|---|---|---|
| crashes | 22.5 % | **15.0 %** [9.7, 22.5] |
| Pace | 0.773 | **0.894** PASS |
| followed | 72.5 % | **83.3 %** |
| wrong / scored `outer`·`inner` passages | 52 / 190 (27 %) | 39 / 216 (18 %) |
| island crashes | 26 | 15 |
| dist mean / p95 | 0.22 / 0.59 m | **0.06 / 0.23 m** |

- **Crashes, not the gap:** paired Δ crash Tick +31 [−25, +87]; 21 episodes crashed only with round 3, 12 only with B (p 0.16); 15 % is still three times the bar. Knowing the pose exactly doesn't stop the crashes, so their cause is in the recipe or the data.
- **Fork, not the gap** (by the letter; it sits at the edge of "partly"): wrong-passage rate × 0.65 [0.35, 1.11], not halved; `followed` better (23 vs 10 episodes, p 0.035) but not close to 90 %. The Fork gap is in how the WAM uses the Instruction, not in where it thinks it is.
- **What the pose does buy:** lane keeping. Distance to the Expert's line falls to about a third, and Pace passes. So reading the lateral offset and heading from Latents costs precision, but that imprecision is not what crashes the car or picks the wrong Branch.
- On `dev` the Fork gain looked larger (36 % → 9 % wrong); the `gate`'s smaller gain is the number that counts.
- Its own DAgger round added little over A on `dev` (crashes 18.3 → 16.7 %, Δ crash Tick +18 [−38, +76]); A's rollouts crashed 15 % (round 2's 24.6 %).

Consequences for the map: distillation from the Pose State Token WAM is dropped (the teacher doesn't drive), and so is "combining the winners" (the pose doesn't close either gap). Instruction following at the Fork graduates into its own ticket.

GPU time: rented $0.94 (A 0.55, B 0.39); Mac ≈ 5.8 h (two `dev`, one `gate`). Code: rollouts by a Pose State Token WAM in `wam.dagger` (fd86d4b); script [run.sh](../prototypes/04-pose-token/run.sh).
