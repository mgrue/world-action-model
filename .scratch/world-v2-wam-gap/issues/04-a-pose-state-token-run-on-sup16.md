# A Pose State Token Run on sup16

Labels: wayfinder:prototype
Status: open
Assignee: mgrue
Blocked by: 02-a-pose-state-token-switch.md, 03-recipe-screens-on-sup16.md
Parent: ../MAP.md

## Question

Does the unchanged Step 7 recipe drive when it gets the exact pose? Train the WAM on `sup16` with the Pose State Token switch on: first an 8k Screen, ranked against the baseline Screen of [Recipe Screens on sup16](03-recipe-screens-on-sup16.md) on `dev`, then the full 32k-step Run and its `gate` set closed loop (a privileged Driver).

HITL: the reading is agreed with the user. Budget ≈ 6 GPU-hours.

## Check

- The Screen row next to the four recipe Screens, and the full Run's §9 offline gates and `gate` verdict next to the `sup16` baseline (98.3 % crashes, median 8.5 s, steer vs lateral −0.15).
- A reading:
  - **passes or comes close:** the recipe can drive from an exact pose, and the gap is reading the pose from Latents precisely or quickly enough;
  - **fails like the baseline:** the recipe or the data is the cause, whatever the input; [DAgger on sup16](09-dagger-on-sup16.md), next, tests the data.
- GPU time used.
