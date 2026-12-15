# The winner on vae-v2

Labels: wayfinder:prototype
Status: open
Assignee:
Blocked by: 05-the-screen-winner-at-full-length.md
Parent: ../MAP.md

## Question

Does the recipe that helped on `sup16` help the real, label-free Encoder? Train the winner's recipe on `checkpoints/vae-v2` at the length [The Screen winner at full length](05-the-screen-winner-at-full-length.md) used, and run the `gate` set. Compare with `wam-v2` (100 % crashes, median 1.7 s, steer vs lateral 0.02).

HITL. Budget ≈ 5–9 GPU-hours. If it passes the `gate`, it may be promoted under a new name with the user (a label-free WAM).

## Check

- §9 offline gates and the `gate` verdict next to `wam-v2` and the `sup16` winner.
- A reading: the share of the `sup16` improvement that carries to `vae-v2`.
- GPU time used.
