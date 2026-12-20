# Instruction following at the Fork

Labels: wayfinder:prototype
Status: open
Assignee:
Blocked by:
Parent: ../MAP.md

## Question

Why does the WAM take the wrong Branch at the Fork, and which fix should be tried? Graduated from the fog by [A Pose State Token Run on sup16](04-a-pose-state-token-run-on-sup16.md): even with the exact pose, 18 % of scored `outer`/`inner` passages on the `gate` go wrong (DAgger round 3: 27 %; `any` none), and DAgger, whose labels give the instructed Branch on the Fork approach, didn't move it. So the gap is in how the WAM uses the Instruction, not in where it thinks it is.

Suspects, to be told apart with cheap diagnostics on the existing `gate` episodes and models (`runs/wam/20261216-2051-dagger-r3`, `runs/wam/20261220-1216-pose-r4`) before any training:

- **weak Instruction conditioning:** the action barely changes when the Instruction is swapped at a fixed Observation before the Fork;
- **a late commit:** the WAM picks a side only at the split, where the Fork references score the drift as wrong;
- **Frames that show the Fork too late:** the wrong choices cluster where the Fork comes into view only a few Ticks before the split;
- a bias by combination (on the `gate`, inner/ccw has 14 of B's 39 wrong passages, outer/ccw 11).

HITL: which fix to train (stronger Instruction conditioning, Instruction dropout or weighting near the Fork, a longer Frame stack, or RL's wrong-passage penalty in [RL fine-tuning on sup16](11-rl-fine-tuning-on-sup16.md)) is chosen with the user from the diagnostics.
