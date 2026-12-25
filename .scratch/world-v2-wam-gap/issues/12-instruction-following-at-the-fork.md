# Instruction following at the Fork

Labels: wayfinder:prototype
Status: closed
Assignee:
Blocked by:
Parent: ../MAP.md

## Question

Why does the WAM take the wrong Branch at the Fork, and which fix should be tried? Graduated from the fog by [A Pose State Token Run on sup16](04-a-pose-state-token-run-on-sup16.md): even with the exact pose, 18 % of scored `outer`/`inner` passages on the `gate` go wrong (DAgger round 3: 27 %; `any` none), and DAgger, whose labels give the instructed Branch on the Fork approach, didn't move it. So the gap is not in where the WAM thinks it is. It is in how the WAM uses the Instruction **on `sup16` Latents**: with the same recipe on `vae-v2` the problem is absent offline (below).

## Evidence: it depends on the Encoder (added 2026-12-25)

Offline `follow` on the same 256 `outer`/`inner` val Fork Windows (`metrics.json`; 50 % is chance):

| WAM | `sup16` | `vae-v2` |
|---|---|---|
| bigger network, 64k steps | 59.1 % | 95.8 % |
| + 3 DAgger rounds | 61.1 % | 96.1 % |
| + Pose State Token, round 4 | 74.3 % | not trained |

On the `gate`, `vae-v2` has 0 / 11 (64k) and 1 / 31 (round 3) wrong `outer`/`inner` passages. Those are few passages, from WAMs that mostly crash early, so the offline numbers carry the comparison.

**The information is in the `sup16` Latents.** A small head trained on frozen Latents of 20,000 train Fork Windows (three Frames, no Instruction) predicts the steer for both Branches. On the 512 val Windows:

| | `sup16` (2 seeds) | `vae-v2` (1 seed) |
|---|---|---|
| predicted steer nearer the right Branch's reference | 100 % | 99 % |
| steer RMSE | 0.16 | 0.31 |
| road map IoU | 0.93 | 0.95 |

So `sup16` is not blind to the Fork; the WAM fails to learn to use what is there. The head was supervised with both Branches' steer, while the WAM only ever sees one, so "present" doesn't mean "easy to learn". Why `sup16` is harder is open: it was trained on pose targets only, with no reconstruction.

**Guidance helps, but not enough.** `dagger-r3` on the 256 `outer`/`inner` val Fork Windows (2 samples, 4 Euler steps): `follow` 61.9 / 68.0 / 73.0 % at `cfg_action` 1 / 2 / 4. Not tested in the closed loop.

Scripts: [probe.py](../prototypes/12-fork/probe.py), [guidance.py](../prototypes/12-fork/guidance.py).

## Suspects

Suspects, to be told apart with cheap diagnostics on the existing `gate` episodes and models (`runs/wam/20261216-2051-dagger-r3`, `runs/wam/20261220-1216-pose-r4`) before any training:

- **weak Instruction conditioning on `sup16` Latents** (now the leading suspect: offline `follow` is near chance without the pose, and guidance raises it): the action barely changes when the Instruction is swapped at a fixed Observation before the Fork;
- **a late commit:** the WAM picks a side only at the split, where the Fork references score the drift as wrong;
- **Frames that show the Fork too late:** the wrong choices cluster where the Fork comes into view only a few Ticks before the split (unlikely: the camera shows the whole Track, and `vae-v2` follows on the same Frames);
- a bias by combination (on the `gate`, inner/ccw has 14 of B's 39 wrong passages, outer/ccw 11).

HITL: which fix to train (an Encoder that joins `sup16` and `vae-v2` channels, judged on offline `follow` before any closed loop; guidance at `cfg_action` 2–4; stronger Instruction conditioning, Instruction dropout or weighting near the Fork, a longer Frame stack, or RL's wrong-passage penalty in [RL fine-tuning on sup16](11-rl-fine-tuning-on-sup16.md)) is chosen with the user from the diagnostics.

## Resolution (2026-12-25)

**Not pursued**, decided with the user when the map was closed. It would only refine a WAM on `sup16`, a diagnostic that can never be promoted, and wouldn't change the map's answer. The diagnostics above stand (following depends on the Encoder: 95.8 % on `vae-v2`, 59.1 % on `sup16`); no fix was trained.
