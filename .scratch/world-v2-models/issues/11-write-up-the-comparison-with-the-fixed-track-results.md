# Write up the comparison with the fixed-Track results

Labels: wayfinder:task
Status: open
Assignee:
Blocked by: 10-a-wam-on-the-pose-supervised-encoder.md
Parent: ../MAP.md

## Question

Write the comparison of world v2 with the fixed-Track results (`vae-v1`, `wam-v1`: Step 4, Step 7, Step 9) in `RESULTS.md` here and in PLAN.md (Part 4). This is the last item on the destination's done list.

HITL: the agent drafts and the user reviews the conclusions and the PLAN.md wording.

Inputs (all closed tickets; no new runs):

- Encoder: `vae-v1` vs `vae-v2` (carcheck, readout versions 1 and 2, `test` verdicts), the plateau of nine label-free recipes, and the `sup16` ceiling ([An Encoder that keeps the nose](05-an-encoder-that-keeps-the-nose.md), [Promote vae-v2 with its test verdict](07-promote-vae-v2-with-its-test-verdict.md)).
- WAM offline: `wam-v1` vs `wam-v2` vs the WAM on `sup16` (§9 gates, action loss) ([wam-v2 on vae-v2](08-wam-v2-on-vae-v2.md), [A WAM on the pose-supervised Encoder](10-a-wam-on-the-pose-supervised-encoder.md)).
- Closed loop: `wam-v1` on the v1 sets (Step 9) vs `wam-v2`, the WAM on `sup16`, `wam-v1` and zero-steer on the v2 `gate` set ([Closed loop for wam-v2](09-closed-loop-for-wam-v2.md)).
- The two confounds to state plainly: `wam-v1` had a privileged State Token, and world v2 changes the Tracks and the Looks at once.

## Check

- `RESULTS.md` in this folder: the destination's question, the answer with numbers, what changed from the fixed Track and why, and the open question (WAM recipe vs the missing State), linked to the side-track [World v2 WAM gap: recipe or State](../../world-v2-wam-gap/MAP.md), each claim linked to its ticket. Decided with the user on 2026-12-15: write it now, without waiting for the side-track; the side-track adds its own PLAN.md paragraph later.
- A PLAN.md Part 4 section that summarises it and links to it.
- The user has reviewed both.
