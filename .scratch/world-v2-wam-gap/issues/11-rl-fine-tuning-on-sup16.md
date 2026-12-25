# RL fine-tuning on sup16

Labels: wayfinder:grilling
Status: closed
Assignee:
Blocked by:
Parent: ../MAP.md

## Question

How should the best `sup16` WAM (`runs/wam/20261216-2051-dagger-r3`, DAgger round 3) be fine-tuned by reinforcement learning, so it learns from the consequences of its own steering instead of from more Expert labels? Graduated from the fog by [DAgger on sup16](09-dagger-on-sup16.md): DAgger helped but didn't pass the `gate` (crashes 22.5 %, Pace 0.773, followed 72.5 %), and the correction reflex stays well short of the Expert's (−0.23 vs −0.51).

To decide:
- **The reward:** progress along the route, a crash penalty, and whether the Instruction enters it (a wrong-passage penalty), since following is now the largest gap.
- **The method** for a flow-matching Action Chunk policy: policy gradient through the sampler (e.g. treating the denoising steps as a chain of Gaussian actions), or reward-weighted / advantage-filtered regression on its own rollouts (no gradient through the sampler), and how the video loss is kept.
- **Compute:** simulator rollouts on the rented GPU (`wam.dagger`'s parallel rollouts) against the $20 budget; closed loops on the Mac.
- **Status:** whether a reward-trained WAM counts as label-free for promotion (it would be on `vae-v2`, not here).

HITL: grilled with the user; the answer is a design like DAgger's, then a prototype ticket.

## Check

- A design agreed with the user, with the budget estimate and the `dev` / `gate` comparison it will be judged by (next to DAgger round 3).

## Resolution (2026-12-25)

**Not pursued**, decided with the user when the map was closed. It would only refine a WAM on `sup16`, a diagnostic that can never be promoted, and wouldn't change the map's answer. No design was grilled and nothing was trained.
