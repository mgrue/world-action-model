# Research: procedural tracks with a fork, and appearance randomisation

Labels: wayfinder:research
Status: closed
Assignee: mgrue
Blocked by:
Parent: ../MAP.md

## Question

What do existing simulators and papers do that world v2 can borrow?

- Procedural closed-track generation: CarRacing's generator (random checkpoints → smoothed loop), Donkey / AWS DeepRacer / TORCS track sets, spline- or primitive-based generators. Which ones give guaranteed minimum radii, no self-intersection and a constant road width.
- Generating a **fork with an Island**: two Branches between a Fork and a Merge, both drivable, Island wide enough to be off-road. Any precedent, or how to build it on top of a loop generator.
- Domain randomisation for perception (Tobin et al. 2017 and follow-ups): which variations matter (colour, texture, distractors, object shape), how wide the ranges must be, held-out appearance for testing generalisation.
- Generalisation to unseen tracks in learned driving and world models: how many training tracks it takes, and how results are reported (train vs held-out tracks).
- Inferring vehicle state from images without privileged State: frame stacking vs recurrence, what is typically given as proprioception (last action, wheel speed, IMU).

Check: a findings file `research/02-random-tracks-and-appearance.md` with sources, a recommended generator approach for [A random Track family with a Fork](03-random-track-family.md), recommended appearance ranges for [Car and scene appearance](04-car-and-scene-appearance.md), and a number-of-Tracks estimate for [Dataset v2](08-dataset-v2.md).

## Comments
- Resolved 2026-12-07: findings in [research 02](../research/02-random-tracks-and-appearance.md) (23 sources, each claim marked sourced / proposal / measured). Recommendations passed to 03, 04, 05, 06 and 08 as comments. No precedent exists for a fork with an Island; the generator is our own construction.
