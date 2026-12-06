# A random Track family with a Fork

Labels: wayfinder:grilling, wayfinder:prototype
Status: open
Assignee:
Blocked by: 02-research-random-tracks-and-appearance.md
Parent: ../MAP.md

## Question

What is a Track in world v2, and how is one generated from a seed?

- Approach: randomise today's `TrackParams` (stadium size, end radii, fork length and bulge, which straight carries the Fork, asymmetric Branches) vs a general generator of closed loops of lines + arcs with a Fork inserted. The first keeps every Step 1 definition; the second gives far more variety.
- Constraints: fits 40 m × 40 m with a margin; minimum radius vs the lateral-accel limit (R 3.9 m is the turning limit); road half-width fixed or varied; no self-intersection or near-touching road segments; Island wide enough that the gap between Branches is off-road; Branch lengths similar enough that `any` stays a fair choice.
- Station, laps, passages, Direction, `last_branch` and the start rule on any generated Track; how a Track is identified and stored (seed, or its parameters).
- CONTEXT.md: Track becomes a family; new terms (Track seed, Track family, held-out Track).

Check: a generator prototype that draws ≥ 1000 Tracks from seeds, all passing the constraint checks, with a contact sheet of rendered Tracks at 64 × 64, the rejection rate and generation time per Track.

## Comments
