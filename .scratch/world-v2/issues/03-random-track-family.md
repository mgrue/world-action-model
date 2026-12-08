# A random Track family with a Fork

Labels: wayfinder:grilling, wayfinder:prototype
Status: open
Assignee: mgrue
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
- From 02 ([research 02](../research/02-random-tracks-and-appearance.md), Deliverable 1): proposed generator "Fork-first tangent polygon with fillets": place the Fork's straight edge first (today's symmetric 3-arc Fork, bulge b ∈ [5.5, 7] m, chord long enough for ρ ≥ 4.5 m), close a star-shaped polygon on its inner side, round every corner with an arc, rotate and place in the frame. Exactly lines + arcs, Branches equally long. Checks: radii ≥ 4.5 m, road and kerb inside the frame, ≥ 8 m between road parts far apart along the Route, Island ≥ 5.4 m off-road, Route 60–140 m. Prototype: 1000 valid Tracks in 17 s (0.9 % acceptance), contact sheet in `prototypes/02-track-gen/`. Open for this ticket: variety is moderate (7 % of Tracks have a left-hand corner; median tightest corner 4.7 m, so slow driving), and the Fork-on-longest-edge approach accepted 0 of 2000 draws.
