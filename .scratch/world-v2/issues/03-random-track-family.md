# A random Track family with a Fork

Labels: wayfinder:grilling, wayfinder:prototype
Status: closed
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

### Resolution (2026-12-08)

Prototype [`family.py`](../prototypes/03-track-family/family.py) on research 02's generator. Numbers and contact sheets in [RESULTS.md](../prototypes/03-track-family/RESULTS.md).

**Decided (with the user):**
1. **Generator: Fork-first tangent polygon** (research 02, Deliverable 1). Place the Fork's straight edge first, close a star-shaped polygon on its interior side, round every corner with an arc, then rotate and place. Every Route is exactly lines + arcs. A randomised stadium was rejected: it keeps one layout, so the background would stay predictable.
2. **Fork: symmetric** (mirror-image 3-arc Branches, always equally long). b ~ U(5.5, 7) m (Island 5.4–8.4 m off-road); c ~ U(c_min(b), c_min(b) + 6) m, with c_min(b) the shortest chord keeping ρ ≥ 4.5 m. Asymmetric Forks were rejected: they break Station, laps and `any` fairness.
3. **Loop variety:** K ∈ 4–8 corners, fillet R ~ U(4.5, 12) m (floor 4.5 m, capped by the available tangent length), max corner deflection 120°.
4. **Road width fixed:** 2.5 m + 0.3 m kerb; crash rule unchanged (2.8 m). Width variety, if ever, comes as a held-out geometry Probe.
5. **Track checks:**
   - radii ≥ 4.5 m;
   - centreline in [3.5, 36.5]² (kerb ≥ 0.7 m inside the frame);
   - clearance ≥ 8 m between points > 12.6 m apart along a Route (keeps `locate` and lap counting safe);
   - Island ≥ 5.4 m;
   - Route length in [60, 140] m.

   Expert drivability is **not** a generator check: [The expert on random Tracks](05-expert-on-random-tracks.md) decides it.
6. **Identity:**
   - A **Track spec** (Fork pose, chord, bulge, primitive list from the Merge back to the Fork) fully defines a Track. `Track(spec)` builds both Routes.
   - A **Track seed** + generator version produce a spec (`generate(seed) → spec`).
   - Datasets and replays store the spec with seed and version as provenance; readers never regenerate.
   - `TrackParams` becomes one way to build a spec, so the v1 Track and `wide_fork` survive as named specs.
   - The render cache keys on the spec.
7. **Concave corners:** the sampler alone gives ≈ 7 % of Tracks with a concave corner (no knob got past 12 %). **Convex-only Tracks are kept with probability 0.2**, seeded by the Track seed, giving ≈ 25 %. The K and corner-radius distributions are recorded as measured facts, not targets.
8. **CONTEXT.md:** Track changed (one per episode, drawn from the family; the stadium is the **v1 Track**). New terms: Track family, Track spec, Track seed, held-out Track.

**From the code:** start rule, Station, laps, passages, Direction and `last_branch` only use `route()`, `locate`, `length_m`, `fork_station_m = 0` and `merge_station_m`, so they carry over unchanged to any generated Track. The generator keeps the infield right of clockwise travel, so "Station increasing clockwise" and "outer bulges outward" hold on every Track.

**Check met:**
- 1,000 Tracks at keep 1.0 and keep 0.3, 854 at keep 0.2 (stopped at the 500k-draw cap); all pass the checks.
- Contact sheets at 64 × 64.
- Acceptance 0.17 %, 89 ms per accepted Track at keep 0.2 (≈ 7 min for 4,800 Tracks).
- Measured at keep 0.2:
  - concave share 24.5 %;
  - K = 4 / 5 / 6 / 7 / 8 at 44 / 27 / 15 / 11 / 2.6 %;
  - tightest corner p50 4.64 m;
  - corner R p10 / p50 / p90 at 4.7 / 6.0 / 10.2 m;
  - Route length 90–106 m (p5–p95).
- A spec is ≈ 590 B of JSON and rebuilds the identical Track in 0.14 ms.
