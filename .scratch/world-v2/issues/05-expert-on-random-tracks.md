# The expert on random Tracks

Labels: wayfinder:prototype
Status: open
Assignee: mgrue
Blocked by: 03-random-track-family.md
Parent: ../MAP.md

## Question

Does the Step 2 expert drive every generated Track reliably, and what has to change if not?

- Run the expert (all Instructions, both Directions, demonstration noise on) on many generated Tracks; record crashes, wrong-branch passages, laps and speed.
- Likely pressure points: speed profile on tighter or varied radii, the 3 s feasibility rollout for the start branch, the 20° start-branch rule, fork geometry it never saw.
- Policy for failures: fix the expert, or reject Tracks the expert can't drive (and how that biases the Track family).

Check: crash and wrong-branch rates over ≥ 1000 Tracks × several episodes (target: Step 2's 0 crashes / 0 wrong-branch), with any expert changes listed and re-validated on the v1 Track.

## Comments
- From 02 ([research 02](../research/02-random-tracks-and-appearance.md)): with the proposed generator the median tightest corner is ≈ 4.7 m, so the expert plans ≈ 4.7 m/s there; check speeds and lap times across the family, not just crashes.
- From [03](03-random-track-family.md) (decided): generator and specs in [`prototypes/03-track-family/`](../prototypes/03-track-family/) (`family.py`, `out/specs_*.jsonl`, `Track spec → Routes` via `build`). Tightest corner p50 4.64 m (planned ≈ 4.8 m/s, like v1's 4.875 m Fork arcs); K 4–8; ≈ 25 % of Tracks with a concave corner (S-bends v1 never had outside the Fork). Drivability was kept out of the generator's checks: this ticket decides whether to reject undrivable Tracks.
