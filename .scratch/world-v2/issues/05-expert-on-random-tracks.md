# The expert on random Tracks

Labels: wayfinder:prototype
Status: closed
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

### Resolution (2026-12-09)

Prototype [`run.py`](../prototypes/05-expert/run.py) (the unchanged Step 2 Expert, `CarEnv` and scoring on ticket 03's Track specs) and [`starts.py`](../prototypes/05-expert/starts.py) (worst-case start sweep). Numbers in [RESULTS.md](../prototypes/05-expert/RESULTS.md).

**Found:**
- The Step 2 expert drives every generated Track unchanged. Clean, on 854 Tracks: 0 crashes and 0 wrong-branch passages. There are no safety switches and no wrong-way ticks. Tighter corners, concave S-bends and the varied Fork are all handled by the generic line + arc law and the speed profile. **No expert change, and no Track rejection.** The generator keeps only its geometric checks.
- With bursts on and raw starts there were 48 crashes in 15,372 episodes. All of them were one start draw (seed 0, near the outward corner of the start box) on 16 Tracks with R ≈ 4.5 m, crashing at tick 2, before any burst.
- The worst-case sweep confirms that the start box (±1 m, ±10°, 0–6 m/s) contains unrecoverable starts: 1 m toward the outside of a tight corner, 9–26 % of such extreme starts on arcs with R < 6 m. **v1 has them at the same rate on its Fork arcs**; Step 2 just never drew one. A reset margin doesn't separate them, and raising the minimum R only thins them (1.8 % at R 6 m).
- Speed: mean 5.9 m/s (5.3–6.4 per Track) against 6.05 m/s on v1. Lap time p50 16.8 s against 14.6 s. About 1.1 Fork Passages per 20 s episode against 1.3.

**Decided (with the user):**
1. **Recoverable starts.** A start is kept if the Expert's existing feasibility rollout (clean law, 3 s, no Crash, within 2.5 m of the Route) succeeds on at least one Route. Otherwise it is redrawn from the same seeded stream. The rule is independent of the Instruction and adds no new constants. Both the dataset recorder and closed-loop evaluation use it. The env, the Expert and its validation are unchanged.
2. **After the start, any expert crash while recording stays a hard error.** This way the dataset build certifies every Track it records as drivable. There is no drivability filter in the generator.

A first version of the rule, a 2 s rollout along the *nearest* Route, was rejected. It falsely redrew 0.6 % of v1 starts at the Fork and Merge ends, where the nearest Route is the other Branch.

**Check met:**
- With recoverable starts, 30,744 noisy episodes on 854 Tracks (× 6 seeds × 6 combinations) gave 0 crashes and 0 wrong-branch passages out of 103,186. Only the 48 bad seed-0 episodes were redrawn.
- Re-validated on v1 (seeds 0–999, noisy and clean, 12,000 episodes): 0 crashes, 0 wrong-branch passages and 0 redraws. `step3-v1` is therefore reproduced unchanged under the rule.
- There are no expert changes to list.
- CONTEXT.md gains **Recoverable start**.
