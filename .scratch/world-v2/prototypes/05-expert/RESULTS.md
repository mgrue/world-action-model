# Ticket 05 results: the expert on random Tracks

Prototype: `run.py` (the unchanged Step 2 `Expert`, `CarEnv` and `score_episode` on ticket 03's Track specs, through a
`GenTrack` adapter), `starts.py` (worst-case start sweep). Numbers in `out/summary.json`; bulky per-episode rows deleted
and regenerable with the commands below. Track specs: `../03-track-family/out/specs_n1000_spread0.35_keep0.2.jsonl`
(854 Tracks, the decided family).

    S=.scratch/world-v2/prototypes/03-track-family/out/specs_n1000_spread0.35_keep0.2.jsonl
    uv run python .scratch/world-v2/prototypes/05-expert/run.py $S --seeds 6 --checked --tag checked_noisy
    uv run python .scratch/world-v2/prototypes/05-expert/run.py --v1 --seeds 1000 --checked [--clean] --tag checked_v1_noisy
    uv run python .scratch/world-v2/prototypes/05-expert/starts.py $S --tag sweep_family      # ~65 min on 8 cores

All runs: 3 Instructions × 2 Directions, Step 2/3 recording rule (`start_spec`), 900-tick (60 s) episodes.

## 1. The unchanged expert drives every generated Track

| run | episodes | crashes | wrong-branch passages | laps / ep |
|---|---|---|---|---|
| clean, 854 Tracks × 1 seed | 5,124 | 0 | 0 / 17,315 | 3.01 |
| bursts on, 854 Tracks × 3 seeds, raw starts | 15,372 | **48** | 0 / 53,307 | 3.00 |
| bursts on, 854 Tracks × 6 seeds, **recoverable starts** | 30,744 | **0** | **0 / 103,186** | 3.01 |
| v1 Track, bursts on, 1000 seeds, recoverable starts | 6,000 | 0 | 0 / 22,454 | 4.00 |
| v1 Track, clean, 1000 seeds, recoverable starts | 6,000 | 0 | 0 / 22,465 | 4.00 |

No safety switches and no wrong-way ticks in any run. No expert change: tighter corners (R ≥ 4.5 m vs v1's 4.875 m),
concave S-bends, 4–8 corners and the varied Fork geometry are all handled by the generic line + arc law and the
curvature speed profile. No Track needs rejecting.

## 2. The 48 crashes were unrecoverable start poses, not driving

All 48 were episode seed 0, `cw`, crashing at **tick 2** (before any burst: 2 s grace), identical across Instructions,
on 16 Tracks with a tightest corner R 4.50–4.52 m. Seed 0's start draw is lateral −0.92 m, heading −9.7°, 4.9 m/s:
near the outward corner of the start box (±1 m, ±10°, 0–6 m/s); on those 16 Tracks its Station falls on a
minimum-radius corner.

Worst-case sweep (`starts.py`): every arc with R < 6 m, a Station every 0.5 m, lateral ±1 m × heading ±10° at 6 m/s,
both Directions, clean expert for 30 ticks. (Starts already a Crash, which `env.reset` redraws anyway, are skipped.)

| start, on an arc with R < 6 m | family (854 Tracks) | v1 (Fork arcs, R 4.875 m) |
|---|---|---|
| 1 m inside, either heading | 58 / 438,924 | 0 / 360 |
| 1 m outside, heading in | 9.3 % (6,456 / 69,065) | 11 % (8 / 73) |
| 1 m outside, heading out | 26 % (18,072 / 69,065) | 33 % (24 / 73) |

- Same per-arc rate on v1: a hole in the start box, not in the family. The family just has more tight arc length.
- Rate by radius: 5.6 % (R 4.5) → 4.4 % → 2.6 % → 1.8 % (R 6). Raising the minimum radius would thin it, not remove it.
- Every crash by tick 14 (< 1 s). A reset margin on the start's corner reach doesn't separate them (crashing starts
  begin with reach 1.7–2.8 m).
- On random draws it is rare: 102,480 short episodes from random starts (seeds 1000–1019) had 0 crashes. Seed 0 is a
  fluke draw.
- `toycar.dataset` raises on any expert crash, so with a fresh Track per episode one such start would abort a v2 build.

## 3. Decided: recoverable starts

A start is kept if the Expert's existing feasibility rollout (`Expert._feasible`: clean law, 3 s, no Crash, within
`WRONG_BRANCH_M` of the Route) succeeds on **at least one** Route; otherwise it is redrawn from the same seeded stream
(as `env.reset` already does for starts that are a Crash). Independent of the Instruction, no new constants. Used by
the dataset recorder **and** closed-loop evaluation, so no model is scored on an unwinnable start.

- Redraws: exactly the 16 seed-0 starts (48 episodes) of 30,744 on the family; **0 of 12,000 on v1** (seeds 0–999),
  so `step3-v1` is reproduced unchanged under the rule.
- First attempt (rejected): a 2 s rollout along the *nearest* Route. It redrew 0.6 % of v1 starts falsely: at the Fork
  and Merge ends the nearest Route is often the other Branch, diverging from the car's heading. Reusing the feasibility
  rollout on both Routes fixes this.
- After the start, any expert crash while recording stays a hard error, so the dataset build itself certifies each
  Track as drivable. The generator keeps only geometric checks (ticket 03).

## 4. Speed and laps

| | family (clean, 5,124 eps) | v1 |
|---|---|---|
| mean speed p5 / p50 / p95 (m/s) | 5.60 / 5.87 / 6.12 (per Track 5.3–6.4) | 6.05 |
| lap time p5 / p50 / p95 (s) | 15.5 / 16.8 / 17.9 | 14.6 |
| Passages per 60 s | 3.38 | 3.99 |
| Passages per 300-tick (20 s) episode ≈ | 1.1 | 1.3 |

Corners are planned at √(5R) ≈ 4.7–7.7 m/s; speeds sit close to v1's. Fewer Passages per episode (longer Routes,
p50 99 m vs 88 m) means fewer branch-commitment examples per recorded episode: an input for the dataset ticket.
