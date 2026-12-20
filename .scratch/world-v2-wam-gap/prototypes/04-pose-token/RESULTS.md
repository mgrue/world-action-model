# A Pose State Token Run on sup16: results (2026-12-20)

Script: [run.sh](run.sh), log `runs/pose-sup16.log`. Both models are privileged Drivers (they get the true pose) and are never promoted.

- **A** `runs/wam/20261220-1016-pose-64k`: the bigger network (d=384, depth 12) with the Pose State Token, from scratch, 64k steps, Dataset v2 plus DAgger rounds 1–3 at 25 % per batch. Rented 4090, 87 min.
- **B** `runs/wam/20261220-1216-pose-r4`: A plus one DAgger round of its own (round 4: 240 rollouts by A, 15.0 % crashed, median crash Tick 900, 194,180 Windows, `data/dagger-sup16-pose/round-4`), fine-tuned 16k steps on rounds 1–4. Rented 4090, 1.1 h.

## dev (60)

| | 64k (no pose) | DAgger round 3 | Pose A | Pose B |
|---|---|---|---|---|
| crashes | 81.7 % | 16.7 % | 18.3 % | 16.7 % |
| Pace | | 0.671 | 0.859 | 0.883 |
| followed | | 63.3 % | 83.3 % | 83.3 % |
| wrong / scored `outer`·`inner` passages | | 39 / 109 (36 %) | 10 | 11 / 121 (9 %) |
| island crashes | | 7 | 7 | 6 |
| dist mean / p95 | | 0.20 / 0.53 m | 0.07 / 0.25 m | 0.06 / 0.22 m |

Paired Δ crash Tick against round 3: A −7 [−90, +80], B +12 [−59, +84]; B against A +18 [−38, +76].

## gate (120): B against round 3 on the same episodes

`runs/drive/20261220-1508-20261220-1216-pose-r4`, verdict FAIL (privileged), wall time 12,029 s.

| | round 3 | **Pose B** |
|---|---|---|
| crashes | 22.5 % [15.9, 30.8] | **15.0 %** [9.7, 22.5] |
| Pace | 0.773 | **0.894** PASS |
| followed | 72.5 % | **83.3 %** [75.7, 88.9] |
| balance | 52.0 % | 60.3 % PASS |
| wrong / scored `outer`·`inner` passages | 52 / 190 (27.4 %) | **39 / 216 (18.1 %)** |
| island crashes | 26 | 15 |
| dist mean / p95 | 0.22 / 0.59 m | **0.06 / 0.23 m** |

Per combination (B): inner/ccw is the weak one (35 % crashes, 7 of the 15 island crashes, 14 wrong passages); outer/ccw 11 wrong passages with 5 % crashes.

Paired, same 120 episodes:
- crash Tick Δ +31 [−25, +87], P(>0) 0.86;
- crashed only with round 3: 21, only with B: 12 (McNemar p 0.16);
- followed only with B: 23, only with round 3: 10 (McNemar p 0.035);
- wrong-passage rate B / round 3: 0.65 [0.35, 1.11] (episode bootstrap), Δ −9.3 pp [−21.2, +2.4].

## Against the reading fixed in advance

| gap | clearly better? | close? | reading by the rule |
|---|---|---|---|
| crashes | no: Δ crash Tick CI includes 0 | no: 15.0 % > 10 % | **not the gap** |
| Fork | not by the rule: wrong rate × 0.65, not halved (CI up to 1.11); `followed` better (p 0.035) | no: 83.3 % < 90 % | **not the gap** by the letter; between "not the gap" and "partly" |

On `dev` the Fork looked much stronger (wrong rate 36 % → 9 %). The `gate`, with twice the episodes, shows a smaller gain; nothing was picked on `dev` here, so the difference is noise in the 60 `dev` episodes.

## GPU time

Rented $0.94 (A 0.55, B 0.39); total $3.75 of $20. Mac ≈ 5.8 h (A `dev` 1.2, B `dev` 1.3, `gate` 3.3).
