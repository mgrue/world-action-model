# DAgger on sup16: results

Runs: `runs/wam/20261216-1604-dagger-r1`, `20261216-1818-dagger-r2`, `20261216-2051-dagger-r3` (each fine-tuned from the previous, 16k steps, lr 1e-4, 25 % DAgger Windows); stores `data/dagger-sup16/round-{1,2,3}` (76,188 / 144,153 / 170,675 Windows). Log: `runs/dagger-sup16.log`.

`dev` Runs: `runs/drive/20261216-1308-20261216-1040-full-big-64k-dev` (round 0), `20261216-1732-dagger-r1-dev`, `20261216-1945-dagger-r2-dev`, `20261216-2218-dagger-r3-dev`.

| point | n | crash | median crash Tick | Pace | Frac. laps | steer~lateral | steer~Expert | sign agree | ms/replan |
|---|---|---|---|---|---|---|---|---|---|
| round 0 (64k) | 60 | 81.7 % | 213 | 0.316 | 1.13 | −0.13 | 0.65 | 0.77 | 90.6 |
| round 1 | 60 | 31.7 % | 900 | 0.681 | 2.43 | −0.25 | 0.75 | 0.82 | 98.8 |
| round 2 | 60 | 13.3 % | 900 | 0.642 | 2.30 | −0.08 | 0.70 | 0.80 | 93.2 |
| round 3 | 60 | 16.7 % | 900 | 0.671 | 2.41 | −0.13 | 0.77 | 0.81 | 89.5 |

Paired Δ crash Tick (10,000 resamples): r1 vs r0 +370.05 [+283.33, +456.87]; r2 vs r0 +495.27 [+406.48, +578.48]; r2 vs r1 +125.22 [+62.80, +193.82]; r3 vs r0 +464.27 [+376.80, +548.97]; r3 vs r2 −31.00 [−76.68, +7.05], P(>0) 0.064.

Per combination, round 3: wrong passages outer/cw 9, outer/ccw 2, inner/cw 15, inner/ccw 13, any 0; followed 40 / 80 / 40 / 50 / 80 / 90 %.

## Gate, round 3 (2026-12-18)

`runs/drive/20261218-0729-20261216-2051-dagger-r3`: **FAIL**. Crashes 22.5 % [15.9, 30.8], Pace 0.773, followed 72.5 % [63.9, 79.7], balance 52.0 % (PASS); median crash Tick 900, 2.75 fractional laps, 52 wrong passages (outer/cw 14, outer/ccw 13, inner/cw 7, inner/ccw 18, any 0), 26 island crashes, dist 0.22 / 0.59 m, steer~lateral −0.23, steer~Expert 0.80, sign agree 0.86; 11,201 s.
Round 0 gate (`runs/drive/20261216-1339-20261216-1040-full-big-64k`): crashes 77.5 %, median 256, Pace 0.395, followed 88.3 %, 17 wrong passages, 51 island crashes. Paired Δ crash Tick +388.40 [+320.97, +455.29].
