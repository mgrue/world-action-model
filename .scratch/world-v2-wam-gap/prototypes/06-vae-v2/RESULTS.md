# The winner on vae-v2: results (2026-12-22)

The `sup16` winner's recipe on the label-free Encoder `vae-v2`: round 0 = the bigger network (d=384, depth 12) from scratch, 64k steps on Dataset v2; then 3 DAgger rounds (240 rollouts by the current WAM, Expert labels, fine-tune 16k steps at lr 1e-4, 25 % DAgger Windows). Queue [run.sh](run.sh); logs `runs/vae-v2-winner-20261222-*.log` (round 0, the failed round 1 try) and `runs/vae-v2-winner.log` (rounds 2–3; round 1 fetched by hand).

Runs: `runs/wam/20261221-2148-vae-big-64k` (r0), `20261222-0029-vae-dagger-r1`, `20261222-0153-vae-dagger-r2`, `20261222-0235-vae-dagger-r3`. Stores `data/dagger-vae-v2/round-{1,2,3}`.

## Gate (120 episodes)

| `gate` | `wam-v2` | **vae-v2 r0** (64k) | **vae-v2 r3** | `sup16` r0 (64k) | `sup16` r3 |
|---|---|---|---|---|---|
| crashes | 100 % | 99.2 % | **95.8 %** [90.6, 98.2] | 77.5 % | 22.5 % |
| median crash Tick | ≈ 25 (1.7 s) | 82 | 112 (7.5 s) | 256 | 900 |
| Pace | | 0.131 | 0.209 | 0.395 | 0.773 |
| followed | | 100 % | 97.5 % | 88.3 % | 72.5 % |
| wrong / scored passages | | 0 / 22 | 1 / 46 | 17 | 52 / 313 |
| island crashes | | 53 | 67 | 51 | 26 |
| dist mean / p95 | | 0.50 / 1.13 m | 0.47 / 1.09 m | | 0.22 / 0.59 m |
| steer RMSE vs shadow Expert | | 0.629 | 0.588 | | 0.438 |
| steer~lateral (Expert −0.50…−0.55) | 0.02 | −0.06 | −0.02 | −0.17 | −0.23 |
| verdict | FAIL | FAIL | FAIL | FAIL | FAIL |

Paired Δ crash Tick r3 vs r0 (same 120 seeds, 10,000 resamples): **+73.8 [+30.2, +119.1]**.

Gate runs: `runs/drive/20261222-0011-20261221-2148-vae-big-64k`, `runs/drive/20261222-0422-20261222-0235-vae-dagger-r3`.

## Dev (60 episodes) per round

| round | crashes | median crash Tick | Pace | DAgger Windows (rollout crashes, median crash Tick) | paired Δ crash Tick vs previous |
|---|---|---|---|---|---|
| 0 | 100 % | 78.5 | 0.152 | | |
| 1 | 96.7 % | 130.5 | 0.207 | 28,041 (99.6 %, 71) | +51.5 [+0.9, +106.0] |
| 2 | 98.3 % | 125.0 | 0.203 | 34,534 (98.3 %, 88) | −3.9 [−63.5, +58.5] |
| 3 | 95.0 % | 108.5 | 0.215 | 38,314 (98.3 %, 106) | +8.8 [−37.7, +61.9] |

(`sup16` rounds 1–3 collected 76k / 144k / 171k Windows: its rollouts lasted longer.)

## Crash modes, r3 gate

78 % of crashes on curves, 65 % of those outward; |lateral| at crash p50 1.02 m; crash Tick p10/50/90 29 / 112 / 445. Steer sign agrees with the shadow Expert 69 % of the time (|e| > 0.1). The WAM steers roughly like the Expert (corr 0.47) but **not with the lateral offset** (−0.02, Expert −0.50): no correction reflex at all.

## Reading

- Carried share of the `sup16` improvement in `gate` crashes: round 0 0.8 of 20.8 points (**4 %**), round 3 4.2 of 75.8 points (**6 %**). The recipe barely carries.
- What carries is small but real: survival 82 → 112 Ticks (CI excludes 0), Pace 0.13 → 0.21; gains only in DAgger round 1.
- DAgger is starved: rollouts crash in ≈ 5–7 s, so each round gives a third to a fifth of `sup16`'s recovery Windows, all from the first seconds of an episode.
- The steer doesn't respond to the lateral offset (−0.02), unlike `sup16` (−0.23) and the Expert (−0.50). Consistent with the readout: `vae-v2` gives lateral p95 2–3 m and a 79–91 % nose, so the WAM can't see where it is on the road. For the label-free WAM the gap is the Encoder, not the recipe.

## GPU time

Mac ≈ 2.2 h (dev r0 13 min, gate r0 25, dev r1–r3 18 + 17 + 17, gate r3 39). Rented $2.08 (r0 $0.40, r1 $0.43 broken host + $0.49 + $0.24 left running after a fetch-path bug, r2 $0.04 broken host + $0.24, r3 $0.22, stopped start $0.02); rented total $5.83 of $20.
