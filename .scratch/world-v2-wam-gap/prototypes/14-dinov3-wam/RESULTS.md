# A WAM on DINOv3: results (2026-12-25)

`dino-big-64k`: the recipe of `vae-big-64k` (d=384, depth 12, 64k steps on Dataset v2, seed 0, no DAgger) with only the Encoder changed to frozen DINOv3 ViT-S/16. Queue [run.sh](run.sh); logs `runs/dino-wam.log`, `runs/dino-dev.log`.

Run `runs/wam/20261225-1115-dino-big-64k`; closed loop `runs/drive/20261225-1341-dino-big-64k-dev`.

## Step 1, offline: pass

| 64k steps, no DAgger | **DINOv3** | `vae-v2` | `sup16` | rule |
|---|---|---|---|---|
| steer RMSE, k ≤ 4 | **0.289** | 0.300 | 0.231 | < 0.300 |
| steer RMSE, all k | 0.264 | 0.284 | 0.269 | |
| EMA val action loss | 0.275 | 0.346 | 0.231 | |
| train action loss (mean of the last 20 log rows) | 0.200 | 0.262 | 0.180 | |
| `follow` | **98.9 %** | 95.8 % | 59.1 % | ≥ 90 % |

The k ≤ 4 pass is narrow (4 % better than `vae-v2`, one training seed). The trainer's own stricter gates (steer and throttle RMSE < 0.15) FAIL, as for the other WAMs here.

## Step 2, `dev` (60 episodes): stop

| `dev` | **DINOv3** | `vae-v2` |
|---|---|---|
| crashes | **100 %** [94, 100] | 100 % |
| crash Tick, median / mean | 105 / 141.6 | 78.5 / 138.9 |
| Pace | 0.153 | 0.152 |
| dist mean / p95 | 0.51 / 1.17 m | 0.48 / 1.12 m |
| steer RMSE vs shadow Expert | 0.622 | 0.610 |
| steer~lateral (Expert ≈ −0.5) | 0.07 | −0.14 |
| wrong / scored passages (`outer`, `inner`) | 0 / 10 | 0 / 12 |
| island crashes | 20 | 25 |
| ms per replan | 117 | 90 |

Paired Δ crash Tick against `vae-big-64k` (same 60 seeds, 10,000 resamples): **+2.7 [−47.6, +52.3]**. The CI contains 0, so by the rule there is no `gate` run.

steer~lateral is the per-episode median from `steer_bias.py` with the episode count taken from the Run; it gives the published −0.06 on the `vae-big-64k` `gate` Run.

## Limits

- One training seed. The CI is about ± 50 Ticks (3.3 s) wide, so a small gain or loss isn't ruled out; a gain on the scale of `sup16` (81.7 % `dev` crashes, median crash Tick 213) is not what we see.
- No DAgger, so this says nothing direct about DINOv3 with recovery data.

## Cost

Rented $0.61 (1.79 h, of $1.15 approved); rented total $6.44 of $20. Mac ≈ 0.3 h (`dev`).
