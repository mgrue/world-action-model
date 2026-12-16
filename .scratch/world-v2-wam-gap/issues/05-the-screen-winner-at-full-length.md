# The Screen winner at full length

Labels: wayfinder:prototype
Status: closed
Assignee: mgrue
Blocked by: 03-recipe-screens-on-sup16.md
Parent: ../MAP.md

## Question

Does the winning recipe from [Recipe Screens on sup16](03-recipe-screens-on-sup16.md), trained long enough, pass the v2 `gate` on `sup16`? Train it for **64k steps** (the baseline loss was still falling at 32k), with the map's Scheme, and run the `gate` set.

**The winner** ([Recipe Screens on sup16](03-recipe-screens-on-sup16.md), agreed with the user 2026-12-15): the bigger network, `--set d=384 --set depth=12` (26.1 M params). It trains at ≈ 38 Windows/s on the M1 Pro, half the baseline's speed: **32k steps ≈ 7.5 h, 64k ≈ 15 h** (plus ≈ 30 min eval), so 64k on the Mac exceeds the budget guess below. To decide with the user: 32k on the Mac (one night, compared with the 32k baseline at equal steps), 64k over two nights, or 64k on a rented CUDA GPU after [Parallel rendering and a CUDA device](10-parallel-rendering-and-a-cuda-device.md).

HITL: step count and stopping are decided with the user if the budget is tight. Budget ≈ 8–9 GPU-hours. If no Screen beats the baseline, the user decides whether to run the baseline at 64k instead or skip this ticket.

**Plan** (agreed with the user, 2026-12-16): **both 32k and 64k steps** on the rented RTX 4090 (`--latent-cache --device cuda`, ≈ 40 + 80 min, ≈ $0.80 of the $20 rented budget; queue [`rented.sh`](../prototypes/05-winner-full-length/rented.sh)), then the checkpoints copied to the Mac for `dev` and `gate` there. 32k compares with the 32k baseline at equal steps; 64k answers whether the longer schedule helps.

## Check

- The loss curve next to the 32k baseline, the §9 offline gates, and the `gate` verdict with the crash modes.
- A reading: how much of the baseline's gap the recipe closes.
- GPU time used.

## Comments

### Resolution (2026-12-16)

**No, it doesn't pass the `gate`, but it is by far the best WAM on `sup16` so far, and the longer schedule is what paid.** Both Runs trained on a rented RTX 4090 (47 and 82 min), closed loops on the Mac. [Results](../prototypes/05-winner-full-length/RESULTS.md).

| `gate` (120) | 32k baseline | 32k bigger | **64k bigger** |
|---|---|---|---|
| crashes | 98.3 % | 94.2 % | **77.5 %** |
| success | 1.7 % | 5.8 % | **18.3 %** |
| median crash Tick | 127 | 156 | **256** |
| steer~lateral (Expert −0.51) | −0.15 | −0.15 | −0.17 |

Crash Tick, paired: 32k bigger +72 [+25, +121] over the baseline, 64k bigger +148 [+88, +210] over 32k. Offline: steer RMSE 0.405 → 0.338 → 0.269, commit 0.77 → 0.85 → 0.89 (gate 0.90). The loss was still falling at 64k.

**Reading (agreed with the user):** the effort paid off but is nowhere near acceptable. Capacity and steps improve the driving overall; the correction reflex doesn't move, the signature of missing recovery data. Next: [DAgger on sup16](09-dagger-on-sup16.md), starting from this 64k Run (`runs/wam/20261216-1040-full-big-64k`).

GPU time: Mac ≈ 3.2 h (dev and gate for both Runs); rented ≈ 2.0 h, ≈ $0.80.
