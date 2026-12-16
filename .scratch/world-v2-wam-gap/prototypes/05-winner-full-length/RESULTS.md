# The Screen winner at full length: results (2026-12-16)

The bigger network (`--set d=384 --set depth=12`, 26.1 M params) on `sup16`, trained on a rented RTX 4090
(`--latent-cache --device cuda`, ≈ 440 Windows/s) at 32k and 64k steps ([`rented.sh`](rented.sh)); closed loops on
the Mac ([`eval-mac.sh`](eval-mac.sh)), default Scheme. Reference: the 32k baseline (d=256, depth 8,
`runs/wam/20261214-2250-diag-sup16`).

## Offline (§9 gates)

| | 32k baseline | 32k bigger | 64k bigger | gate |
|---|---|---|---|---|
| steer RMSE | 0.405 | 0.338 | 0.269 | ≤ 0.15 |
| throttle RMSE | | 0.405 | | ≤ 0.15 |
| commit | 0.77 | 0.849 | 0.893 | ≥ 0.90 |
| follow | | 0.627 | 0.591 | ≥ 0.90 |
| EMA val action loss | 0.286 | 0.263 | 0.231 | |
| verdict | FAIL | FAIL | FAIL | |

## Closed loop, `gate` set (120 episodes)

| | 32k baseline | 32k bigger | 64k bigger |
|---|---|---|---|
| crashes | 98.3 % | 94.2 % | **77.5 %** (CI 69–84 %) |
| success (no crash) | 1.7 % | 5.8 % | **18.3 %** |
| median crash Tick | 127 | 156 | **256** |
| Pace | 0.176 | 0.243 | **0.395** |
| Fractional laps | 0.62 | 0.86 | **1.42** |
| followed | 87.5 % | 84.2 % | 88.3 % |
| steer~lateral (Expert −0.51) | −0.15 | −0.15 | −0.17 |
| steer~Expert | 0.63 | 0.66 | 0.71 |
| verdict | FAIL | FAIL | FAIL |

Paired bootstrap of the crash Tick (by spec seed, 10,000 resamples):
- 32k bigger vs 32k baseline: **+72 Ticks** [+25, +121];
- 64k bigger vs 32k baseline: **+220 Ticks** [+160, +281];
- 64k bigger vs 32k bigger: **+148 Ticks** [+88, +210].

`dev` (60 episodes): 32k bigger crashes 90.0 %, median crash Tick 163; 64k bigger 81.7 %, 213.

Runs: `runs/wam/20261216-0953-full-big-32k`, `runs/wam/20261216-1040-full-big-64k`; closed loops
`runs/drive/20261216-1208-…-full-big-32k`, `runs/drive/20261216-1339-…-full-big-64k` (gate),
`runs/drive/20261216-1141-…-32k-dev`, `runs/drive/20261216-1308-…-64k-dev`. Rented logs: `runs/rented-20261216/`.

## Reading

- **Capacity and steps both help, and the steps help most.** Doubling the steps took crashes from 94 % to 78 % and
  survival up by 148 Ticks; the loss was still falling at 64k (EMA val action 0.263 → 0.231).
- **The correction reflex barely moves** (steer~lateral −0.15 → −0.17, Expert −0.51). The car drives the line more
  like the Expert, but still doesn't steer back once off it: what DAgger targets.
- Still far from the gate (≤ 5 % crashes).
