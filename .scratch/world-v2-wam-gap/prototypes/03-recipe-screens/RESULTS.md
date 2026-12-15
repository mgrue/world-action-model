# Recipe Screens on sup16: results

Four Screens of the Step 7 recipe on the `sup16` Encoder (`runs/proto-nose/20261214-1213-sup16`), 8k steps each, batch 32, seed 0, then the `dev` closed loop (60 episodes) with the default Scheme. 2026-12-15, 16:04–20:48. Queue: [`queue.sh`](queue.sh) for training and [`dev-all.sh`](dev-all.sh) with [`dev.py`](dev.py) for the closed loops (the first `queue.sh` skipped them: `wam.policy train` exits 1 on a FAIL verdict; fixed since). Log: `runs/screens-sup16.log`. **≈ 4.7 GPU-hours** (4.5 h training with end-of-run eval, 11 min closed loop).

Runs: `runs/wam/20261215-1604-screen-baseline`, `…-1711-screen-novideo`, `…-1733-screen-h8`, `…-1817-screen-big`; closed loops `runs/drive/20261215-2037-screen-baseline-dev`, `…-2039-screen-novideo-dev`, `…-2039-screen-h8-dev`, `…-2041-screen-big-dev`.

Before queueing: `select=coherence` compares only the candidate Action Chunks (`select_chunk` in `src/wam/drive.py`), so it works without the video stream; all four use the default Scheme.

## Closed loop on `dev` (ranking)

| Screen | crashes | median crash Tick | Pace | Frac. laps | steer~lateral | steer~Expert | sign agree | ms/replan |
|---|---|---|---|---|---|---|---|---|
| baseline | 100 % | 27 | 0.035 | 0.12 | −0.03 | 0.08 | 0.53 | 38.8 |
| no video stream | 100 % | 19 | 0.023 | 0.08 | +0.10 | −0.17 | 0.43 | 14.2 |
| horizon 8 | 100 % | 34 | 0.045 | 0.16 | +0.04 | 0.28 | 0.52 | 24.5 |
| **bigger network** | 100 % | **61** | **0.081** | **0.29** | −0.08 | **0.38** | 0.57 | 94.7 |
| *full `sup16` WAM, 32k steps (Scheme sweep default point)* | *100 %* | *92* | *0.143* | *0.51* | *−0.16* | *0.55* | *0.70* | *36.9* |

Paired bootstrap against the baseline over the same 60 episodes ([`bootstrap.py`](bootstrap.py), 10,000 resamples), mean Δ crash Tick:

| Screen | mean Δ | 95 % CI | P(Δ > 0) |
|---|---|---|---|
| no video stream | −10.2 | [−18.0, −2.8] | 0.004 |
| horizon 8 | +9.9 | [+0.4, +19.7] | 0.979 |
| bigger network | **+38.9** | **[+24.1, +56.1]** | 1.000 |

## Offline (sanity check) and cost

| Screen | params | Tokens | EMA val action loss | steer RMSE k ≤ 4 | steer RMSE (all k) | commit | Windows/s | training | eval |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 8.23 M | 194 | 0.469 | 0.465 | 0.515 | 0.46 | 77 | 55 min | 11 min |
| no video stream | 7.88 M | 66 | 0.535 | 0.556 | 0.513 | 0.47 | 228 | 19 min | 3 min |
| horizon 8 | 8.23 M | 122 | 0.488 | 0.379 | 0.415 (k ≤ 8) | 0.38 | 115 | 37 min | 6 min |
| bigger network | 26.1 M | 194 | **0.390** | 0.383 | 0.506 | **0.54** | 38 | 112 min | 26 min |

The offline numbers agree with the closed-loop ranking: the bigger network and horizon 8 lower the near-term steer error, no video stream raises it.

## Reading

1. **Capacity helps most.** The bigger network (d=384, depth 12) survives ≈ 2.3× longer than the baseline at 8k steps and steers much more like the Expert (0.38 vs 0.08); its lead is far outside the noise. **Winner, agreed with the user.**
2. **The video loss helps rather than competes.** Without it the WAM drives worse (CI excludes 0) and its near-term steer error rises. `action_loss_weight=4`, kept in reserve, isn't needed.
3. **Horizon 8 helps a little**, just outside the noise. Not combined with the winner, to keep the full-length Run clean.
4. **No Screen has the correction reflex.** Steer vs lateral stays between −0.08 and +0.10 (the Expert's −0.51). The bigger network drives the Expert's typical line longer before drifting off; it doesn't steer back.
5. **8k steps is short.** Every Screen drives worse than the full 32k baseline (median crash Tick 92). The bigger network may only learn faster per step, without a higher final level; the full-length Run answers that.
