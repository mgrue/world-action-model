# DAgger on sup16

Labels: wayfinder:prototype
Status: closed
Assignee: mgrue
Blocked by: 10-parallel-rendering-and-a-cuda-device.md
Parent: ../MAP.md

## Question

Does training on the states the WAM itself reaches, labelled by the Expert, fix the weak correction reflex? Start from the full WAM on `sup16` (`runs/wam/20261214-2250-diag-sup16`; `gate` crashes 98.3 %, steer vs lateral −0.15 against the Expert's −0.51). Run a few DAgger rounds (Ross, Gordon & Bagnell 2011):
1. let the current WAM drive;
2. label each visited state with the Expert's clean Action Chunk;
3. add those Windows to the training data;
4. fine-tune or retrain, then repeat.

The Expert is a privileged controller, so labels are free; the closed loop already runs it as a shadow Expert.

Blocked by the Pose State Token Run only for sequencing (one job at a time, and its reading sets the expectations). DAgger on `sup16` is informative whatever that Run shows, because `sup16` already reads the pose well (nose 99.8 %, 0.22 m / 8.3°).

**Best run on a rented CUDA GPU** (agreed with the user, 2026-12-15): it is the biggest job on the map, both halves gain (rollouts with larger batches than 24 episodes, retraining with parallel rendering), and the M1 Pro stays free for the Pose State Token Run meanwhile. Hence also blocked by [Parallel rendering and a CUDA device](10-parallel-rendering-and-a-cuda-device.md), which brings the `cuda` device, a certify on the rented machine and the decision on how rented hours count against the budget. The DAgger store must be copyable between machines; the rollout batch size is a design choice here. **Platform caveat** (found 2026-12-16): Linux draws Tracks and Looks from a seed differently from macOS in the last float digit, so episodes recorded on the rented machine fail verify on the Mac and vice versa, and closed-loop numbers differ slightly between the two. Record and evaluate DAgger data on one platform, or store the drawn specs and render from them (Frames rendered from stored specs are identical on both).

**Automate the rented machine** (agreed with the user, 2026-12-16): DAgger has several train-and-collect rounds, so this ticket also builds one script that runs a job on Vast.ai end to end through its CLI (`vastai`): pick the cheapest offer meeting the criteria in [Parallel rendering and a CUDA device](10-parallel-rendering-and-a-cuda-device.md) (single RTX 4090, verified, Europe, Max CUDA ≥ 13.0, ≥ 32 GB RAM, reliability ≥ 98 %, fast download, 40 GB disk, `vastai/base-image`), create it, wait until it runs, upload a git bundle of `master` and the data, `uv sync --locked`, build the Latent cache, run the job, copy the results back and check them, then **destroy the instance automatically**. It checks the money spent against the $20 rented budget before renting. The Vast API key stays on the Mac outside the repo (`~/.vast_api_key` or the CLI's config), never on the rented machine; the Vast-only SSH key `~/.ssh/id_ed25519_vast`. Destroy deletes everything on the instance, so it only runs after the copied results verify.

HITL: the design choices below are agreed with the user before any GPU time; the reading too. New code goes in `src/` with tests. Budget: set in the ticket (a rough first guess is ≈ 8 GPU-hours for 3 rounds).

To decide in the ticket:
- **Where the rollouts drive:** fresh training-distribution episodes (new seeds, the `train` Look), never the `dev`, `gate` or robustness sets.
- **Rounds:** how many, and how many episodes per round.
- **Which states count:** every Tick up to the crash, or only states the Expert can still recover from (`toycar.expert.recoverable`).
- **The video target:** the future Frames after the Expert's Chunk from each visited state, simulated forward and rendered, or `video_loss_weight` only on the original data.
- **Training:** aggregate with Dataset v2 and the mixing ratio, fine-tune from the current weights or retrain, and the step count. Ranked by the closed loop on `dev` like the Screens.
- **Storage:** DAgger Windows as an extra store next to Dataset v2, leaving the recorded splits and their hashes untouched.

Not in this ticket: **distillation**, the same loop with the Pose State Token WAM as the labeller in place of the Expert (see "Not yet specified").

## Design (agreed with the user, 2026-12-16)

Unblocked from [A Pose State Token Run on sup16](04-a-pose-state-token-run-on-sup16.md) by the user: that blocker was only sequencing on one machine, and DAgger now runs on the rented GPU, so the two can run in parallel.

1. **Start:** the 64k bigger network from [The Screen winner at full length](05-the-screen-winner-at-full-length.md), `runs/wam/20261216-1040-full-big-64k` (d=384, depth 12), not the d=256 baseline: it survives longest, so its rollouts reach more of each Track and the Forks.
2. **States:** only **recoverable** visited states (`toycar.expert.recoverable`: the clean law survives 3 s within 2.5 m of a route from there), and only where the Expert's 16-Tick label itself drives crash-free. Drops the hopeless tail before a crash, keeps the drifted states the Expert's own data lacks.
3. **Labels and video target:** from each kept state, roll the clean Expert law forward 16 Ticks (`expert.control` + `physics.step_state`; on `any` Forks the shadow Expert's planned branch at that Tick). Its actions are the Action Chunk, its states rendered give the future Frames: **actions and video trained on DAgger Windows** like on Dataset v2. Observation Frames t−6, t−3 come from the WAM's own trajectory.
4. **Training:** **fine-tune** from the current weights each round, **16k steps** (short warm-up, the recipe's decay), on the **aggregate** (Dataset v2 plus the DAgger Windows of every round so far), **25 % DAgger Windows per batch** (one setting). Ranked by `dev` on the Mac per round; the final round also `gate`. If fine-tuning drifts, one from-scratch retrain on the final aggregate as a check.
5. **Rounds:** **3 rounds × 240 rollout episodes** (40 per combination) on fresh `train`-distribution seeds, never `dev`, `gate` or robustness. Rollouts and fine-tune on the rented RTX 4090, closed loops on the Mac. **Stopping rule:** if after round 2 neither `dev` crashes nor steer vs lateral has moved much from round 0, stop and read instead of running round 3.
6. **Storage:** `data/dagger-sup16/round-N/`, its own store next to Dataset v2 (whose splits and hashes stay untouched): per episode the drawn Track and Look specs (so the Mac renders Linux rollouts identically), the visited states, the kept Ticks, and per kept Tick the Expert's Action Chunk and its 16 future states.

Budget estimate: rented ≈ 1 h per round incl. setup (≈ $1.50 for 3 rounds, of the $20); Mac ≈ 0.5 h `dev` per round plus ≈ 1.5 h `gate` (≈ 3 h of the 40).

## Check

- Per round: `dev` closed loop (crash rate, median crash Tick, Pace, steer vs lateral corr.) next to round 0, the `sup16` WAM as it is.
- The final WAM's `gate` verdict next to the `sup16` baseline.
- A reading:
  - **the correction reflex rises and crashes fall:** missing recovery data was a main cause. DAgger on `vae-v2` and RL fine-tuning come next.
  - **little change:** the recipe can't use the recovery labels. Compare with the Pose State Token Run's reading.
- GPU time used.

## Progress (2026-12-16): three rounds done, `gate` pending

`dev` closed loop, 60 episodes each, `points.py` and `03-recipe-screens/bootstrap.py` (paired by spec seed); results in [prototypes/09-dagger/RESULTS.md](../prototypes/09-dagger/RESULTS.md).

| `dev` | crashes | median crash Tick | Pace | followed | wrong passages | dist mean / p95 | steer~lateral |
|---|---|---|---|---|---|---|---|
| round 0 (64k) | 81.7 % | 213 | 0.316 | – | – | – | −0.13 |
| round 1 | 31.7 % | 900 | 0.681 | 71.7 % | 34 | 0.28 / 0.71 m | −0.25 |
| round 2 | 13.3 % | 900 | 0.642 | 60.0 % | 33 | 0.23 / 0.60 m | −0.08 |
| round 3 | 16.7 % | 900 | 0.671 | 63.3 % | 39 | 0.20 / 0.53 m | −0.13 |

- Δ crash Tick, paired: round 1 vs 0 +370 [+283, +457]; round 2 vs 1 +125 [+63, +194]; round 3 vs 2 −31 [−77, +7]. Crashes plateau after round 2; the car keeps getting closer to the line.
- Rollout crash rates on fresh `train` episodes: 81.7 % (round 1, by round 0), 41.2 % (round 2), 24.6 % (round 3).
- Instruction following does not move: on `outer`/`inner` the car takes the wrong side of the island in about half the Fork passages; `any` has none. It is now the largest gap to the gate, with Pace.
- Stopping rule after round 2: both crashes and steer~lateral moved, so round 3 ran.
- Time: rented $1.71 (rounds 0.87 + 0.37 + 0.48, incl. $0.38 on hosts that failed the upload probe or wouldn't connect); Mac ≈ 3.6 h of `dev` (1.1 + 1.3 + 1.2).

## Gate (2026-12-18): round 3, FAIL

`runs/drive/20261218-0729-20261216-2051-dagger-r3`, 120 episodes, default Scheme, next to the round-0 gate `runs/drive/20261216-1339-20261216-1040-full-big-64k`:

| gate | crashes | median crash Tick | Pace | followed | wrong passages | island crashes | dist mean / p95 | steer~lateral | verdict |
|---|---|---|---|---|---|---|---|---|---|
| round 0 (64k) | 77.5 % | 256 | 0.395 | 88.3 % | 17 | 51 | 0.37 / 0.94 m | −0.17 | FAIL |
| round 3 | 22.5 % [15.9, 30.8] | 900 | 0.773 | 72.5 % | 52 | 26 | 0.22 / 0.59 m | −0.23 | FAIL (crashes, Pace, followed) |

- Paired Δ crash Tick +388 [+321, +455], P(>0) 1.000.
- `followed` is not comparable across the two: round 0 crashed before most Forks (17 wrong passages on few passages), round 3 passes many more Forks and takes the wrong side on `outer`/`inner` often (52; `any` none). Instruction following is the largest gap left, then crashes (22.5 % vs ≤ 5 %), then Pace (0.773 vs ≥ 0.85). Balance passes (52.0 %).
- Mac time: 3.1 h (plus ≈ 0.05 h of a cancelled start), so DAgger used ≈ 6.8 h of Mac GPU and $1.71 rented.

## Comments

### Resolution (2026-12-20)

**Yes, missing recovery data was a main cause of the crashes: three DAgger rounds cut `gate` crashes from 77.5 % to 22.5 %, but the WAM still fails the `gate`, now mostly on the Instruction.** Rollouts and fine-tunes on a rented RTX 4090 (≈ 1 h per round), closed loops on the Mac. [Results](../prototypes/09-dagger/RESULTS.md).

| `gate` (120) | round 0 (64k) | **round 3** |
|---|---|---|
| crashes | 77.5 % | **22.5 %** [15.9, 30.8] |
| median crash Tick | 256 | **900** |
| Pace | 0.395 | **0.773** |
| followed | 88.3 % | 72.5 % |
| wrong passages / scored `outer`·`inner` passages | 17 / 85 (20 %) | 52 / 190 (27 %) |
| dist mean / p95 | 0.37 / 0.94 m | 0.22 / 0.59 m |
| steer~lateral (Expert −0.51) | −0.17 | −0.23 |

Crash Tick, paired: +388 [+321, +455]. On `dev` the gain came in rounds 1 and 2 (+370, then +125 Ticks); round 3 added nothing (−31 [−77, +7]) while line keeping still improved.

**Reading:**
- The "correction reflex rises and crashes fall" branch of the Check: crashes fall a lot; the reflex rises only a little (−0.17 → −0.23, the Expert −0.51), so the WAM avoids drifting more than it corrects like the Expert.
- **Instruction following did not improve** in any round: per scored `outer`/`inner` Fork passage, 20 % wrong before DAgger, 27 % after (`any` has no wrong passages). DAgger labels the Fork approach with the instructed Branch, so this is not missing states; the WAM doesn't use the Instruction reliably. It is now the largest gap to the `gate`, then crashes, then Pace.
- Per the Check: DAgger on `vae-v2` (folded into [The winner on vae-v2](06-the-winner-on-vae-v2.md)) and RL fine-tuning ([RL fine-tuning on sup16](11-rl-fine-tuning-on-sup16.md)) come next; instruction following goes on the map as fog.

The best `sup16` WAM is now `runs/wam/20261216-2051-dagger-r3` (a diagnostic Run, never promoted).

GPU time: Mac ≈ 6.8 h (three `dev`, one `gate`); rented $1.71 (≈ 3.6 h incl. failed hosts). Code: `wam.dagger` (rollouts, labels, DAgger Windows, parallel rollouts), `wam.vast` (rented-GPU runner with ledger), `train --init/--dagger`.
