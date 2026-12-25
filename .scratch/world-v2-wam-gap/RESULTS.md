# World v2 WAM gap: results (2026-12-22, corrected 2026-12-25)

Side-track of [World v2 models](../world-v2-models/MAP.md); map: [MAP.md](MAP.md). The question: **with pose-readable Latents (`sup16`), is the remaining closed-loop gap on world v2 the WAM recipe, the missing State, or both?** The stretch goal was a WAM that passes the v2 closed-loop `gate`.

## Answer

- **The recipe was the larger gap on `sup16`.** The bigger network, longer training and above all DAgger took the WAM on `sup16` from 98.3 % to 22.5 % `gate` crashes. That is still a FAIL (the gate allows 5 %).
- **The missing State is not the gap.** Given the exact pose as an extra Token, the WAM keeps the lane much better, but its crashes and its wrong Branches at the Fork stay within noise of the same WAM without it.
- **For the label-free WAM the gap is the Encoder.** The same recipe on `vae-v2` keeps only 4–6 % of the `sup16` gain (95.8 % crashes). Its steer doesn't react to the lateral offset at all. A frozen pretrained Encoder (DINO) doesn't read the pose better than our own label-free Encoders in the single-Frame readout. There, front vs back of the car is what every label-free Encoder misses. With the WAM's three Frames that disappears: both `vae-v2` and DINOv3 read it 99.95 % right, and DINOv3 becomes the most precise label-free Encoder tested (see [Front vs back](#front-vs-back-what-the-readout-does-and-doesnt-show)). **A more precise readout alone doesn't fix the driving:** a WAM on DINOv3 crashes in 100 % of `dev` episodes, like the one on `vae-v2` ([A WAM on DINOv3](#a-wam-on-dinov3-2026-12-25)).
- **Following the Instruction at the Fork depends on the Encoder, in the other direction.** With the same recipe, offline `follow` is 95.8 % on `vae-v2` and 59.1 % on `sup16`. So `sup16` is a ceiling for reading the pose, not for the whole driving task.
- **No WAM passes the `gate`; nothing is promoted.** The best result is 15.0 % crashes with the exact pose (privileged, never promotable). The best non-privileged result is 22.5 % on `sup16` (pose-supervised Encoder, a diagnostic). The best label-free result is 95.8 % on `vae-v2`.

## The `gate` results (120 held-out Tracks)

| WAM | Encoder | crashes | median crash Tick (of 900) | Pace (≥ 0.85) | followed (≥ 95 %) | steer~lateral (Expert ≈ −0.4…−0.5) | dist mean / p95 |
|---|---|---|---|---|---|---|---|
| `wam-v2`: Step 7 recipe, 8.2M params, 32k steps | `vae-v2` | 100 % | 25 (1.7 s) | 0.026 | 98.3 % | 0.02 | 0.56 / 1.22 m |
| same recipe | `sup16` | 98.3 % | 127 | 0.176 | 87.5 % | −0.15 | 0.46 / 1.10 m |
| bigger network (d=384, depth 12), 64k steps | `sup16` | 77.5 % | 256 | 0.395 | 88.3 % | −0.17 | 0.37 / 0.94 m |
| + 3 DAgger rounds | `sup16` | **22.5 %** | 900 | 0.773 | 72.5 % | −0.23 | 0.22 / 0.59 m |
| + Pose State Token (exact pose), own round 4 | `sup16` + pose | 15.0 % | 900 | **0.894** | 83.3 % | −0.26 | 0.06 / 0.23 m |
| bigger network, 64k steps | `vae-v2` | 99.2 % | 82 | 0.131 | 100 % | −0.06 | 0.50 / 1.13 m |
| + 3 DAgger rounds | `vae-v2` | 95.8 % | 112 | 0.209 | 97.5 % | −0.02 | 0.47 / 1.09 m |

"followed" is high for the crashing WAMs because most of them crash before the Fork.

## What each ticket found

| Ticket | Finding |
|---|---|
| [Scheme sweep on the sup16 WAM](issues/01-scheme-sweep-on-the-sup16-wam.md) | The sampling Scheme isn't the gap: all 15 points crash 98–100 % on `dev`. The default stays (replan every Tick). |
| [A Pose State Token switch](issues/02-a-pose-state-token-switch.md) | `--set pose_token=true` adds one privileged Token (lateral, relative heading, speed). Off is bit-identical; such a Driver is labelled privileged and never promoted. |
| [Recipe Screens on sup16](issues/03-recipe-screens-on-sup16.md) | At 8k steps, capacity helps most (the bigger network survives 2.3× longer on `dev`). No video stream is worse; horizon 8 is slightly better. |
| [Parallel rendering and a CUDA device](issues/10-parallel-rendering-and-a-cuda-device.md) | The Encoder, not rendering, was the training cost: a Latent cache plus a rented RTX 4090 (`wam.vast`) trains the bigger network ≈ 10× faster than the Mac. Closed loops stay on the Mac. |
| [The Screen winner at full length](issues/05-the-screen-winner-at-full-length.md) | The bigger network at 64k steps: 77.5 % crashes (from 98.3 %). Steps helped more than capacity; still no correction reflex. |
| [DAgger on sup16](issues/09-dagger-on-sup16.md) | Missing recovery data was a main cause: three rounds cut crashes to 22.5 %, with gains in rounds 1–2. Wrong Branches at the Fork didn't improve (27 % of `outer` / `inner` passages). |
| [A Pose State Token Run on sup16](issues/04-a-pose-state-token-run-on-sup16.md) | The exact pose buys lane keeping (dist 0.22 → 0.06 m, Pace 0.894) but not fewer crashes (15.0 % vs 22.5 %, within noise) or right Branches. |
| [Research: a pretrained frozen Encoder](issues/07-research-a-pretrained-frozen-encoder.md) | One `dino` Encoder kind: DINOv3 / DINOv2 ViT-S patch tokens, 2 × 2 fold to 8 × 8, label-free PCA to 32 channels. |
| [A pretrained Encoder kind and its readout screen](issues/08-a-pretrained-encoder-kind-and-its-readout-screen.md) | Frozen DINO places the car and reads the scene as well as the label-free plateau, but tells front from back only 55–74 % of the time (plateau 79–91 %). Lateral p95 3.2–3.4 m: fails the bar, so no WAM on it. **Revised 2026-12-25:** with three Frames DINOv3 passes the same bar (0.43 m, nose 99.95 %). |
| [The winner on vae-v2](issues/06-the-winner-on-vae-v2.md) | The whole `sup16` recipe on `vae-v2`: 95.8 % crashes, 4–6 % of the `sup16` gain. DAgger stalls after round 1 because rollouts crash within 5–7 s. |
| [A WAM on DINOv3](issues/14-a-wam-on-dinov3.md) | The bigger network at 64k steps on the most precise label-free Encoder: better offline, but `dev` crashes 100 %, paired Δ crash Tick +2.7 [−47.6, +52.3] vs `vae-v2`. Stopped before the `gate`. |

## Readout and closed loop, side by side

| Encoder | readout v2, val `gate` cell: lateral p95 / nose | best WAM `gate` crashes |
|---|---|---|
| `sup16` (pose-supervised, diagnostic) | 0.22 m / 99.8 % | 22.5 % |
| label-free plateau (9 recipes, incl. `vae-v2`) | 2.10–2.96 m / 79–91 % | 95.8 % (`vae-v2`) |
| frozen DINO (4 variants) | 3.17–3.44 m / 55–74 % | no `gate` run; `dev` 100 % (DINOv3, 64k, no DAgger) |

The readout ranked the two Encoders we trained a WAM on correctly: with the pose readable, the recipe and DAgger close most of the gap; without it, they barely move it. That is two Encoders. With three Frames, the readout ranks DINOv3 above `vae-v2`, and the WAM trained on it shows no measurable gain on `dev`.

## Front vs back: what the readout does and doesn't show

*(Corrected 2026-12-25. The first version named front vs back as the label-free gap.)*

Readout version 2 sees **one** Frame. The WAM sees three (t − 6, t − 3, t), so it can get the travel direction from motion. The evidence says it does, and that a wrong nose is not the main cause of the crashes:

- `vae-v2` WAMs follow the Instruction on 96 % of offline Fork samples. The right steer there depends on the travel direction, so the WAM must know it.
- For `wam-v2`, the steer agreed with the Expert equally often whether the nose read right (52 %) or wrong (54 %) ([failure modes](../world-v2-models/prototypes/09-closed-loop-wam-v2/RESULTS.md)).

What stays worse on the label-free Encoders **even with the true direction given** is pose precision: lateral p95 0.60–0.92 m (DINO 0.52–0.61 m, `sup16` 0.22 m) and car axis p95 14–20° (`sup16` 4.9°). This is the likelier cause of the missing correction reflex, but it isn't proven.

### The three-Frame readout (2026-12-25)

The same gate head, targets, 131,072 Displaced train Frames and 4,096 val `gate` picks as readout version 2, on the Latents of t − 6, t − 3 and t. The Displaced pose gets a past by moving the recorded motion rigidly onto it. "Still" is the control: the Latent of t three times, through the same head. Mean of two seeds:

| val, `gate` cell | `vae-v2` still | `vae-v2` three | DINOv3 still | DINOv3 three | `sup16`, one Frame |
|---|---|---|---|---|---|
| nose | 84.5 % | 99.95 % | 57.6 % | **99.95 %** | 99.8 % |
| lateral p95 / p99 | 2.76 / 3.65 m | 0.59 / 0.97 m | 3.41 / 3.83 m | **0.43 / 0.66 m** | 0.22 / 0.50 m |
| rel. heading p95 / p99 | 23.1 / 42.8° | 16.2 / 33.4° | 20.7 / 37.1° | **12.1 / 22.4°** | 8.3 / 15.6° |
| car axis p95 | 17.9° | 10.7° | 17.0° | **9.1°** | 4.9° |
| road axis p95 | 16.5° | 14.5° | 12.8° | **9.8°** | 6.7° |

- The still control reproduces the single-Frame results, so the gain is motion.
- Both Encoders pass the bar set for DINO (lateral p95 ≤ 1.0 m, nose ≥ 95 %). DINOv3 also meets three of the four version 2 thresholds and just misses lateral p95 (0.43 m against 0.4 m). Those were set for one Frame, so this is a comparison, not a verdict.
- It shows that the pose can be read, not that a WAM drives with it: `vae-v2` passes the 1.0 m bar too, and its WAM crashes in 95.8 % of `gate` episodes.
- One DINO variant, val Tracks and training Looks only; `sup16` wasn't run with three Frames.

Script, queue and raw results: [prototypes/three-frame-readout](prototypes/three-frame-readout/) (`readout3.py`, `run.sh`, `results.jsonl`).

## A WAM on DINOv3 (2026-12-25)

The recipe of the 64k `vae-v2` WAM (no DAgger) with only the Encoder changed, one seed. The decision rule was fixed before training.

| 64k steps, no DAgger | DINOv3 | `vae-v2` | `sup16` |
|---|---|---|---|
| offline steer RMSE, k ≤ 4 | 0.289 | 0.300 | 0.231 |
| EMA val action loss | 0.275 | 0.346 | 0.231 |
| offline `follow` | 98.9 % | 95.8 % | 59.1 % |
| `dev` crashes | 100 % | 100 % | 81.7 % |
| `dev` median crash Tick | 105 | 78.5 | 213 |

- Paired Δ crash Tick against `vae-v2` on `dev`: +2.7 [−47.6, +52.3]. No measurable gain, so no `gate` run. The CI is wide: a small gain or loss isn't ruled out.
- steer~lateral 0.07 (Expert ≈ −0.5): no correction reflex.
- **Reading (agreed with the user):** a pose that a separate readout can recover from the Latents isn't enough for driving. Whether the pose gets lost inside the WAM, or arrives there and isn't turned into steering, is not tested.

Details: [prototypes/14-dinov3-wam/RESULTS.md](prototypes/14-dinov3-wam/RESULTS.md).

## Following at the Fork, by Encoder

Offline `follow` on the same 256 `outer`/`inner` val Fork Windows (`metrics.json`), and wrong / scored `outer`·`inner` passages on the `gate`:

| WAM | Encoder | offline `follow` | `gate` wrong / scored |
|---|---|---|---|
| 64k | `sup16` | 59.1 % | 17 / 85 (20 %) |
| + 3 DAgger rounds | `sup16` | 61.1 % | 52 / 190 (27 %) |
| + Pose State Token, round 4 | `sup16` + pose | 74.3 % | 39 / 216 (18 %) |
| 64k | `vae-v2` | **95.8 %** | 0 / 11 |
| + 3 DAgger rounds | `vae-v2` | **96.1 %** | 1 / 31 |

The `vae-v2` `gate` counts are small because those WAMs crash early; the offline numbers carry the comparison. Details and a probe of the Latents: [Instruction following at the Fork](issues/12-instruction-following-at-the-fork.md).

## What is left open

- [RL fine-tuning on sup16](issues/11-rl-fine-tuning-on-sup16.md) and [Instruction following at the Fork](issues/12-instruction-following-at-the-fork.md) stay open: the remaining `sup16` crashes and the 18–27 % wrong Branches at the Fork. They would refine the `sup16` result, not the label-free answer; the `vae-v2` WAMs don't have the Fork problem offline.
- For a label-free WAM that drives, it is open where the pose gets lost. The most precise label-free Encoder (DINOv3) didn't help by itself. The proposed next step is to read the lateral offset from the WAM's hidden layers, on DINOv3 and on `sup16`: missing there points to how the WAM takes in the Latents; present points to turning it into steering, where recovery data (DAgger) is more plausible. No label-free Encoder reaches the pose precision of `sup16` so far. Changing that scope is a new map: for example, a bigger or marked car, a higher-resolution or ego-centric Observation, or a fine-tuned pretrained backbone.

## Budget

Mac 28.9 of 40 GPU-hours, plus ≈ 1.6 h for the three-Frame readout on 2026-12-25; and ≈ 0.3 h for the WAM on DINOv3; rented $6.44 of $20 (`python -m wam.vast ledger`). Per ticket: see the map's Notes.
