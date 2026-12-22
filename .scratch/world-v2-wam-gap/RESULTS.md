# World v2 WAM gap: results (2026-12-22)

Side-track of [World v2 models](../world-v2-models/MAP.md); map: [MAP.md](MAP.md). The question: **with pose-readable Latents (`sup16`), is the remaining closed-loop gap on world v2 the WAM recipe, the missing State, or both?** The stretch goal was a WAM that passes the v2 closed-loop `gate`.

## Answer

- **The recipe was the larger gap on `sup16`.** The bigger network, longer training and above all DAgger took the WAM on `sup16` from 98.3 % to 22.5 % `gate` crashes. That is still a FAIL (the gate allows 5 %).
- **The missing State is not the gap.** Given the exact pose as an extra Token, the WAM keeps the lane much better, but its crashes and its wrong Branches at the Fork stay within noise of the same WAM without it.
- **For the label-free WAM the gap is the Encoder.** The same recipe on `vae-v2` keeps only 4–6 % of the `sup16` gain (95.8 % crashes). Its steer doesn't react to the lateral offset at all. A frozen pretrained Encoder (DINO) doesn't read the pose better than our own label-free Encoders. Front vs back of the car is the part every label-free Encoder misses.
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
| [A pretrained Encoder kind and its readout screen](issues/08-a-pretrained-encoder-kind-and-its-readout-screen.md) | Frozen DINO places the car and reads the scene as well as the label-free plateau, but tells front from back only 55–74 % of the time (plateau 79–91 %). Lateral p95 3.2–3.4 m: fails the bar, so no WAM on it. |
| [The winner on vae-v2](issues/06-the-winner-on-vae-v2.md) | The whole `sup16` recipe on `vae-v2`: 95.8 % crashes, 4–6 % of the `sup16` gain. DAgger stalls after round 1 because rollouts crash within 5–7 s. |

## Readout and closed loop, side by side

| Encoder | readout v2, val `gate` cell: lateral p95 / nose | best WAM `gate` crashes |
|---|---|---|
| `sup16` (pose-supervised, diagnostic) | 0.22 m / 99.8 % | 22.5 % |
| label-free plateau (9 recipes, incl. `vae-v2`) | 2.10–2.96 m / 79–91 % | 95.8 % (`vae-v2`) |
| frozen DINO (4 variants) | 3.17–3.44 m / 55–74 % | not trained |

The readout predicted the closed loop: with the pose readable, the recipe and DAgger close most of the gap; without it, they barely move it.

## What is left open

- [RL fine-tuning on sup16](issues/11-rl-fine-tuning-on-sup16.md) and [Instruction following at the Fork](issues/12-instruction-following-at-the-fork.md) stay open: the remaining `sup16` crashes and the 18–27 % wrong Branches at the Fork. They would refine the `sup16` result, not the label-free answer.
- For a label-free WAM that drives, the next lever is an Encoder that keeps the car's heading (front vs back). Inside this map's scope (no pose labels for a promoted Encoder, world v2 unchanged) no recipe tried found one. Changing that scope is a new map: for example, a bigger or marked car, a higher-resolution or ego-centric Observation, or a fine-tuned pretrained backbone.

## Budget

Mac 28.9 of 40 GPU-hours; rented $5.83 of $20 (`python -m wam.vast ledger`). Per ticket: see the map's Notes.
