# A JEPA objective that keeps the car

Labels: wayfinder:prototype
Status: open
Assignee: mgrue
Blocked by:
Parent: ../MAP.md

## Question

Which self-supervised change, beyond the I-JEPA recipe of [Architecture and objective](03-architecture-and-objective.md), makes `jepa-v1` keep the car, measured by the Pose readout (MLP pos/head p95 near `vae-v1`'s 0.24 m / 1.7°) and car contrast staying well above 1?

The failure to beat: on a fixed Track, Track position + episode colour predicts every background target, so the encoder (and its EMA target) drops the car within ~2k steps. The car is the only unpredictable part, and dropping it from the targets is the cheapest way to lower the loss. Candidates, each staying free of pose labels (the State may still steer masking or cropping, as the car bias did):

- **Frozen random target encoder** (no EMA): the random encoder at step 0 shows the car (contrast 2.3, ridge 2.7 m); a fixed target cannot be redefined to drop it.
- **4 px patches** (256 tokens, pooled to 8 × 8 at the output): the car spans more tokens, so part of it can predict the rest; ≈ 4–8× slower.
- **Car-centred crops as extra views**: upsampled crops where the car fills a large share, so predicting it dominates a share of the loss.
- **SIGReg (LeJEPA)** on context tokens, no EMA.
- **Inverse-dynamics auxiliary (IDM)** next to the I-JEPA loss: a small head, discarded after training like the predictor, reads the recorded action from the feature grids of two Frames of the same episode. On a fixed Track the only thing an action changes is the car, so the encoder must keep the car's pose to solve it. It uses recorded actions (`executed` in `data/step3-v1`), not pose labels. Source: H-JEPA ([arXiv 2610.06805](https://arxiv.org/html/2610.06805v2), App. J.5/L), where SIGReg alone allows "slow-feature collapse" (the encoder ignores what varies within an episode) and IDM is the stated fix; without it their DROID planner stays at "do nothing". Details to settle in the screen:
  - **Frame gap.** Adjacent Frames are too close: at 10 m/s the car moves ≈ 1 px per Tick (0.67 m), a full-lock heading change is ≈ 3°/Tick, and a Tick of throttle moves the car by ≈ 0.02 m more or less, which can't be seen. Use Frames t and t + k (k ≈ 4–8 Ticks) with the target the mean `executed` action over the gap, or steer only; screen k. Throttle can't be identified once speed is clamped at 0 or `V_MAX`.
  - **Head.** It works on the un-pooled grids (car location varies), e.g. the two 8 × 8 × 32 grids stacked by channel → 2 small conv/attention layers → 2 outputs. Keep it weak so the features carry the work, not the head.
  - **Which features.** Apply it to context-encoder features, or to the LayerNorm'd head output the loss already uses. Try a weight sweep (H-JEPA's best on DROID was large, 50–100 vs the prediction loss) and check the I-JEPA loss doesn't collapse into IDM-only features.
  - **Scope.** The encoder still sees one Frame and gives the same grid. Only the training loss looks at Frame pairs. This stretches the charting decision "I-JEPA, each Frame alone, no temporal prediction": the user decides this when resolving the ticket.

Same budget rule as ticket 03 (8k screens, then one 30k confirmation of the winner), scored with `prototypes/jepa_proto.py` diagnostics and `readout_ckpt.py`.

Check: one objective with screen and 30k numbers that keeps the car (or a documented failure of all candidates, which reopens the destination).

## Comments
- 2026-12-06: added the IDM candidate after reading H-JEPA. The rest of H-JEPA doesn't fit here: its upper levels are meant to drop fast detail, and its encoder gives one [CLS] vector, not a grid. It's relevant later as a predictor (PLAN §10a "Later, separate idea"), not for `jepa-v1`.
