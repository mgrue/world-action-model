# A JEPA objective that keeps the car

Labels: wayfinder:prototype
Status: closed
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
- **Progress (2026-12-06).** [`jepa_proto.py`](../prototypes/jepa_proto.py) gains `--frozen-target` (no EMA; diagnostics, readout and `target.pt` score the context encoder) and `--idm W --idm-gap K --idm-target steer|both` (`PairSampler`: Frames t, t + K of one train episode; `IDMHead`: 2 convs + avg/max pool, 74 k params; target = mean `executed` steer over the gap, normalised). IDM costs ~330 Frames/s vs ~520 (an extra full-Frame encoder pass with gradients).
  - Target sanity check, from States, no pictures: mean steer over the gap is a function of heading change and distance (R² 1.00 at K = 1–10); at K = 6 the median heading change is 19° and the car moves ≈ 4 px. So an IDM failure means the encoder, not an impossible target.
  - Pilots (1.5k steps, `--car off`): IDM 0.1 doesn't learn in 500 steps (R² ≈ 0). **IDM 10 reaches R² 0.98 and Pose readout MLP 0.65 m / 3.7° p95** (context encoder; EMA target 0.77 m / 3.9°), the first variant to keep the car. But car contrast stays ≈ 1.0 (the diagnostic misses this encoder), and the I-JEPA loss rises to ≈ 0.45, so IDM dominates.
  - Queued 8k screens: `s8k_frozen`, `s8k_idm10`, `s8k_idm1`.
- **8k screens (2026-12-06)**, all `--car off`, Pose readout MLP gate tier:

  | variant | MLP pos / head p95 | MLP max | ridge pos / head p95 | contrast end | min |
  |---|---|---|---|---|---|
  | `vae-v1` reference | 0.24 m / 1.7° | – | 1.45 m / 22° | – | – |
  | I-JEPA car bias off (ticket 03) | 1.07 m / 19.8° | – | 1.87 m / 104° | 1.39 | 33 |
  | `s8k_frozen` | 0.55 m / 6.1° | 2.66 m / 180° | 1.24 m / 33° | 1.71 | 32 |
  | **`s8k_idm10`** | **0.20 m / 2.7°** | 2.21 m / 24° | 1.00 m / 7.3° | 1.61 | 51 |
  | `s8k_idm1` | 0.97 m / 6.7° | 7.16 m / 177° | 3.82 m / 29° | 1.26 | 54 |

  IDM 10 beats `vae-v1` on position p95 and is close on heading. Its max errors are too large, and it's far more linear than `vae-v1`. Colour Probes: IDM 10 holds on `no_kerb` (1.54 m / 4.1°) and breaks on the other three (7–13 m); every other variant breaks on all four. Frozen target keeps the car too (contrast rises from 1.11 at 2k to 1.71) but at 3–4× the `vae-v1` heading error, with some 180° flips. IDM 1 stays collapsed until ≈ 2k (IDM R² 0, rank 4.4), then catches up too late. Open: in IDM runs the I-JEPA loss stays at 0.2–0.45 (vs ≈ 0.005 without IDM), so IDM does the work. Next screens proposed: IDM only (I-JEPA loss off) as the control, and frozen target + IDM 10.
- **Control screens (2026-12-06)**, `--jepa W` added (I-JEPA loss weight). Also fixed: `--vicreg` overwrote `total` (dropped the other terms); no past run used it.

  | 8k screen | MLP pos / head p95 | MLP max | ridge pos / head p95 | `no_kerb` | `brown_grass` | I-JEPA loss end |
  |---|---|---|---|---|---|---|
  | I-JEPA + IDM 10 (`s8k_idm10`) | 0.20 m / 2.7° | 2.21 m / 24° | 1.00 m / 7.3° | 1.54 m / 4.1° | 7.22 m / 29° | 0.22 |
  | **IDM only** (`s8k_idmonly`, `--jepa 0`) | **0.19 m / 2.9°** | 3.81 m / 14° | **0.66 m / 5.8°** | **0.67 m / 4.7°** | **3.79 m / 22°** | – |
  | frozen target + IDM 10 (`s8k_frozen_idm10`) | 0.20 m / 2.8° | 5.66 m / 20° | 0.73 m / 5.8° | 1.39 m / 5.2° | 9.09 m / 58° | 0.0047 |

  All three IDM variants tie on MLP p95 (≈ 0.2 m, beating `vae-v1`'s 0.24 m; heading 2.7–2.9° vs 1.7°). None meets the max limits. The I-JEPA loss adds nothing measurable: IDM alone is as good on the gate tier and better on ridge and the colour Probes. With the frozen target the I-JEPA loss does its job (0.0047, vs 0.22 with the EMA target), yet still adds nothing and its Probes are worse. `light_road` and `blue_car` break every variant. **Reading: IDM keeps the car; no JEPA objective tried keeps it on its own (best: frozen target, 0.55 m / 6.1°) or improves on IDM when combined.** Not yet screened: 4 px patches, car-centred crops, SIGReg.
- **SIGReg screen (2026-12-06)**, `--sigreg 0.05` (LeJEPA-style: no EMA, no stop-gradient, targets = the online encoder's raw full-Frame head output; loss 0.95 · prediction + 0.05 · SIGReg on all tokens, 256 random slices, Epps-Pulley with 17 knots on [-5, 5]; written from the paper's description, sanity-checked: ≈ 1 on Gaussian features, thousands on collapsed / low-rank). `s8k_sigreg`: **MLP 12.77 m / 170°, ridge 9.63 m / 148°**, the worst of all variants; every colour Probe ≥ 16 m. Car contrast 1.01 from step 2k on (1.02 already at 500 in the pilot). Meanwhile every collapse diagnostic is ideal: SIGReg 2.6 (≈ Gaussian), effective rank 30.9 / 32, global std ≈ 1.0. **This is the clearest case of the failure:** SIGReg constrains only the marginal law of the features, which Track position + episode colour satisfy without the car (H-JEPA App. L's "slow-feature collapse"). Pure-JEPA candidates now tried: EMA I-JEPA (ticket 03), frozen target (best, 0.55 m / 6.1°), SIGReg. Still unscreened: 4 px patches, car-centred crops.
- **Resolution (2026-12-06): IDM keeps the car; no JEPA objective does.** Decided with the user: the winner is **IDM only** (`--jepa 0 --idm 10 --idm-gap 6 --idm-target steer`): the encoder is trained only to read the mean steer over a 6-Tick gap from the grids of two Frames of one episode, with no masking prediction, EMA target or predictor. At 8k it ties the I-JEPA + IDM variants on the gate tier (MLP 0.19 m / 2.9°, beating `vae-v1`'s 0.24 m on position, short of its 1.7° on heading) and beats them on ridge (0.66 m / 5.8°) and the colour Probes. It fails the max limits (3.8 m / 14°). Evidence against every JEPA objective tried: EMA I-JEPA and its variants drop the car (ticket 03), SIGReg drops it completely with ideal collapse diagnostics, the frozen random target keeps it only partly (0.55 m / 6.1°), and adding any I-JEPA loss to IDM adds nothing. Mechanism: on a fixed Track, position + episode colour predict every background target, so any objective whose target the encoder can shape, or that only constrains the marginal feature law, lets the encoder drop the one unpredictable thing, the car. 4 px patches and car-centred crops stay unscreened (same mechanism; 4 px costs 4–8×).
  - **Destination reopened** (the check's failure branch): the encoder is no longer a JEPA. It is a self-supervised, non-reconstructive encoder trained by inverse dynamics, using recorded actions but no pose labels. It also crosses the charting scope "each Frame alone": the encoder sees one Frame, the loss sees Frame pairs.
  - **30k confirmation** `c30k_idmonly` (same flags, 30k steps, ≈ 3 h 15 min at ≈ 335 Frames/s) started 2026-12-06. **Result** (191 min, 334 Frames/s, IDM R² 0.99 throughout):

    | Pose readout | MLP pos / head p95 | MLP max | ridge pos / head p95 | MLP `no_kerb` | MLP `brown_grass` | MLP `light_road` | MLP `blue_car` |
    |---|---|---|---|---|---|---|---|
    | `vae-v1` reference | 0.24 m / 1.7° | 2.7 m / 15° | 1.45 m / 22° | – | – | – | – |
    | `s8k_idmonly` | 0.19 m / 2.9° | 3.81 m / 14° | 0.66 m / 5.8° | 0.67 m / 4.7° | 3.79 m / 22° | 15.8 m / 173° | 13.4 m / 174° |
    | **`c30k_idmonly`** | **0.22 m / 2.3°** | **2.85 m / 14°** | 1.22 m / 7.1° | 2.72 m / 6.7° | 11.0 m / 58° | 9.7 m / 106° | 12.9 m / 176° |

    **Confirmed on the clean gate tier**: at 30k the MLP readout is level with `vae-v1` on all four numbers (position p95 better, heading p95 2.3° vs 1.7°, max 2.85 m / 14° vs 2.7 m / 15°). Longer training improved heading and the max errors. It cost linearity and robustness: ridge worsens from 0.66 m to 1.22 m, and the `no_kerb` and `brown_grass` Probes degrade 3–4× (`light_road` improves, but from broken to broken). Diagnostics over the run: car contrast flat at ≈ 1.35 (vs 1.74 at the end of the 8k screen), rank dipping to 11 around step 10k and recovering to 13.4 as the LR annealed, quick ridge flat at ≈ 2.5 m / 17°. Reading: more steps sharpen the encoder on the training look and overfit it to that look. Step count (8k vs 30k) is for [Training recipe](05-training-recipe-and-freezing.md) to decide, together with how much the colour Probes count in [Check and gate](04-check-and-gate.md).
  - Carried forward: the 8 px ViT 192 × 6 + Linear 192 → 32 (LayerNorm'd output scored), `PairSampler` and `IDMHead` from [`jepa_proto.py`](../prototypes/jepa_proto.py). For [Check and gate](04-check-and-gate.md): car contrast misjudges IDM encoders (≈ 1.6–1.7 while the readout is at 0.2 m), so the Pose readout gates; and the max limits are the open problem.
