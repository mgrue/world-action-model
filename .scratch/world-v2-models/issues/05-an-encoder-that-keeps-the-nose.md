# An Encoder that keeps the nose

Labels: wayfinder:prototype
Status: closed
Assignee: mgrue
Blocked by: 03-readout-version-2-in-the-harness.md, 04-readout-threshold-revision.md
Parent: ../MAP.md

## Question

Which Encoder recipe, trained on Dataset v2, keeps the car's nose as well as its position? Its Latents should pass readout version 2 under thresholds version 2 (lateral p95 ≤ 0.4 m / p99 ≤ 0.8 m, relative heading p95 ≤ 13° / p99 ≤ 24°) on val, and it becomes the Encoder that `wam-v2` builds on.

`vae-v2` (the Step 4 recipe unchanged) keeps the car but loses the nose:
- carcheck heading p95 40°;
- readout version 2 (harness, val): nose right on 85.4 % of gate Frames, lateral p95 2.79 m (0.61 m with the true direction), relative heading p95 23°; on the Look Probes the nose drops to 73 % (`cyan_car`, `white_road`) and the axes degrade on textured grass (`checker_grass` car axis p95 56°).

Candidates, cheapest first:
- **The VAE recipe, fixed:** weight the nose / car region more, or train longer (the loss was still falling at 12 k steps);
- **an IDM-anchored Encoder:** inverse dynamics kept the car in Step 10a, and motion needs the nose;
- **an action-conditioned temporal JEPA** with IDM as an anchor (SPEC §17).

Measure each on val with readout version 2 and the carcheck, next to `vae-v2` and the pixel CNN positive control. Promote the chosen one as a new Checkpoint; names are never reused.

## Check

- A table: candidates × carcheck (position / heading p95, PSNR where it decodes) × readout version 2 on val (gate cell, nose accuracy, Look Probes).
- Plus training time per candidate.
- Then a recommendation, with the user:
  - **(a)** one candidate passes thresholds version 2 on val: promote it, take its `test` verdict, and graduate `wam-v2` from the fog;
  - **(b)** none passes: bring the gap to the user before spending more.

## Comments

- Budget: the VAE recipe on Dataset v2 takes ≈ 155 min. Readout version 2 fit + val eval ≈ 12 min per Encoder (measured in [Readout version 2 in the harness](03-readout-version-2-in-the-harness.md): encoding 131 k Frames ≈ 7 min, head 2.5 min).
- The nose is a two-colour pattern that is random per Look (body and nose colours both random), and only a few pixels. A reconstruction loss weights it by its pixel share.
- Thresholds version 2 are set ([Readout threshold revision](04-readout-threshold-revision.md)). Report each candidate's fitted-vs-gate gap: a narrow fail with a small gap may mean the 8,000-step head under-reads it, and goes to the user (the budget is frozen). Nose accuracy is reported, not gated; lateral p99 ≤ 0.8 m needs it at ≈ 98.5 %.
- 2026-12-13, with the user: **signals**: render-time masks as loss weights (like the λ car region) and recorded actions (IDM) are allowed; no pose-label heads, because they'd train on the readout's own targets. **Pilots**: 4k-step warm-start fine-tunes of `vae-v2`, each followed by readout version 2 on val. **Round 1**: all four candidates: nose weight, longer (λ 30 control), higher λ (100), + IDM anchor, temporal JEPA + IDM. Script and queue: [prototypes/05-nose-encoder/](../prototypes/05-nose-encoder/). Data prefetch in worker processes takes throughput from 165 to ≈ 280 Frames/s (the renderer, 0.41 s / batch, was serial with the 0.38 s model step).
- `vae-v2`'s road axis is soft too (gate p95 16.6°, car axis 17.8°), so relative heading needs more than the nose.
- 2026-12-14, **round 1 results** ([RESULTS.md](../prototypes/05-nose-encoder/RESULTS.md)): no candidate is near thresholds version 2. Best lateral p95 2.1 m (JEPA), best rel. heading p95 20.6° (λ 100). Loss weighting barely moves the nose (86 → 89 %), and every VAE variant reads lateral at 0.62 m p95 even with the true direction, road axis ≈ 16°. The temporal JEPA has the best nose (91 %) and curvature ahead, but loses the offset (0.81 m p95). Outcome (b): brought to the user.
- 2026-12-14, with the user: **round 2**: VAE + action-conditioned forward prediction (reconstruction kept; predict the stop-grad μ grid at t + 6 from μ_t + actions + speed; weights 0.05 and 0.2, 4k warm-start), and a **64-channel VAE from scratch** (12k steps, a capacity test; readout through [readout_wide.py](../prototypes/05-nose-encoder/readout_wide.py)). Queue: [queue2.sh](../prototypes/05-nose-encoder/queue2.sh).
- 2026-12-14, **round 2 results** ([RESULTS.md](../prototypes/05-nose-encoder/RESULTS.md#round-2-2026-12-14)): forward prediction (0.05 / 0.2) and a 64-channel VAE from scratch land on the same plateau as round 1 (lateral p95 2.35–2.64 m, rel. heading p95 22–25°, nose 86–88 %). Capacity isn't the bottleneck. Eight label-free Encoders, one plateau; only the pose-trained pixel CNN (same 8 × 8 grid + gate head) reads the pose. Outcome (b) again: brought to the user.
- 2026-12-14, with the user: **round 3**. (1) `ft-seg`: a weak, local class-map target (each Latent cell alone predicts its 8 × 8 pixels' class: grass / kerb / road / body / nose, CE weights 1 / 2 / 1 / 10 / 30), render masks as targets, no pose labels; 4k warm-start, weight 0.1. (2) `sup16`: a **ceiling diagnostic, not a candidate**: the `vae-v2` encoder trained with the readout's gate head on Displaced Frames (pose labels), 10k steps, then frozen and read by the unchanged harness. It shows whether a 16 × 8 × 8 grid can pass thresholds version 2 at all. Queue: [queue3.sh](../prototypes/05-nose-encoder/queue3.sh).
- 2026-12-14, **round 3 results** ([RESULTS.md](../prototypes/05-nose-encoder/RESULTS.md#round-3-2026-12-14)): `ft-seg` (class-map target from render masks) stays on the plateau: lateral p95 2.86 m, rel. heading p95 21.7°, nose 82.2 %, though the road axis sharpens (12.5° p95). The ceiling `sup16` (pose-supervised, no decoder, 35 min) **passes thresholds version 2 on val**: lateral 0.222 / 0.503 m, rel. heading 8.3 / 15.6°, nose 99.8 %, train-Tracks ≈ gate. A 16 × 8 × 8 grid can carry the pose; no label-free signal tried puts it there. Outcome (b): brought to the user with the pose-supervision question.

### Resolution (2026-12-14)

Outcome **(b), closed with the user: stop and redraw.** No Encoder is promoted. All results are in [prototypes/05-nose-encoder/RESULTS.md](../prototypes/05-nose-encoder/RESULTS.md).

1. **No label-free Encoder passes thresholds version 2, and none comes close.** Nine recipes ran over three rounds, all warm-start fine-tunes of `vae-v2` except a 64-channel VAE from scratch: more λ, nose weight, IDM anchor, temporal JEPA + IDM, forward prediction, 4× channels and a class-map target from render masks. They land on one plateau in the gate cell: lateral p95 2.1–2.96 m, relative heading p95 20.6–24.7°, nose 79–91 %. The carcheck heading p95 stays at ≈ 38–44° wherever it decodes.
2. **Nothing gets memorised.** The fitted (train-Tracks) cell matches the gate cell for every candidate, so the 8,000-step head isn't under-reading a good Encoder. The pose simply isn't laid out readably in these Latents.
3. **The format, the capacity and the readout aren't the limit.** `sup16`, the pose-supervised ceiling diagnostic, passes on val (0.222 / 0.503 m, 8.3 / 15.6°, nose 99.8 %). `vae-z64` (4× channels) stays on the plateau. The gap is the training signal: in this world, with the car ≈ 7 × 4 px and its nose ≈ 15 px, only pose supervision gets the pose into the Latents.
4. **The rule from 2026-12-13 stands: no pose-label heads.** The user chose not to revise it. Neither "VAE + pose aux" nor promoting `sup16` was taken, and building `wam-v2` on a failing Encoder wasn't either. The plateau is the answer for this map's Encoder question.
5. **Consequence for the map.** The destination requires a frozen Encoder with a readout verdict on `test` before `wam-v2`, closed loop and the comparison, and that can't be met within the current scope. The changes that would plausibly help (zoom, an ego-centric crop, a bigger car) are world changes, which this map rules out of scope. The redraw goes to [Redraw the destination after the Encoder plateau](06-redraw-the-destination-after-the-encoder-plateau.md).

Training time per candidate: 26–30 min per 4k-step fine-tune (≈ 300 Frames/s with worker-process prefetch), `ft-jepa` 14 min, `vae-z64` 80 min, `sup16` 35 min. Each readout took ≈ 12 min. The runs are in `runs/proto-nose/` (gitignored). `test` wasn't touched.
