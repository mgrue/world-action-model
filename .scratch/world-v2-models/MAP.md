# World v2 models: Encoders and WAMs on random Tracks

Labels: wayfinder:map
Status: open
Tracker: local markdown — tickets are files in `issues/`, each with `Parent: ../MAP.md`.
Ticket header fields: `Labels:` (wayfinder type), `Status:` (open/closed), `Assignee:` (empty = unclaimed — the claim), `Blocked by:` (ticket files; unblocked when all are closed).
Frontier = open, unblocked, unassigned tickets in `issues/`.

## Destination

An answer, with numbers, to: **can a WAM trained on world v2 drive held-out random Tracks from the Observation alone?** The Observation is three Frames, the Speed reading and the Instruction, with no State.

Done when these exist:

- a frozen Encoder Checkpoint trained on Dataset v2, with its readout verdict on `test`: **`vae-v2`**, the best label-free Encoder, its screen FAIL recorded as a finding;
- a WAM Checkpoint on that Encoder (the 194-Token model of world v2 SPEC §10), with its closed-loop gate verdict on the v2 `gate` set (robustness only if it passes); the closed loop is the judge, not the readout. Plus an attribution run, a WAM on the pose-supervised ceiling Encoder, because `wam-v2` fails offline;
- a comparison with the fixed-Track results (`vae-v1`, `wam-v1`: Step 4, Step 7, Step 9), written up in `RESULTS.md` here and in PLAN.md.

This is world v2 SPEC §17 ("Hand-offs to the follow-up map"). Charted with the user on 2026-12-10, with `vae-v2` as the first ticket. The destination wording is a charting assumption: revise it here if the first tickets change the question.

**Redrawn on 2026-12-14** in [Redraw the destination after the Encoder plateau](issues/06-redraw-the-destination-after-the-encoder-plateau.md): no label-free Encoder passes readout version 2, and pose labels stay ruled out, so the Encoder's screen no longer gates the route. The three-Frame Observation may settle the nose flip that the single-Frame readout can't.

## Notes

- Domain: learning project, a toy world action model mirroring FLUX 3 Action (`PLAN.md`, `README.md`, explainers in `docs/`). Builds on world v2 (PLAN.md Part 4, [map](../world-v2/MAP.md), [SPEC](../world-v2/SPEC.md)), implemented and certified (`python -m wam.certify`: PASS, `runs/certify/20261210-0824-certificate/`).
- **Unlike the earlier maps, this map trains models.** Tickets may run training and evaluation through the existing CLIs (`wam.compressor`, `wam.readout`, `wam.policy`, `wam.closedloop`). New code goes in `src/` with tests only when a ticket's resolution needs it; throwaway code stays in `prototypes/`.
- **Fixed interfaces.** The certificate's interfaces are not changed here (SPEC §16): Dataset v2, the Observation, the Encoder protocol, samplers, the readout harness and the closed-loop sets. The allowed changes are readout version 2 (recipe and thresholds, revised once together; recipe decided in [Readout recipe on random Tracks](issues/02-readout-recipe-on-random-tracks.md) and built in [Readout version 2 in the harness](issues/03-readout-version-2-in-the-harness.md)) and new Encoder `kind`s.
- Vocabulary follows repo-root `CONTEXT.md`.
- Skills: `/grilling` + `/domain-modeling` for decision tickets, `/prototype` where a question needs measuring.
- Git: single local repo, **no branches**. Commit to `master` with `Claim: <ticket> (world v2 models)` / `Resolve: <ticket> (world v2 models)` commits. Runs stay in gitignored `runs/`. Promoted Checkpoints are committed under `checkpoints/` and never overwritten; names are never reused.
- Each ticket carries its own acceptance check.
- Facts that constrain the work:
  - **Data.** Dataset v2 (`data/step3-v2`): 4,800 / 600 / 600 episodes × 300 Ticks, one Track per episode, val and test on held-out Tracks, the Look chosen at read time. Training reads `look="train"` only. Rendering runs at ≈ 15 k Frames/s with the background disk cache (`toycar.dataset cache`, train × `train` ≈ 0.94 GB).
  - **`vae-v1` on v2.** It reconstructs v2 val Frames at ≈ 16 dB PSNR (50 dB on v1). The carcheck finds no nose (heading p95 180°).
  - **The readout risk.** On v2 val, the readout on `vae-v1` is at the predict-0 baseline (lateral p95 2.20 m vs 1.91 m, relative heading p95 33.6° vs 29.6°). So is a lossless space-to-depth pixel Encoder (2.35 m, 16 k training Frames). Frames and labels are aligned (car centroid 0.07 m median from the label pose). So the flat MLP readout finds no car against random backgrounds unless the features isolate it. Gate (thresholds version 1, verdict on `test`): lateral p95 ≤ 0.25 m / p99 ≤ 0.5 m, relative heading p95 ≤ 8° / p99 ≤ 16°. Superseded by readout version 2 and thresholds version 2 (0.4 / 0.8 m, 13 / 24°), see Decisions.
  - **Step 10a.** On one fixed Track every JEPA objective tried dropped the car (0.7 % of the image). Inverse dynamics (IDM) kept it. Random backgrounds may push a reconstruction VAE the same way. An IDM anchor is the named fallback.
  - **Budget.** Apple M1 Pro, 16 GB, MPS. `vae-v1` trained in ≈ 84 min; the same recipe on Dataset v2 takes ≈ 155 min (161 Frames/s vs 304). The 194-Token WAM costs ≈ +40 min over `wam-v1`'s ≈ 3 h. A closed-loop gate run takes ≈ 46 min (+20 % on v2), robustness ≈ 3–3.5 h.

## Decisions so far

<!-- one line per closed ticket -->
- [vae-v2: the Step 4 VAE recipe on Dataset v2](issues/01-vae-v2.md) — the unchanged recipe (155 min on v2) keeps the car (decoder 0.52 m p95, 38 dB) but loses the nose (carcheck heading p95 40°, FAIL). The flat MLP readout stays at or below predict-0 (lateral p95 2.57 m vs 1.91 m), as on `vae-v1` and lossless pixels, so the readout recipe is the bottleneck. Outcome (c): not promoted, readout recipe ticket next; [results](prototypes/01-vae-v2/RESULTS.md)
- [Readout recipe on random Tracks](issues/02-readout-recipe-on-random-tracks.md) — direct lateral / relative-heading targets make every head memorise. **Decomposed targets read**: car axis, road axis, offset and nose, one joint conv head over the grid, with lateral and relative heading derived. On `vae-v2` val: lateral p50 0.23 m, rel. heading p50 6.6° (predict-0: 0.98 m / 15°). The pixel positive control reads 0.34 m / 12° p95, and v1 is kept (0.068 m / 2.5°). With the user: **readout version 2**, frozen once with thresholds v2; lateral gated with the predicted nose; [results](prototypes/02-readout-recipe/RESULTS.md)
- [Readout version 2 in the harness](issues/03-readout-version-2-in-the-harness.md) — built: `RECIPE` version 2 in `wam.readout`, `heads.pt` format 2, SPEC §11 / §16 amended. The flat MLPs reproduce version 1 bit for bit. Harness on val matches the prototype: `vae-v2` lateral p50 0.225 m, rel. heading p50 6.5°, nose 85.4 %; `vae-v1` on v1 0.067 m / 2.45° p95. Check 6 PASS. ≈ 12 min per Encoder; [results](prototypes/03-readout-v2/RESULTS.md)
- [Readout threshold revision](issues/04-readout-threshold-revision.md) — readout version 2 frozen with **thresholds version 2**: lateral p95 ≤ 0.4 m / p99 ≤ 0.8 m, relative heading p95 ≤ 13° / p99 ≤ 24°, ≈ 1.5× the pixel CNN positive control at 32k steps (0.246 m / 8.8° p95). A pass is a screen ("keeps the pose the pixels show"), checked against the 1.55 m Crash margin. Head budget stays 8,000 steps (16k / 32k don't help `vae-v2` or `vae-v1`; 32k memorises). Nose report-only (lateral p99 already needs ≈ 98.5 %). No IDM exclusion; [results](prototypes/04-readout-budget/RESULTS.md)
- [An Encoder that keeps the nose](issues/05-an-encoder-that-keeps-the-nose.md) — **no Encoder promoted.** Nine label-free recipes over three rounds (λ, nose weight, IDM, temporal JEPA, forward prediction, 64 channels, class maps from render masks) share one plateau: lateral p95 2.1–2.96 m, rel. heading p95 20.6–24.7°, nose 79–91 %. Fitted ≈ gate, so no under-reading. A pose-supervised ceiling (`sup16`, diagnostic only) passes (0.222 m / 8.3° p95), so the gap is the training signal. With the user: no pose labels, stop and redraw; [results](prototypes/05-nose-encoder/RESULTS.md)
- [Redraw the destination after the Encoder plateau](issues/06-redraw-the-destination-after-the-encoder-plateau.md) — stay in world v2: `wam-v2` on `vae-v2` (promoted, `test` verdict on record even as FAIL), closed loop as the judge; attribution on `sup16` only on a gate FAIL; SPEC §17 optionals out of scope
- [Promote vae-v2 with its test verdict](issues/07-promote-vae-v2-with-its-test-verdict.md) — `checkpoints/vae-v2` promoted (forced past the carcheck FAIL); readout version 2 on `test`: **FAIL**, lateral p95 2.77 m / p99 3.69 m, rel. heading p95 22.2° / p99 36.6°, nose 84.5 %, matching val; 0.62 m p95 with the true direction
- [wam-v2 on vae-v2](issues/08-wam-v2-on-vae-v2.md) — the Step 7 recipe unchanged (32k steps, ≈ 3 h 50): §9 offline gates **FAIL**, steer RMSE 0.54 (predict-zero 0.62, `wam-v1` with its State Token 0.063), commit 0.51, follow 0.69; promoted with `--force` as `checkpoints/wam-v2`. With the user: gate set only, attribution now
- [Closed loop for wam-v2](issues/09-closed-loop-for-wam-v2.md) — **gate FAIL**: 120 / 120 crashes (median 1.7 s, zero-steer 1.1 s), Pace 0.026, no robustness run. The steer ignores the pose (corr. with lateral 0.02) and follows the Direction prior. Nose flips aren't the cause (same steer whether the nose reads right or wrong). `wam-v1` (absolute State, one Track) also crashes 120 / 120, so it's no reference on v2; [results](prototypes/09-closed-loop-wam-v2/RESULTS.md)
- [A WAM on the pose-supervised Encoder](issues/10-a-wam-on-the-pose-supervised-encoder.md) — **both bottlenecks are real.** The same recipe on `sup16` steers with the Expert (corr. 0.63 vs 0.00) and survives 5× longer (median 8.5 s), but still fails offline (steer RMSE 0.41) and in the closed loop: 98 % crashes, mostly off the outside of arcs, with a lateral correction about ⅓ the Expert's. The destination's answer: **no**, not even with pose-readable Latents; [results](prototypes/10-wam-on-sup16/RESULTS.md)

## Not yet specified

Future tickets, to be filed as the frontier reaches them:

- (none: the comparison graduated to [Write up the comparison with the fixed-Track results](issues/11-write-up-the-comparison-with-the-fixed-track-results.md))

## Out of scope

- Changing world v2 (simulator, Tracks, Looks, Expert, Dataset v2, Observation, gates), except readout version 2 (recipe + thresholds, once).
- An on-board camera, a real R/C car, more than one car.
- The SPEC §17 optionals (the Track-count knee, the split `future_target` Encoder, the last-Action Observation ablation): multi-hour training jobs past the redrawn destination; the knee and the ablation are better asked once `wam-v2`'s verdict is known ([Redraw the destination after the Encoder plateau](issues/06-redraw-the-destination-after-the-encoder-plateau.md)).
- Pose-label training signals for the promoted Encoder (ruled out with the user, 2026-12-13 and 2026-12-14); `sup16` is used only as a diagnostic.
- A world v3 (zoom, ego-centric crop, a bigger car): a possible fresh effort, not charted now.
- Whether the remaining gap is the WAM recipe or the missing State, and a pretrained frozen Encoder: multi-hour training past this map's answer, charted with the user on 2026-12-15 as the side-track [World v2 WAM gap: recipe or State](../world-v2-wam-gap/MAP.md).
