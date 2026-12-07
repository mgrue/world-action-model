# Step 10a JEPA encoder spec

Labels: wayfinder:map
Status: parked
Tracker: local markdown — tickets are files in `issues/`, each with `Parent: ../MAP.md`.
Ticket header fields: `Labels:` (wayfinder type), `Status:` (open/closed), `Assignee:` (empty = unclaimed — the claim), `Blocked by:` (ticket files; unblocked when all are closed).
Frontier = open, unblocked, unassigned tickets in `issues/`.

## Parked (2026-12-07)

Decided with the user: Step 10a stops here, without SPEC.md. **The fixed-Track world can't answer its question.** On one Track, position + episode colour predict every background patch, so every JEPA objective tried (EMA I-JEPA and its variants, frozen random target, SIGReg) learns the background and drops the car, the one unpredictable thing ([03](issues/03-architecture-and-objective.md), [09](issues/09-jepa-objective-that-keeps-the-car.md)). What keeps the car is inverse dynamics, which isn't a JEPA. A better encoder wouldn't move the Step 9 gates either: `wam-v1` gets the true pose as input and fails by drifting, not by misreading the picture.

The question moves to [world v2](../world-v2/MAP.md) (random Tracks, varied looks, no privileged State), where a JEPA has more to infer. There the likely form is an action-conditioned temporal predictor, with IDM as an anchor.

Carried forward:
- **The failure mechanism**, and that global collapse diagnostics (std, rank, SIGReg) miss it. SIGReg ran at rank 30.9 / 32 with the car fully dropped. The Pose readout catches it; car contrast misjudges IDM encoders.
- **The Pose readout** (MLP gates, ridge reported) and its `vae-v1` reference: 0.24 m / 1.7° p95, max 2.7 m / 15°.
- **An IDM-only encoder** as a v1 baseline, with prototype checkpoints in `prototypes/out/jepa_s8k_idmonly/` and `jepa_c30k_idmonly/` (`target.pt`, untracked). At 30k it is level with `vae-v1` on clean Frames (0.22 m / 2.3°, max 2.85 m / 14°) but less robust to the colour Probes than at 8k.
- **`PairSampler`, `IDMHead` and `sigreg`** in [`jepa_proto.py`](prototypes/jepa_proto.py).

Tickets 04–08 stay open, unclaimed and unworked. Unpark only if a fixed-Track encoder is needed again, e.g. as the v1 reference for world v2.

## Destination

**Revised 2026-12-06 ([A JEPA objective that keeps the car](issues/09-jepa-objective-that-keeps-the-car.md)):** no JEPA objective tried keeps the car on a fixed Track, so the destination is reopened. The encoder becomes a self-supervised, non-reconstructive encoder trained by **inverse dynamics** (IDM only), using recorded actions but no pose labels. Everything below about I-JEPA (EMA target, predictor, masking) is superseded; the interface contract, the Pose readout gate and the rest of the destination stand. Its name (`jepa-v1` no longer fits) is open; see Not yet specified.

`.scratch/step10a-jepa/SPEC.md`: a buildable spec for the PLAN.md §10a encoder **`jepa-v1`** (I-JEPA style: context encoder, EMA target encoder, predictor discarded after training, car-biased masking, no pixel reconstruction), trained on recorded Frames and promoted as a frozen Checkpoint. An agent must be able to implement it without follow-up questions. It **includes the interface contract** the later WAM switch and comparison rely on: feature-grid shape and per-channel normalisation, an `encode`/`load` API aligned with `wam.compressor` (no `decode`), Checkpoint card, and the linear probe as a reusable component that scores both `vae-v1` Latents and `jepa-v1` features.

PLAN.md check to satisfy, made measurable: "a linear probe on frozen features reads car x, y and heading" at the bar `vae-v1` set, plus "no collapse".

## Notes

- Domain: learning project, a toy world action model mirroring FLUX 3 Action (see `PLAN.md` §10a, `README.md`, explainers `docs/step4-vae.md`, `docs/step5-8-wam.md`, `docs/step9-closed-loop.md`). Builds on implemented Steps 1–9. The closest model is the Step 4 compressor: `.scratch/step4-vae/SPEC.md` and `MAP.md`, `src/wam/compressor.py`.
- Vocabulary follows repo-root `CONTEXT.md` (Frame, State, Latent, Checkpoint, Probe, Split, Run, …). New terms (e.g. JEPA feature grid, linear probe) are added there as tickets resolve. "Probe" already means a colour/Track world change; the linear probe needs a name that does not clash.
- Skills: `/grilling` + `/domain-modeling` for decision tickets, `/prototype` where a question needs measuring, research subagents for research tickets.
- Git: single local repo, **no branches**. Commit everything (incl. research under `research/`, throwaway prototypes under `prototypes/`) to `master`, with `Claim: <ticket> (Step 10a)` / `Resolve: <ticket> (Step 10a)` commits.
- Each ticket carries its own acceptance check (no separate testing ticket).
- Planning only: no encoder code in `src/` beyond throwaway prototypes in `prototypes/`.
- Scope decisions from charting: **I-JEPA** (each Frame alone, no temporal prediction); **no speed** in the probe (a single Frame cannot show it).
- Facts that constrain the encoder:
  - Frames: 64 × 64 × 3 uint8, re-rendered from stored States (`frame_dataset`, `FrameSampler` in `wam.compressor`); `data/step3-v1`, 6000 episodes × 301 Frames, train 4800 episodes. Fixed Track with per-episode colour jitter; the only moving thing is the car, ≈ 7 × 4 px (0.7 % of the image), red body + yellow nose. One 8 × 8-pixel patch = 5 × 5 m. Exact State of every Frame known (privileged labels for the probe and for car-biased masking).
  - `vae-v1` (`checkpoints/vae-v1/`): 8 × 8 × 16 Latent, per-channel normalised, 3.17 M params, ≈ 1 h 25 min training. It passed the Step 4 check through a **pose estimator on decoded pictures**: position p95 0.11 m / max 0.30 m, heading p95 ≈ 8° (bar: pos p95 ≤ 0.3, max ≤ 0.6 m; head p95 ≤ 10°, max ≤ 30°). No linear probe on its Latents exists yet.
  - WAM token layout (`src/wam/model.py` `patchify`): a Frame's grid is grouped 2 × 2 into 16 tokens; `vae-v1` gives 64 values per token, a 32-channel JEPA grid would give 128. Only the picture input/output layers widen.
  - Colour Probes `brown_grass`, `light_road`, `blue_car`, `no_kerb` already degrade `vae-v1` heavily; report-only here too.
  - Hardware: Apple M1 Pro, 16 GB, MPS; Python 3.14, torch 2.15, float32 eager, `num_workers=0`; seeded MPS runs bit-identical.
  - Conventions to reuse: `src/wam/` by concern, Runs under `runs/<kind>/<date>-<name>/`, Checkpoints under `checkpoints/<name>/` with `card.json` (code hash, provenance), never overwritten; CPU tests with tiny models < 60 s; CLI exit 0 = PASS.

## Decisions so far

<!-- one line per closed ticket -->
- [Linear probe on vae-v1 Latents](issues/01-linear-probe-on-vae-v1.md) — a linear readout can't read the car from `vae-v1` (ridge pos p95 1.45 m, head 22°) but a small MLP can (0.24 m, 1.7°); named **Pose readout**: the fixed MLP readout on the un-pooled grid gates, ridge is reported; same 65,536 train / 4096 eval Frames for both encoders
- [JEPA recipes at small scale](issues/02-jepa-recipes-at-small-scale.md) — I-JEPA defaults translate to 4 targets of 3×3–4×3 patches, a ~0.9-scale context minus the targets, LayerNorm'd EMA (0.996→1.0) targets and a predictor 96 wide, 4 deep; car bias must be partial (whole-car targets hide it from the context); collapse checks need across-Frame and car-contrast measures, because a fixed Track allows position-only features
- [Architecture and objective](issues/03-architecture-and-objective.md) — negative: every I-JEPA variant (car bias off/partial/full, Frame-variance hinge, slow EMA) drops the car; the 30k run ends at Pose readout 7.4 m / 176°. Kept: 8 px patches, ViT 192 × 6 + 192 → 32 head with the loss on it, predictor 96 × 4; car-biased masking ruled out. Destination kept: next is [A JEPA objective that keeps the car](issues/09-jepa-objective-that-keeps-the-car.md)
- [A JEPA objective that keeps the car](issues/09-jepa-objective-that-keeps-the-car.md) — IDM keeps the car, no JEPA objective does (EMA I-JEPA, frozen random target 0.55 m / 6.1°, SIGReg 12.8 m with ideal collapse diagnostics; an I-JEPA loss added to IDM adds nothing). Winner: **IDM only** (mean steer over a 6-Tick gap from two Frames' grids), 8k Pose readout MLP 0.19 m / 2.9°, ridge 0.66 m / 5.8°, max 3.8 m / 14°. Destination reopened as an inverse-dynamics encoder (user's choice); the loss sees Frame pairs, crossing the charting scope "each Frame alone". 30k confirmation (`c30k_idmonly`): MLP 0.22 m / 2.3°, max 2.85 m / 14°, level with `vae-v1` on the clean tier, but ridge (1.22 m) and the `no_kerb` / `brown_grass` Probes are 2–4× worse than at 8k: longer training overfits to the training look

## Not yet specified

- **Name of the encoder.** `jepa-v1` no longer describes it after [09](issues/09-jepa-objective-that-keeps-the-car.md) (e.g. `idm-v1`); also the map title, PLAN.md §10a wording and the WAM switch value `future_target=jepa`.
- **Fairness of the later comparison.** The IDM encoder was trained on recorded expert actions, the same signal the WAM learns to predict. Whether that advantage needs a control in the comparison map (e.g. a frozen-target encoder, which uses no actions).
- **Training data beyond on-Route Frames.** Whether JEPA (no pixel loss) needs more variety than `frame_dataset` gives (off-Route Frames, extra colour augmentation), e.g. for the colour Probes. Depends on what the architecture prototypes and probe show.
- **Reference numbers for the later comparison map.** Which `jepa-v1` diagnostics the comparison will want recorded on the card (e.g. probe on Probes, per-situation slices), beyond the gate itself.
- **Explainer.** A `docs/step10a-jepa.md` like `docs/step4-vae.md`; shape depends on what the spec ends up containing.

## Out of scope

- The WAM switch `future_target=vae|jepa`, training the JEPA-target world models, and the comparison runs (action gates, closed loop, imagined-future probes). A follow-up map once `jepa-v1` exists and passes its gate.
- V-JEPA / temporal prediction across Frames. Decided at charting: I-JEPA only.
- Probing speed: invisible in a single Frame.
- The pure JEPA world model with planning by search (PLAN §10a "Later, separate idea").
- Changing the simulator, dataset, `vae-v1` or `wam-v1`.
