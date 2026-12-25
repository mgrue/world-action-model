# Toy world action model: build plan

Goal: build a very small world action model from scratch, in simulation only, to understand the
full pipeline end to end. The design mirrors FLUX 3 Action (Black Forest Labs), with every
component shrunk to a toy that trains on a 16 GB Apple Silicon Mac.

Each step leaves something working that can be checked before moving on.

## Part 1: the world and the data

### 1. Simulated task
- 2D top-down car on a track, seen from a fixed overhead camera.
- Render 64 x 64 RGB frames with numpy or pygame.
- State: position, heading, speed. Action: steer, throttle.
- Deterministic physics: a seed reproduces an episode exactly.
- Make the car visually distinctive, with a marker on its nose so heading is readable.

**Check:** a human can drive the car with the keyboard and the rendering looks right.

### 2. Scripted expert
- Pure-pursuit controller following the track centerline.
- At least two distinct behaviors that are both sensible, for example:
  - "drive clockwise" vs "drive counterclockwise", or
  - "take the inner lane" vs "take the outer lane".
- These give instructions to condition on, and create situations where two different
  actions are both correct (the reason for using flow matching instead of regression).

**Check:** the expert completes laps reliably for every behavior.

### 3. Dataset
- Record a few thousand episodes: frames, states, actions, instruction label.
- Randomize start position, speed and minor visuals.
- Cut episodes into training windows:
  - 1 observed frame
  - the next 16 frames
  - the current state
  - the next 16 actions
  - the instruction

**Check:** plotting a window shows frames and actions that line up in time.

## Part 2: the model

### 4. Frame compressor (toy video VAE)
- Small convolutional autoencoder: 64 x 64 frame to an 8 x 8 grid of 16-channel latents.
- Train on recorded frames, then freeze it.

**Check:** reconstructions keep the car's position and heading clearly visible.

### 5. Instruction encoding
- With a handful of fixed instructions, use one learned embedding per instruction.
- Optional later: swap in a small pretrained text encoder for free-form wording.

### 6. Transformer with streams
- About 5 to 20 million parameters.
- One token sequence per window:
  - observed-frame latent tokens (clean)
  - one state token (clean)
  - one instruction token
  - future-frame latent tokens (noised)
  - action tokens, one per future step (noised)
- Separate input projection and output head per token type.
- Time position on every token, so action k and frame k line up.
- Noise level injected through adaptive layer norm (shift, scale, gate), as in the FLUX blocks.
- Start with one shared stack of blocks. Per-stream blocks can come later.

### 7. Flow-matching training

```
t      ~ distribution over [0, 1], one per window
x_t    = t * noise + (1 - t) * clean
loss   = mse(model(x_t, t, conditioning), noise - clean)
```

- Applied to future-frame latents and actions together.
- Weight the action loss up so a few action tokens are not drowned out by many video tokens.

**Check:** training loss falls for both streams; logged separately.

### 8. Sampler
- Start future frames and actions from pure noise.
- About 10 Euler steps along the predicted velocity.
- Read out the actions. Optionally decode the predicted frames to see what the model imagines.

**Check:** sampled action chunks look like the expert's on held-out windows.

## Part 3: close the loop and learn from it

### 9. Closed-loop evaluation in the simulator
- Each tick: feed current frame, state and instruction.
- Execute the first few predicted actions, then replan.
- Metrics: laps completed, crashes, instruction followed.

### 10. Experiments
- **Plain regression baseline:** predict actions directly with an MSE head. At a fork where both
  routes are valid it should average into the wall; the flow model should commit to one route.
- **No video loss:** drop the future-frame target. Does predicting the future help? With how much data?
- **Classifier-free guidance:** blank the instruction ~10% of the time in training; at sampling, push
  away from the unconditioned prediction and measure instruction-following.
- **Chunk length and replanning rate:** how far ahead can the model plan before execution drifts?
- **Small world changes:** change track color or shape and see what generalizes.
- **JEPA future targets:** swap the VAE for a self-supervised JEPA encoder and see whether
  predicting the *meaning* of future frames, not their pictures, helps the model drive.
  The transformer, flow matching, data, seeds, step count and gates all stay the same; only
  the frame encoder changes. Details in 10a.

#### 10a. JEPA encoder and comparison
- **Parked (2026-12-07):** on the one fixed Track, every JEPA objective tried learns the
  predictable background and drops the car; only inverse dynamics (not a JEPA) keeps it. The
  question moves to world v2 (random Tracks, varied looks, no privileged State). Findings in
  `.scratch/step10a-jepa/MAP.md`. The plan below is kept as written.
- **Encoder `jepa-v1`** (I-JEPA style, built like Step 4: its own spec, Checkpoint and explainer):
  - context encoder: small ViT over 8 x 8-pixel patches (64 tokens), 2D RoPE, width ~192,
    ~6 blocks; outputs an 8 x 8 grid of ~32 features per frame (the part we keep);
  - target encoder: slow EMA copy of the context encoder, sees the whole frame, no gradients;
  - predictor: narrow transformer that predicts the target features of hidden patches from the
    visible ones; discarded after training;
  - masking: hide a few rectangles per frame, at least half of them covering the car (its
    position is known from the State), so the features must encode the car;
  - loss: squared error to the target features at hidden patches; no pixel reconstruction.
- **Check (no decoder, so a probe instead of pictures):**
  - a linear probe on frozen features reads car x, y and heading: position ≤ 0.3 m p95 and
    heading ≤ 10° p95, the bar `vae-v1` passed;
  - no collapse: every feature channel keeps a non-trivial spread across frames (logged in training);
  - report only: the same probe on the colour-randomised Probe frames.
- **WAM switch** `future_target=vae|jepa`: future frames become JEPA feature grids, normalised per
  channel and grouped 2 x 2 into 16 tokens each, so the 162-token layout stays; only the picture
  input and output layers widen.
- **Runs to compare** (same seeds and recipe as `wam-v1`):
  - `wam-v1`: VAE observed frame, VAE future targets (baseline);
  - JEPA future targets, VAE observed frame (isolates the target);
  - JEPA for both observed frame and future targets;
  - optionally each with `video_stream=false`, to see whether imagining the future helps and
    whether that depends on the encoder.
- **Comparison:**
  - action gates (rmse, commit, follow, balance, two-sided) and closed-loop metrics, compared directly;
  - imagined futures: train the same kind of linear probe on `vae-v1` Latents too and score both
    models' futures with their own probe; `carcheck` on decoded pictures stays an extra for the VAE.
- **Open questions** for the spec: patch size (8 or 4 pixels), feature size, car-masking ratio,
  EMA schedule and collapse diagnostics, probe thresholds.
- **Later, separate idea:** a pure JEPA world model (V-JEPA 2-AC style) that rolls features forward
  for candidate actions and plans by search instead of flow matching. A much bigger project; only
  worth it if the encoder swap shows JEPA features help here.

### 11. Compare against the expert
- The scripted controller is the upper bound.
- The gap shows the cost of imitation, and makes the comparison with classical control concrete.

## Part 4: world v2

### 12. World v2: random Tracks, varied looks, perception instead of State
Step 10a found that on one fixed Track the background is fully predictable. Every JEPA
objective learned it and dropped the car. The WAM also got the true pose as an input, so a car-blind
encoder cost it little. World v2 changes the world, not the model. The buildable spec is
`.scratch/world-v2/SPEC.md`; its map is `.scratch/world-v2/MAP.md`.
- **Random Tracks:** one Track per episode from a seeded generator. Each Track is a closed loop
  of lines and arcs with 4–8 rounded corners and always one symmetric Fork, so the
  `outer` / `inner` / `any` test stays. Held-out Tracks for val, test and closed loop.
- **Looks:** per-episode colours, lighting and grass / road texture, and a visual-only car shape.
  Eight held-out Look Probes (unseen hues, dim / bright, checker grass, wedge nose, decor).
- **The model sees an Observation, not the State:** three Frames (t − 6, t − 3, t) and a noisy
  wheel-speed reading, plus the Instruction. The State, the Track and the Direction become
  training labels only. The WAM grows to 194 Tokens.
- **Track-relative labels:** lateral offset and heading relative to the road. They define an
  encoder readout gate (held-out Tracks × training Looks) and new closed-loop metrics.
- **Dataset v2** (`data/step3-v2`): 4,800 / 600 / 600 episodes, each on its own Track. Looks are
  chosen at read time, so one recording gives the whole Tracks × Looks table.
- **Closed loop:** gates on 120 held-out Tracks. A Pace ratio (≥ 0.85 of the clean Expert's
  progress) replaces the laps gate.
- **Check:** the spec's hand-off certificate. The clean Expert passes, each Saboteur fails exactly
  its gate, Observations match between dataset and closed loop, v1 results reproduce, and no
  learned Driver can see the State.
- **Build slices.** Each slice ends with its tests green and one commit on `master`. Slices
  2, 3 and 4 can run in parallel after slice 1, and slices 8 and 9 after slice 7.

  | # | Slice | Spec | Done when | Needs |
  |---|---|---|---|---|
  | 0 | v1 reference files | §15 | `tests/golden/render_v1.npz` written with today's renderer; the bit-identity test passes | — |
  | 1 | Tracks (`toycar.track`) | §2 | `test_track`: golden `ff-1` specs, JSON round trip, `Track(V1_TRACK)` equals today's Track, bad specs rejected, thinning stream, stride guard; ≤ 150 ms per Track | — |
  | 2 | Track-relative labels | §6 | `test_labels`: cw / ccw signs, \|lateral\| = centre-line distance, branch in and out of the Fork; ≤ 0.1 ms per pose | 1 |
  | 3 | Looks and renderer (`toycar.look`, `toycar.render`) | §3 | `test_look` (golden Look sets, contrast, held-out wedges, `heldout` χ²) and `test_render` (v1 bit-identity, cached = uncached); ≥ 10k Frames/s | 0, 1 |
  | 4 | Expert and Recoverable starts (`toycar.env`, `toycar.expert`) | §4 | `test_env`: `accept` redraws, 0 redraws on v1 seeds 0–99, `start_redraws`; `test_expert` unchanged | 1 |
  | 5 | Observation (`toycar.observe`) | §5 | `test_observe`: Pre-history geometry, speed-sensor statistics (parity waits for 6) | 3, 4 |
  | 6 | Dataset v2 format and code (`toycar.dataset`, `replay`, `drive`) | §7 | `test_dataset` on a tiny set (determinism, schemas, hash, Displaced Frames, `eval_picks`, Windows, v1 opens, cache rebuild); `Observer` parity | 2–5 |
  | 7 | Encoder and samplers (`wam.encoder`, `wam.data`, `compressor`, `carcheck`) | §8, §9 | `test_wam_data`; `vae-v1` loads as `Encoder(kind="vae")` | 6 |
  | 8 | Readout (`wam.readout`) | §11 | `test_wam_readout`: stub-Encoder fit / predict, card refusal, full table, verdict thresholds | 7 |
  | 9 | WAM on the Observation (`model`, `flow`, `train`, `policy`) | §10, §13 | 194-Token tests; one `LegacyPolicy` test per old State path; `wam-v1` offline Step 7 metrics to 1e-3 | 7 |
  | 10 | Closed loop v2 (`drive`, `closedloop`, `evaluate`, `fork_reference`) | §12, §13 | `test_wam_drive`, `test_wam_closedloop`; `closedloop eval wam-v1 --sets v1` reproduces Step 9 within tolerance | 4, 5, 9 |
  | 11 | Record and certify | §7.6, §16 | full Dataset v2 with 0 Expert crashes, `verify` passes, certificate checks 1–7 pass; results here | all |

- **Results (slice 11).** World v2 is implemented and certified. `python -m wam.certify` runs the §16
  certificate and writes `runs/certify/<date-time>-certificate/report.md`.
  - **Dataset v2** (`data/step3-v2`): 6,000 episodes × 300 Ticks, 150.5 MB, recorded in 223 s on 8 workers.
    It has 0 Expert crashes, 0 start redraws, and ≈ 590 Track attempts per accepted Track. 23.9 % of Tracks
    are concave, with K = 4–8 corners and Routes 80–120 m long. The eight held-out Probes are drawn
    713–797 times each, and 49.2 % of `any` Passages take the outer Branch. `verify` passes in 312 s.
  - **Certificate: PASS.**

    | Check | Result |
    |---|---|
    | 1 Clean Expert, v2 gate set | 0 / 120 crashes, Pace 1.000, followed 100 %, `any` outer 0.463 |
    | 2 Saboteurs | each fails exactly its gate set; `zero-steer` crashes 100 % (Pace 0.014), `slow` Pace 0.767, `wrong-branch` followed 33 %, `always-outer` outer 1.00, `averaged-fork` crashes 33 % (Pace 0.706) |
    | 3 Observer parity | 600 val episodes, 180,000 Observations identical to `windows()` |
    | 4 Fork references | clean labels: commit 1.000, follow 1.000 on 4,671 val Fork Windows |
    | 5 v1 reproduction | `vae-v1` carcheck (117 numbers) and `wam-v1` offline metrics (194 numbers) exact; `--sets v1` closed loop matches Step 9 exactly (37 crashes, 119 / 120 followed, 65 / 130 outer, 3.359 laps) |
    | 6 Readout smoke run | all 16 cells × 4,096 Frames filled |
    | 7 Privilege | learned Drivers get `PublicSpec`s and None in `reset` and `privileged=None` in `act`; samplers refuse every Look but `train` |

  - **Open risk for the follow-up map: the readout on v2.** `vae-v1` on v2 val reads no better than
    predicting zero. Lateral p95 is 2.20 m against 1.91 m, and relative heading p95 is 33.6° against 29.6°.
    `vae-v1` reconstructs v2 Frames at ≈ 16 dB PSNR, against 50 dB on v1. A lossless pixel Encoder
    (space-to-depth, 16 k training Frames) also stays at baseline (lateral p95 2.35 m). Frames and labels
    are aligned: the car's pixel centroid lies 0.07 m (median) from the label pose. So the flat MLP recipe
    finds no car against random backgrounds when the features don't isolate it. Whether the recipe can
    pass the gate at all is first shown by an Encoder trained on v2 (`vae-v2`), before the one-time
    threshold revision.
- **Next:** retrain encoders and WAMs on world v2 and compare them with the fixed-Track results
  ([map](.scratch/world-v2-models/MAP.md); first ticket: `vae-v2`, the Step 4 recipe on Dataset v2).
- **Side track: recipe, State or Encoder?** ([map](.scratch/world-v2-wam-gap/MAP.md),
  [results](.scratch/world-v2-wam-gap/RESULTS.md)). `wam-v2` on `vae-v2` crashes in all 120 `gate`
  episodes, and even the WAM on the pose-supervised `sup16` crashes in 98 %. On `sup16` the recipe was
  the larger gap: a bigger network (d=384, depth 12) at 64k steps and three DAgger rounds cut crashes to
  22.5 % (Pace 0.77), still a FAIL. The missing State is not the gap: given the exact pose, the WAM keeps
  the lane far better (0.06 m from the line) but crashes about as often (15 %) and still takes 18 % of
  Fork Branches wrong. For the label-free WAM the gap is the Encoder: the same recipe on `vae-v2` keeps
  only 4–6 % of the `sup16` gain (95.8 % crashes), and its steer ignores the lateral offset. A frozen
  pretrained Encoder (DINOv2 / DINOv3) failed the single-Frame readout: it finds the car but not which
  way it faces. With the WAM's three Frames, motion settles that: DINOv3 reads the nose 99.95 % right and
  the lateral offset to 0.43 m p95 (`vae-v2` 0.59 m, `sup16` 0.22 m from one Frame), the best label-free
  pose so far. A WAM on it still crashes in all 60 `dev` episodes, with no measurable gain over `vae-v2`
  (one seed, no DAgger), so a readable pose alone isn't enough. No WAM passes the `gate`. The side
  track is closed; another attempt would change what the WAM sees (a bigger or marked car, a higher
  resolution, or a view centred on the car).

## Budget and environment
- Steps 1 to 4: about a weekend.
- Steps 6 to 9: the core work, a few hundred lines of PyTorch.
- Runs on the Mac's GPU through PyTorch's Apple (MPS) backend.

## Reference code in flux-action
- `src/flux_action/processing/packing.py`: token packing, noising, loss.
- `src/flux_action/inference/sampling.py`: samplers and classifier-free guidance.
- `src/flux_action/models/transformer.py`: the multi-stream transformer.
- `examples/games/dataset.py`: a custom dataset plug for a game.
