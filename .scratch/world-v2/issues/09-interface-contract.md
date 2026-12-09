# Interface contract for the follow-up model work

Labels: wayfinder:grilling
Status: closed
Assignee: mgrue
Blocked by: 06-what-the-model-observes.md, 07-track-relative-labels-and-readout.md, 08-dataset-v2.md
Parent: ../MAP.md

## Question

What do the follow-up encoder and WAM work rely on from world v2, and what changes in the existing code?

- Frame sampler and pair sampler (for IDM-style objectives) over many Tracks; car-region masks with varied looks.
- Windows: Frame history, sensors, Instruction, actions, future Frames; State features removed from the model input.
- The track-relative readout as a reusable component.
- Closed-loop evaluation (`wam.closedloop`): evaluation sets on held-out Tracks, Drivers that receive observations instead of State, gates unchanged in meaning.
- Back-compatibility: whether v1 code paths and Checkpoints keep working.

Check: API signatures, the list of changed modules, and a statement of what the follow-up map can assume.

## Comments
- From [04](04-car-and-scene-appearance.md) (decided):
  - The renderer becomes `render(Track spec, Look spec, State)`.
  - `wam.carcheck` renders the empty-Track background with the full Look and matches **lit** body / nose colours per pixel.
  - The unreadable-share limit is 1 % on training Looks and 5 % on Look Probes; there are no position thresholds on `wedge_nose`.
  - Probes split into Look Probes and geometry Probes.
- From [05](05-expert-on-random-tracks.md) (decided): closed-loop evaluation episodes start from **recoverable starts** (the same rule as recording), so no model is scored on a start the Expert itself can't survive. The start sampler is part of the contract: a pure function of (Track spec, seed, StartSpec).
- From [07](07-track-relative-labels-and-readout.md) (decided):
  - The track-relative readout is a reusable component: labels as pure functions of (Track spec, State, Direction); the readout a pure function of an encoder's Latent grid, so it can later score imagined future Latents. Gate: held-out Tracks × training Looks, lateral p95 ≤ 0.25 / p99 ≤ 0.5 m, relative heading p95 ≤ 8° / p99 ≤ 16°, revisable once after `vae-v2`; report table layout in the ticket.
  - `EpisodeRecord` gains per-Tick lateral, relative heading and curvature at the projection; closed-loop report adds outward offset on arcs, relative heading p95 and signed lateral mean on straights (report-only).
  - **Open for this ticket:** the laps gate (fractional laps ≥ 3.5) assumed the 88 m v1 Route; generated Routes are 90–106 m (p5–p95). Decide whether it stays in laps of each Track or becomes Progress in metres.
- From [08](08-dataset-v2.md) (decided):
  - **Dataset reader API:** `track`, `look`, `frames` (with Pre-history and `displace`), `labels`, `speed_reading`, `windows` (ticket 06 layout + `labels` at t), `frame_dataset`, `eval_picks`; `look=` replaces `probe=`. See the table in the resolution. This ticket owns everything model-facing on top of it: batching, the pair sampler for IDM-style objectives, the readout harness over the paired eval cells, and closed-loop sets.
  - Training samplers only ever request `look="train"`.
  - Rendering = a cached uint8 sub-pixel background per (episode, Look) + the car. The `FrameSampler` / car-region-mask path should reuse that background, not rebuild it per Frame (29 ms per build).
  - **Closed-loop Track seeds** come from block `9e9` with the dataset's stride rule. This ticket sets how many Tracks and episodes, and whether the named v1 / `wide_fork` Track specs join as report-only sets.
  - **v1 compatibility:** `data/step3-v1` opens through the same code. The renderer is held bit-identical to v1 for flat Looks, and `wam-v1` runs through a legacy adapter (`obs_frames[-1]` + State features from `state_raw`). This ticket lists which v1 Checkpoints and evaluations must keep running.

### Resolution (2026-12-09, grilled with the user)

The model-facing contract on top of [Dataset v2](08-dataset-v2.md)'s reader. Decisions, in grilling order:

1. **Laps gate → Pace ratio ≥ 0.85.**
   - Pace ratio = the mean over episodes of driver `progress_m` / clean-Expert `progress_m` on the same EpisodeSpec. `cmd_eval` already runs that Expert reference row.
   - Crashed episodes count with the progress they made before the crash.
   - On v1 it is the same bar as before (3.5 / 4.12 laps).
   - On generated Tracks the clean Expert does only 3.01 laps ([05](05-expert-on-random-tracks.md)), so the old bar would fail the Expert itself.
   - Fractional laps stays in the report but no longer gates. The other three gates (crashes ≤ 5 %, followed ≥ 95 %, balance 0.30–0.70) are unchanged.
2. **Closed-loop Evaluation sets.**
   - Every set uses held-out Tracks from block `9e9`, with one sub-block per set using the dataset stride rule.
   - Each episode draws its own Look from a closed-loop Look block. Episode k plays combination k mod 6.

   | set / condition | Tracks | Look | episodes | role |
   |---|---|---|---|---|
   | `gate` | one new held-out Track per episode | training-distribution | 120 | the 4 gates |
   | `dev` | own held-out Tracks | training-distribution | 60 (sweeps) | tuning |
   | robustness `none` | own held-out Tracks, shared by all conditions (paired) | training-distribution | 60 | reference |
   | `heldout_look` | same | the episode's `heldout` Look | 60 | report |
   | `offset_start`, `push`, `push_strong` | same | training-distribution | 60 each | report |
   | `train_tracks` | 60 train-split Tracks | their stored `train` Look | 60 | report: Track-generalisation gap |
   | `v1_track`, `wide_fork` | the named Track specs | training-distribution | 60 each | report |

   - One Track per gate episode, so the Wilson intervals hold. Clustering on fewer Tracks would understate them.
   - The v1 colour Probes leave the default robustness list but stay selectable.
   - `offset_start` poses must also pass the Expert's 3 s feasibility rollout (the recoverable-start rule).
   - Cost: gate ≈ 46 min + ~20 % for the extra Tokens; robustness 8 conditions, ≈ 3–3.5 h.
3. **The Observation is a type, and privilege is decided by construction.**
   - **New module `toycar.observe`:**
     - `Observation` (frozen): `frames` (B, 3, 64, 64, 3) uint8 at t − 6, t − 3, t; `speed` (B,) float32; `instruction` (B,) int64.
     - `Observer`, one per episode, with `reset(track, look, state, episode_seed)` (renders the Pre-history), `step(state)` (7-deep ring buffer) and `observation()`.
     - It uses the same `pre_history` and `speed_reading` functions as `Dataset.frames` / `Dataset.speed_reading`.
   - **`Driver.act(rows, tick, obs, privileged)`:**
     - Each Driver declares `privileged: bool`.
     - `run_episodes` passes `(states, infos)` only to privileged Drivers (the Expert, the Saboteurs, the shadow Expert). Learned Drivers get `None`.
   - **Policy:**
     - `Policy.act(obs: Observation, *, n_samples, n_steps, cfg_action, cfg_video, seed | noise, return_latents)`
     - `Policy.sample(obs_z (B, 3, C, 8, 8), speed (B,), instr (B,))`
   - **Legacy:**
     - A Checkpoint whose card lacks `"observation": "v2"` loads as `LegacyPolicy`: `obs.frames[:, -1]` + State features.
     - Its Driver is privileged, and reports label it "privileged (legacy State input)".
4. **`Encoder` protocol (new module `wam.encoder`).**
   - Fields: `name`, `card`, `device`, `kind`, `grid = (C, 8, 8)` (spatial size fixed, C free).
   - `encode(uint8 (…, 64, 64, 3)) → (…, C, 8, 8)` float32, normalised per channel with statistics over train Tracks × training-Look Frames.
   - `decode` is optional, behind `can_decode`. `wam.encoder.load(name)` dispatches on the card's `kind`, and `vae-v1` loads as `kind="vae"`.
   - Encoders are frozen under the WAM.
   - `ModelConfig.latent_channels` sets `PATCH_DIM = 4·C`; only `frame_in` / `frame_out` widen.
   - The WAM predicts future Frames in its Encoder's Latent space. Imagined futures from non-decoding Encoders are scored by the readout on Latents.
   - The contract guarantees one Encoder for both observation and future target. A split `future_target` is the follow-up map's call.
5. **Samplers (new module `wam.data`).**
   - Shared base:
     - seeded by `(seed, stream)`, with `get_state` / `set_state`
     - uniform with replacement over valid (episode, t) of the train split
     - asserts `look="train"`
     - uses the dataset's background cache
   - `FrameSampler(displace=False)` → `frames`, `car_mask`, `episode`, `tick`. With `displace=True` it returns Displaced Frames + `labels`, for readout training.
   - **`ClipSampler(offsets, actions=True)`** → `frames` (n, len(offsets), 64, 64, 3), `car_mask` per Frame, `executed` (n, span, 2), `speed_reading` per offset, `episode`, `tick`.
     - It replaces the prototype `PairSampler`: `offsets=(0, 6)` is the IDM pair.
     - The IDM target (normalised mean steer over the gap) is a helper on top.
   - `WindowSampler` is unchanged, over v2 Windows.
   - Car mask = the Frame differenced against the **lit** 64 × 64 empty-Track background, from the same cache (`carcheck`'s rule from [04](04-car-and-scene-appearance.md)).
6. **Readout harness (new module `wam.readout`).**
   - **`fit(encoder, ds, *, n_train=65_536, seed) → Readout`**
     - trains on Displaced Frames from train Tracks × `look="train"`, with a frozen Encoder
     - fits two heads on the un-pooled (C, 8, 8) grid: the MLP (gates) and ridge (reported)
     - targets: lateral, relative heading (sin / cos), branch (outer / inner / shared), curvature ahead, absolute x / y / cos θ / sin θ (report-only)
     - recipe carried over from the Step 10a Pose readout
   - **`Readout.predict(latents (N, C, 8, 8))`** is a pure function, so it can score imagined Latents. Saved with its Encoder's card hash, and refuses any other Encoder.
   - **`evaluate(encoder, readout, ds, split="test")`** renders the eval picks under every cell's Look (~15 × 4,096) and fills [07](07-track-relative-labels-and-readout.md)'s table and verdict line.
   - **`THRESHOLDS = {"version": 1, …}`**, which may be bumped to version 2 once by the follow-up map.
   - **CLI:** `python -m wam.readout eval <encoder> [--split val|test]` writes `runs/readout/<date>-<encoder>/` (`report.md`, `metrics.json`, heads); exit 0 = PASS.
   - `val` is for development; **the verdict is on `test`**.
7. **v1 Checkpoints are frozen reference artifacts.** They load, evaluate and reproduce their recorded numbers; nothing new is trained in the v1 shape.
   - `vae-v1` loads as an Encoder; `wam.compressor eval vae-v1` on `data/step3-v1` reproduces the Step 4 carcheck numbers.
   - `wam-v1` loads as a `LegacyPolicy`; `wam.evaluate` on `data/step3-v1` reproduces its offline Step 7 metrics.
   - `closedloop eval wam-v1 --sets v1` runs the old `gate` / `dev` / `robustness` specs on the v1 Track with v1 colour jitter. They keep the **old laps ≥ 3.5 gate** (Pace ratio printed alongside), so the run reproduces `runs/drive/20261105-1324-wam-v1`.
   - `wam-v1` also runs on the v2 sets as a privileged Driver. `wam.readout eval vae-v1` runs on v2 data.
   - Tests that assert State inputs (`test_wam_policy`, `test_wam_drive`, `test_wam_model`, `test_wam_train`) are rewritten to the Observation; each legacy path keeps one test.
   - **Not kept:** training a WAM with a State Token, and the Step 10a prototype IDM checkpoints.
8. **Counterfactual Fork references.**
   - For each Fork Window (offline) or replan near the Fork (closed loop), roll out the clean Expert for H Ticks from the true State, once committed to each Branch. The two steer curves are that Window's references.
   - They replace the pooled `fork_references(ds)`, which blurs across Fork geometries and would lower `commit` even for the Expert's own labels.
   - Cost ≈ 5 s for the 512 offline Fork Windows.
   - `COMMIT_R = 0.3` and the 0.90 gates are unchanged. Offline gates run on `val` (held-out Tracks × training Looks).
9. **Hand-off certificate.** These checks must pass on the implemented world v2 before the follow-up map relies on it:
   1. The clean Expert on the v2 `gate` set: PASS on all four gates, 0 crashes.
   2. The Saboteurs on the v2 `gate` set each fail exactly their gate:
      - `zero-steer`: crashes
      - `slow` with `v_cap` 5: Pace ratio
      - `wrong-branch`: followed
      - `always-outer`: balance
      - `averaged-fork`: crashes
   3. Observer parity: replaying recorded val episodes reproduces `windows()` Observations bit for bit (Pre-history and speed reading included).
   4. Fork-reference sanity: clean labels give `commit` ≥ 0.99 and `follow` = 1.0 on val.
   5. v1 reproduction (decision 7).
   6. A readout smoke run, `wam.readout eval vae-v1 --split val`, fills every cell.
   7. Privilege: a learned Driver receives `privileged=None`, and every training sampler asserts `look="train"`.

**What the follow-up map can assume.** The world v2 dataset, Observation, Encoder protocol, samplers, readout harness and closed-loop sets exist and pass checks 1–7. The follow-up map trains Encoders and WAMs against these interfaces without changing them. The only allowed changes are the one-time readout threshold revision (version 2) and adding new Encoder `kind`s.

**Changed modules:**

| module | change |
|---|---|
| `toycar.observe` (new) | `Observation`, `Observer`, `pre_history`, `speed_reading` |
| `toycar.env` | `reset(seed, StartSpec, track_spec, look_spec)`; recoverable-start sampler as a pure function of (Track spec, seed, StartSpec) |
| `toycar.render`, `toycar.track`, `toycar.dataset` | per tickets 03, 04 and 08 (`render(Track spec, Look spec, State)`, Track from spec, reader API) |
| `toycar.replay`, `wam.closedloop show` | drive an `Observer`; show the three observed Frames |
| `wam.encoder` (new) | `Encoder` protocol, `load` by `kind`; `wam.compressor` becomes the `vae` kind |
| `wam.data` (new) | `FrameSampler`, `ClipSampler`, `WindowSampler`; car masks from the lit background cache |
| `wam.readout` (new) | `fit`, `Readout.predict`, `evaluate`, `THRESHOLDS`, CLI |
| `wam.model` | 194-Token layout (ticket 06): past-Frame Tokens at RoPE −6 / −3, sensor Token instead of the State Token; `latent_channels` |
| `wam.flow`, `wam.train` | thread `obs_frames` + `speed` instead of `state`; `render_batch` encodes 3 + K Frames per Window |
| `wam.policy` | `Policy.act(obs)`, `Policy.sample(obs_z, speed, instr)`, `LegacyPolicy`, card field `"observation": "v2"` |
| `wam.drive` | `Driver.act(rows, tick, obs, privileged)`, `privileged` flag; `PolicyDriver` holds per-episode `Observer`s; `EpisodeRecord` gains lateral / relative heading / curvature per Tick ([07](07-track-relative-labels-and-readout.md)) and `progress_m` |
| `wam.closedloop` | v2 sets and conditions, Pace-ratio gate, `--sets v1`, counterfactual Fork references for Fork flips, report-only metrics from 07 |
| `wam.evaluate` | `inputs()` builds Observations; counterfactual Fork references; offline gates on `val` |
| `wam.carcheck` | lit-colour matching, 1 % / 5 % unreadable limits, Look / geometry Probes ([04](04-car-and-scene-appearance.md)) |

Check: API signatures ✓ (decisions 3–6), list of changed modules ✓, statement of what the follow-up map can assume ✓ (decision 9).

CONTEXT.md gains **Pace ratio**, **Encoder**, **Fork reference**, **Clip** and **Learned Driver**.
