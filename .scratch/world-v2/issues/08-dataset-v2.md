# Dataset v2

Labels: wayfinder:grilling
Status: closed
Assignee: mgrue
Blocked by: 03-random-track-family.md, 04-car-and-scene-appearance.md, 05-expert-on-random-tracks.md, 06-what-the-model-observes.md, 07-track-relative-labels-and-readout.md
Parent: ../MAP.md

## Question

What does the v2 dataset contain, and how is it split?

- Number of Tracks and episodes per Track (informed by the research ticket); episode length.
- Splits: train Tracks, **held-out Tracks** (never seen in training) and held-out looks, so val / test measure generalisation; whether the v1 Track is included as a named member.
- Stored per episode: Track seed / parameters, render params, States, actions (clean / executed / perturbed), sensors, track-relative labels; Frames re-rendered on the fly as in v1.
- Size and time budget on the M1 Pro (recording, storage, rendering throughput); whether to pre-render Frames.
- Changes to `toycar.dataset` (format version, `frame_dataset`, `FrameSampler`, Windows with Frame history and sensors).

Check: the dataset definition with numbers, the split rule, the file format and its size, and the recording time measured on a prototype subset.

## Comments
- From 02 ([research 02](../research/02-random-tracks-and-appearance.md), Deliverable 3): draw a fresh Track per training episode (≈ 4800 at the v1 budget; Cobbe 2019's unbounded-levels regime), hold out ≈ 300 val and 300 test Tracks; estimated knee 300–1000 Tracks (unverified; measure with nested subsets 30 / 300 / 4800 at a fixed episode count). Report a 2 × 2 table {train, held-out} Tracks × {train, held-out} looks. `render._layout`'s `lru_cache(16)` won't cope with thousands of Tracks; precomputed backgrounds ≈ 0.4 GB for 5k Tracks.
- From [01](01-track-relative-readout-on-v1-encoders.md): Expert-driven Frames barely leave the line (lateral |p95| 0.21 m, rel. heading 3.5°), so the track-relative readout needs eval Frames with the car off the line: render-time pose displacement (U(±2 m), U(±30°) in the prototype) or recorded off-line driving. Decide which, and whether readout train Frames are displaced too.
- From [03](03-random-track-family.md) (decided): each episode stores a **Track spec** (≈ 590 B JSON) plus Track seed and generator version; readers build from the spec, never regenerate. Generation ≈ 89 ms per accepted Track (≈ 7 min for 4,800). The render cache must key on the spec (`TrackParams` no longer identifies a Track). Held-out Track = seed from a block never used in training; the blocks are this ticket's to set. The v1 Track and `wide_fork` exist as named specs.
- From [04](04-car-and-scene-appearance.md) (decided): each episode stores a **Look spec** (all drawn appearance values, plus the Look seed and sampler version; readers never resample). Look seeds are independent of Track seeds. The background is now per episode (Track + Look, with texture and lighting), about 27 ms at sub-pixel level in the prototype. The car is composited over sub-pixel background colours, so the render cache keys on (Track spec, Look spec), and the per-Track 0.4 GB background estimate no longer applies as stated. Held-out-Look set = a training Look + one of eight Look Probes, uniform; this ticket sets its episode count and the Tracks it sits on (train and held-out, for the 2 × 2 table). The v1 colour Probes are in-distribution regression checks.
- From [05](05-expert-on-random-tracks.md) (decided): the recorder draws **recoverable starts** (start redrawn unless the Expert's 3 s feasibility rollout succeeds on a Route; ≈ 0.2 % of draws on the family, 0 on v1 seeds 0–999). Any later expert crash stays a hard error, so the build itself certifies each Track as drivable. Expect ≈ 1.1 Fork Passages per 300-tick episode (v1: 1.3; lap p50 16.8 s), so fewer branch-commitment examples per episode than v1. Expert episodes run ≈ 0.25 s of CPU each on generated Tracks (pure Python, 900 ticks).
- From [07](07-track-relative-labels-and-readout.md) (decided): track-relative labels (lateral, relative heading, branch, curvature ahead) are pure functions of (Track spec, State, Direction); this ticket decides whether they are stored per Tick or computed on read. The readout needs off-line Frames in all four {train, held-out} Tracks × {training, held-out} Looks cells, plus per-Look-Probe and v1-colour-Probe eval sets on held-out Tracks; readout **training** Frames come from train Tracks × training Looks only. The gate cell is held-out Tracks × training Looks: size it so p99 is stable (≥ 4,096 eval Frames, as v1).

### Resolution (2026-12-09, grilled with the user)

Prototype [`record.py`](../prototypes/08-dataset/record.py) records a 180-episode subset in the decided format; the numbers are in [RESULTS.md](../prototypes/08-dataset/RESULTS.md).

**Dataset v2 (`data/step3-v2`, `FORMAT_VERSION = 2`):**

| | train | val | test |
|---|---|---|---|
| episodes | 4,800 | 600 | 600 |
| Tracks | 4,800 (one per episode) | 600 held-out | 600 held-out |
| Ticks per episode | 300 | 300 | 300 |

The Instruction and Direction follow `k mod 6`, as in v1.

Decisions, in grilling order:
1. **One Track per episode, in every split, at v1's size.**
   - val and test Tracks are held-out Tracks by construction.
   - Expect ≈ 5,300 train Fork Passages, against ≈ 6,200 in v1.
   - The Track-count knee (30 / 300 / 4,800 Tracks at a fixed episode count) is **not** built into Dataset v2. It's an optional separate recording owned by the follow-up map. The format allows it because `track_seed` is stored per episode.
2. **Every episode stores its Look specs; the reader chooses the Look.** Looks are render-only, so the Tracks × Looks table comes from the existing splits, with no extra recordings:

| | training Looks | held-out Looks |
|---|---|---|
| **train Tracks** | train split, `look="train"` | train picks, `look="heldout"` |
| **held-out Tracks** | val / test, `look="train"` (**gate cell**) | val / test, `look="heldout"` |

   Training code only ever requests `look="train"`, and a test asserts this.
3. **Readout Frames are Displaced Frames.**
   - Each one is the recorded State at (episode, Tick), moved δ_lat ~ U(±2 m) along the nearest Route's normal and turned δ_θ ~ U(±30°). The offsets come from stream `[episode seed, tick, 6]`.
   - Labels are computed at the displaced pose.
   - The same rule applies to readout training (train Tracks × `train` Look) and to every eval cell.
   - Displaced Frames are single Frames, with no history, and are used for the readout only. World-model and encoder training see recorded Frames.
   - Recorded off-line driving was rejected: uncontrolled distribution, extra recordings, and the thresholds would lose their calibration.
4. **Readout eval sets are paired rows.**
   - One fixed set of **4,096 (episode, Tick) eval picks** for val and one for test, spread evenly over episodes from a fixed stream recorded in the manifest.
   - Each pick is rendered under every Look:
     - `train`: the gate cell
     - `heldout`: held-out Tracks × held-out Looks
     - each of the 8 Look Probes forced: per-Probe rows, 4,096 Frames each
     - each of the 4 v1 colour Probes: read-time colour overrides on `train`
   - Train-Track cells use 4,096 picks from the train split, from a stream separate from readout training, rendered under `train` and under `heldout`.
   - About 15 cells × 4,096 Frames per encoder evaluation.
5. **Files.**
   - **`{split}.npz`:** v1's per-Tick arrays (`states`, `clean`, `executed`, `perturbed`, `planned_branch`, `station_m`, `branch`) and per-episode arrays (`k`, `seed`, `track_seed`, `look_seed`, `instruction`, `direction`, `start_route`, `length`, `start_redraws`, `frames_sha256` under `train`). `render_params` is dropped.
   - **`{split}_specs.jsonl`:** one line per episode, `{"track": <Track spec>, "looks": {"train": …, <8 Probe names>: …, "heldout": "<Probe name>"}}`.
   - **`manifest.json`:** as in v1. The generator version, Look sampler version, seed blocks, Track stride and eval pick streams replace `track_params`, `render_defaults` and `colour_jitter`.
   - **Computed on read, never stored:**
     - the track-relative labels (ticket 07's pure functions; one code path with Displaced Frames and closed loop; 0.04 ms per pose)
     - the speed reading
     - the Pre-history
     - Displaced Frames
6. **Rendering stays on the fly, with a background cache.**
   - A Frame is background(Track spec, Look spec) + the car patch, then lighting.
   - The **sub-pixel background is defined as uint8** (256 × 256 × 3), rounded after texture and before lighting, so the cache is the definition.
   - In memory: an LRU keyed by (episode, Look name), replacing `render._layout`'s `lru_cache(16)` on `TrackParams`.
   - Optional derived disk cache: `data/step3-v2/cache/bg_{split}_{look}.npy`, memory-mapped and shared by DataLoader workers (train × `train` is 0.94 GB). It's hash-checked and rebuilt when missing, and isn't part of the dataset's identity.
   - Eval Looks render without the disk cache.
   - Frames are not pre-rendered, which would take ≈ 22 GB.
7. **Seeds**, with every block disjoint from the others:
   - **Track:** the first accepted seed of `TRACK_BLOCK[split] + k · 100_000 + attempt`, including ticket 03's convex thinning.
     - Blocks: train `1e9`, val `2e9`, test `3e9`, closed loop `9e9`. Closed loop's own held-out Tracks are sized by [Interface contract](09-interface-contract.md).
     - Reaching 100,000 attempts is a hard error. The measured maximum was 3,326; the stride was raised from 10,000 after the prototype.
   - **Look:** `LOOK_BLOCK[split] + k`.
     - The 8 **Probe Looks are derived from the episode's own `train` Look**: Probe P's knob is redrawn inside its held-out range from stream `[look_seed, P]`.
     - `heldout` points at one of them, chosen uniformly by `[look_seed, 78]`.
     - A held-out-Look row therefore differs from the gate cell only in the Probe's knob.
     - Stored: 9 Look specs plus the pointer.
   - **Episode seed:** `SEED_BLOCKS[split] + k` as in v1. It drives the Expert, Bursts, the start (with recoverable-start redraws) and the speed-sensor bias.
8. **No v1-Track episodes in v2.**
   - The v1 Track and `wide_fork` remain named Track specs, usable for evaluation through the same render and closed-loop paths. Which closed-loop sets include them is for Interface contract.
   - `data/step3-v1` stays untouched.
9. **One code path; v1 is lifted on load.**
   - `open_dataset` accepts `format_version` 1 and 2.
   - A v1 episode becomes Track spec = the named v1 spec, and `train` Look = its v1 `RenderParams` as a Look spec: flat textures, identity lighting, default car shape. It has no Probe Looks; the v1 colour Probes stay read-time overrides.
   - **The renderer is held bit-identical to v1 for flat, unlit, default-shape Looks.** v1's stored `frames_sha256` checks this when a v1 dataset is opened.
   - v1 Windows come out in the v2 layout. `wam-v1` evaluation uses a legacy adapter: `obs_frames[-1]`, plus State features from `state_raw`.
10. **Reader API in `toycar.dataset`.** Batching, pair sampling, the readout harness and closed-loop sets are [Interface contract](09-interface-contract.md)'s.

    | Method | v2 |
    |---|---|
    | `track(i)` | built from the Track spec, cached by spec |
    | `look(i, name="train")` | `"train"`, `"heldout"`, a Look Probe, or a v1 colour Probe (override on `train`) |
    | `frames(i, ticks, look="train", displace=False)` | ticks < 0 give the Pre-history; `displace=True` gives Displaced Frames |
    | `labels(i, ticks, displace=False)` | lateral, relative heading, branch, curvature ahead (computed on read) |
    | `speed_reading(i, ticks)` | ticket 06's sensor, from State + episode seed |
    | `windows(horizon, future_frames, clean_future, look="train")` | ticket 06 layout (`obs_frames` (3, 64, 64, 3), `speed_reading`, `state_raw`; `state` removed) **plus `labels` at t** |
    | `frame_dataset(es, look="train", displace=False)` | single Frames for encoder and readout training |
    | `eval_picks(n=4096, stream)` | the fixed readout picks |

    `probe=` arguments are replaced by `look=`.

**Check met:**
- **Definition with numbers:** the split table, plus decisions 1, 2 and 4.
- **Split rule:** decisions 1, 2 and 7.
- **File format and size:** decision 5. Measured 17.9 kB npz + 8.2 kB specs per episode, **≈ 150 MB in total** (v1: 96 MB).
- **Recording time, measured on the 180-episode subset:**
  - ≈ 0.31 s CPU per episode (Track generation 154 ms, Expert 78 ms, background 42 ms, Frame hash 31 ms).
  - **Full set ≈ 4 min wall on 8 workers, 0.5 CPU-h.**
  - 0 start redraws, 0 crashes.
- **Reading, one core:**
  - background 29 ms
  - ≈ 15,000 Frames/s with a cached background (v1: ≈ 5,000)
  - ≈ 6,400 Displaced Frames + labels per second
- CONTEXT.md gains **Displaced Frame**. **Held-out Look** and **Split** are updated.
