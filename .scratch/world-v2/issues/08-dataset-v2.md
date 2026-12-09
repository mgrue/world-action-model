# Dataset v2

Labels: wayfinder:grilling
Status: open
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
