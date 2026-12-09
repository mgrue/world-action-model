# World v2 spec: random Tracks, varied cars, perception instead of privileged State

Labels: wayfinder:map
Status: open
Tracker: local markdown — tickets are files in `issues/`, each with `Parent: ../MAP.md`.
Ticket header fields: `Labels:` (wayfinder type), `Status:` (open/closed), `Assignee:` (empty = unclaimed — the claim), `Blocked by:` (ticket files; unblocked when all are closed).
Frontier = open, unblocked, unassigned tickets in `issues/`.

## Destination

`.scratch/world-v2/SPEC.md`: a buildable spec for **world v2**, the simulator, expert and dataset changes that move the project from one fixed Track to a family of random Tracks, and from privileged State to perception. An agent must be able to implement it without follow-up questions. It covers:

- **Random Tracks that always keep a Fork** (two Branches, an Island, a Merge), generated from a seed, fitting the 40 m × 40 m frame, drivable by the expert.
- **Varied car and scene appearance**: car colours and shapes, road / grass / kerb looks.
- **Track-relative labels**: position along the Route, lateral offset, heading relative to the road, branch, instead of absolute x / y, both as the Pose readout and as evaluation labels.
- **What a model observes**: no absolute State. A short Frame history, plus whatever a real R/C car knows about itself (e.g. its last Action, wheel speed). State is a training-time label only.
- **Dataset v2** with held-out Tracks and held-out looks, so generalisation to unseen Tracks is measurable.
- **The interface contract** the follow-up model work relies on (frame sampler, Windows, readout, closed-loop evaluation sets).

Done when SPEC.md exists and the existing Step 1–3 code can be extended to it without follow-up questions.

## Notes

- Domain: learning project, a toy world action model mirroring FLUX 3 Action (`PLAN.md`, `README.md`, explainers in `docs/`). Builds on implemented Steps 1–9 and the Step 10a JEPA work ([map](../step10a-jepa/MAP.md)). Goes **beyond PLAN.md as written**: PLAN.md gets a new section once this map is charted through.
- Motivation, from Step 10a: on one fixed Track, Track position + episode colour predicts every background patch, so every JEPA objective tried dropped the car, the only unpredictable thing ([ticket 09](../step10a-jepa/issues/09-jepa-objective-that-keeps-the-car.md)). Random Tracks make the background something to infer, and car / scene variety targets the colour-Probe failures (`blue_car`, `light_road` break every encoder). Removing State from the model input makes perception matter: today the WAM gets the true pose as an input, so a car-blind encoder costs it little. These help but are not expected to fix the car-dropping on their own (the car stays 0.7 % of the image); an anchor like IDM likely stays part of the encoder recipe.
- **Decided at charting (with the user):** every random Track keeps a Fork. The branch-commitment test (`outer` / `inner` / `any`) stays the project's central check.
- **Assumption at charting:** the camera stays fixed and overhead, showing the whole 40 m × 40 m frame, like a ceiling camera over an R/C track. An on-board camera is out of scope.
- Vocabulary follows repo-root `CONTEXT.md`. Several entries change meaning ("There is exactly one Track"; State features with absolute x / y); tickets update CONTEXT.md as they resolve.
- Skills: `/grilling` + `/domain-modeling` for decision tickets, `/prototype` where a question needs measuring, research subagents for research tickets.
- Git: single local repo, **no branches**. Commit everything (incl. research under `research/`, throwaway prototypes under `prototypes/`) to `master`, with `Claim: <ticket> (world v2)` / `Resolve: <ticket> (world v2)` commits.
- Each ticket carries its own acceptance check (no separate testing ticket).
- Planning only: no changes in `src/` beyond throwaway prototypes in `prototypes/`.
- Facts that constrain world v2:
  - Track today (`src/toycar/track.py` `TrackParams`): a stadium of two straights (18 m) and two end arcs (R 7.5 m) with a symmetric fork on one straight (chord 18 m, bulge 6 m); road half-width 2.5 m, kerb 0.3 m; two Routes of lines + arcs; Station, laps and passages defined on them. Crash = any car corner > 2.8 m from both Routes.
  - Car 4.4 × 2.5 m (red body, yellow nose), kinematic bicycle at 15 Hz, V_MAX 10 m/s, lateral-accel clamp 8 m/s² (curve limits ≈ 6.2 m/s on R 4.9 m, ≈ 7.8 m/s on R 7.5 m); no reverse.
  - Frames 64 × 64 (0.625 m / px, 4× supersampled), whole frame visible; rendering ≈ 5,000 Frames/s on one M1 Pro core.
  - Expert (`toycar.expert`): curvature feed-forward + lateral / heading feedback on the Planned Branch's Route, curvature speed profile at a_lat_plan 5 m/s², DART-style steer bursts. Generic over Routes of lines and arcs, but tuned and validated (0 crashes in 12 k episodes) on one Track only.
  - Appearance today: per-episode colour jitter (brightness + channel offsets) on grass / road / kerb / body / nose; 4 colour Probes held out.
  - Dataset `data/step3-v1`: 6000 episodes × 301 Frames (train 4800); Windows of obs Frame + State features (x/40, y/40, cos θ, sin θ, v/10) + Instruction + 16 actions + future Frames.
  - WAM (`src/wam/model.py`): one State token from the 5 State features; 162 tokens; `wam-v1` fails closed loop by drifting outward on one arc (Step 9).
  - Hardware: Apple M1 Pro, 16 GB, MPS. More variety means more data and longer training; budget is a real constraint.

## Decisions so far

<!-- one line per closed ticket -->
- [Research: random tracks and appearance](issues/02-research-random-tracks-and-appearance.md) — no generator in the literature has a fork with an Island; proposed a Fork-first tangent polygon with arc fillets (prototype: 1000 valid Tracks in 17 s), wide colour sampling with contrast rules plus lighting and texture, a fresh Track per training episode with ≈ 300 + 300 held out, and a short Frame stack plus wheel speed; [findings](research/02-random-tracks-and-appearance.md)
- [What the model observes](issues/06-what-the-model-observes.md) — the Observation is Frames at t − 6, t − 3, t (past Frames as extra Tokens at RoPE time −6 / −3, 194 Tokens), one noisy wheel-speed reading (2 % jitter, ±3 % per-episode bias) as a sensor Token in place of the State Token, and the Instruction; no last Action or yaw rate (no actuator state, so they're redundant or a copycat shortcut); a straight-line coast Pre-history before Tick 0; State, Track, Direction and labels stay privileged, the Expert stays a privileged teacher
- [Track-relative readout on the v1 encoders](issues/01-track-relative-readout-on-v1-encoders.md) — recorded v1 Frames can't measure it (Expert never leaves the line); on displaced Frames `vae-v1` reads lateral 0.11 m / relative heading 3.9° p95, IDM-only ~2–3× worse, frozen target none, colour Probes break all; readout gates on travel-relative lateral + heading read directly at p95 / p99, on off-line Frames; branch and absolute pose reported only, Station not a readout label; [results](prototypes/01-readout/RESULTS.md)
- [A random Track family with a Fork](issues/03-random-track-family.md) — Fork-first tangent polygon: symmetric 3-arc Fork (b 5.5–7 m), 4–8 arc-rounded corners (R 4.5–12 m), fixed road width, six geometric checks (drivability left to the expert ticket); a Track is its stored **Track spec**, drawn from a Track seed + generator version; convex-only Tracks thinned to 0.2 for ≈ 25 % concave; 89 ms per Track; CONTEXT.md gains Track family / spec / seed / held-out Track; [results](prototypes/03-track-family/RESULTS.md)
- [Car and scene appearance](issues/04-car-and-scene-appearance.md) — a per-episode **Look**: wide HSV colours, lighting (brightness, white balance, gradient) and static grass / road texture; ΔE contrast rules on lit colours, including a new nose-vs-background rule; visual-only car shape; eight held-out Look Probes, with a held-out-Look set of one random Probe per episode; stored as a **Look spec** from an independent Look seed; `carcheck` matches lit colours; [results](prototypes/04-appearance/RESULTS.md)
- [The expert on random Tracks](issues/05-expert-on-random-tracks.md) — the Step 2 expert drives all 854 generated Tracks unchanged (0 crashes / 0 wrong-branch, clean and noisy), so no expert change and no Track rejection; the only failures were unrecoverable start poses (outside a tight corner), which v1 also has, fixed by **recoverable starts** (redraw unless the Expert's 3 s feasibility rollout succeeds on a Route) for recording and closed-loop evaluation; 0 redraws on v1; ≈ 1.1 Passages per 20 s episode; [results](prototypes/05-expert/RESULTS.md)
- [Track-relative labels and readout](issues/07-track-relative-labels-and-readout.md) — labels relative to the episode Direction and the nearest Route: lateral (m), relative heading (°), branch, curvature ahead 10 m (report-only); readout gates on held-out Tracks × training Looks at lateral p95 ≤ 0.25 / p99 ≤ 0.5 m, heading p95 ≤ 8° / p99 ≤ 16° (revisable once after `vae-v2`), other Track × Look cells and Probes reported; closed loop gains report-only outward offset on arcs, heading p95 and straight-line bias, gates unchanged
- [Dataset v2](issues/08-dataset-v2.md) — `data/step3-v2`: 4800 / 600 / 600 episodes × 300 Ticks, one Track each (val / test on held-out Tracks); every episode stores its Track spec and 9 Look specs (training + 8 Probe Looks derived from it, `heldout` points at one), the reader picks the Look, so the Tracks × Looks cells and per-Probe rows are paired renders of 4,096 fixed eval picks; readout uses render-time **Displaced Frames**; labels, speed reading and Pre-history computed on read; npz + specs jsonl ≈ 150 MB, recorded in ≈ 4 min on 8 workers; on-the-fly rendering over a uint8 background cache (≈ 15 k Frames/s); no v1-Track episodes, but v1 data opens through the same code with a bit-identical renderer; [results](prototypes/08-dataset/RESULTS.md)
- [Interface contract for the follow-up model work](issues/09-interface-contract.md) — **Pace ratio** ≥ 0.85 (vs the clean Expert on the same episode) replaces the laps gate; closed-loop sets on held-out Tracks (gate 120 episodes, one Track each; robustness adds `heldout_look`, `train_tracks`, `v1_track`, `wide_fork`); an `Observation` type with Drivers flagged privileged or not (learned Drivers never see State; `wam-v1` runs as a labelled privileged legacy Driver); an `Encoder` protocol (8 × 8 × C, optional decode, frozen); `FrameSampler` / `ClipSampler` / `WindowSampler` on the train Look only; a `wam.readout` harness (verdict on `test`); counterfactual Expert Fork references; v1 Checkpoints reproduce their recorded numbers; a 7-check hand-off certificate

## Not yet specified

- **Follow-up model work.** Which encoders and WAMs get retrained on world v2 (a `vae-v2`, the IDM encoder, an action-conditioned temporal JEPA), and the comparison with the fixed-Track results (`vae-v1` / `wam-v1` stay runnable as frozen v1 references, per [Interface contract](issues/09-interface-contract.md)). A separate map once this spec exists.
- **Compute budget.** Whether world v2 still trains on the M1 Pro in reasonable time, or the follow-up assumes faster hardware. (The data side is cheap, per [Dataset v2](issues/08-dataset-v2.md): about 4 min to record and about 15 k Frames/s to render with a cached background. Closed-loop evaluation, per [Interface contract](issues/09-interface-contract.md): a gate run ≈ 46 min + ~20 %, robustness ≈ 3–3.5 h per Policy. The open part is training.)

## Out of scope

- Training any model on world v2 (follow-up map).
- An on-board (first-person) camera, perspective rendering, lighting or shadows.
- A real R/C car or real camera.
- Changing the physics model, except where car-shape variety forces it (decided in the appearance ticket).
- Multiple cars, obstacles, more than one Fork per Track.
