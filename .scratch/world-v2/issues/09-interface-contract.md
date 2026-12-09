# Interface contract for the follow-up model work

Labels: wayfinder:grilling
Status: open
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
