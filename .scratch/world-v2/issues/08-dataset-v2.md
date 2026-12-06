# Dataset v2

Labels: wayfinder:grilling
Status: open
Assignee:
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
