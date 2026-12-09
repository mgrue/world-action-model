# Interface contract for the follow-up model work

Labels: wayfinder:grilling
Status: open
Assignee:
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
