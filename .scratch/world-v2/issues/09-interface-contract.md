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
