# Track-relative readout on the v1 encoders

Labels: wayfinder:prototype
Status: open
Assignee: mgrue
Blocked by:
Parent: ../MAP.md

## Question

How well do the existing encoders capture the car **relative to the road**, as opposed to in absolute x / y?

- Labels per Frame from the stored State and `track.project`: lateral offset from the nearest Route centerline (m), heading relative to the Route tangent (deg), branch (outer / inner / shared), and Station.
- Score `vae-v1`, the Step 10a IDM-only encoder (`c30k_idmonly`, or the 8k `s8k_idmonly` until it finishes) and the frozen-target encoder, with the same MLP + ridge readout as Step 10a ticket 01 and the same 65,536 train / 4,096 eval Frames.
- Which of these labels a single Frame can determine (Station along a straight is visible; on random Tracks it has no meaning across Tracks).

Check: a table of lateral offset and relative heading errors (p50 / p95 / max) for each encoder next to their absolute-pose numbers, and a recommendation for which track-relative labels the readout in [Track-relative labels and readout](07-track-relative-labels-and-readout.md) should use. Cheap: no simulator change, existing Checkpoints only.

## Comments
