# Track-relative labels and readout

Labels: wayfinder:grilling
Status: open
Assignee: mgrue
Blocked by: 01-track-relative-readout-on-v1-encoders.md, 03-random-track-family.md
Parent: ../MAP.md

## Question

Which track-relative labels does world v2 store, and which of them gate an encoder?

- Labels: lateral offset, heading relative to the road, branch, Station (meaningful only within one Track), signed curvature ahead, speed (only with a Frame history).
- Readout: the Step 10a Pose readout (MLP gates, ridge reported) on track-relative labels instead of absolute x / y / heading; thresholds, max vs p99 (Step 10a's open problem with max errors).
- Whether absolute pose in image coordinates is still reported (it stays well-defined in pixels).
- Use beyond encoders: the same labels for closed-loop metrics (lateral drift, which caused `wam-v1`'s crashes) and for probing imagined futures later.

Check: the label list with definitions and units, the readout gate with numbers (informed by ticket 01), and the report table layout.

## Comments
- From [01](01-track-relative-readout-on-v1-encoders.md) (decided): gate on travel-relative lateral offset and relative heading, read directly, p95 + p99 (not max), on off-line Frames; branch and absolute pose reported only; Station not a readout label. Reference `vae-v1` (displaced, clean): 0.11 m / 3.9° p95; IDM-only 0.23 m / 9.2°; frozen target at predict-0. [RESULTS](../prototypes/01-readout/RESULTS.md).
- From [03](03-random-track-family.md) (decided): Station, laps, passages and Direction carry over unchanged to every generated Track (Fork at Station 0, symmetric Branches); road width is fixed, so lateral offset needs no per-Track normalisation; Route length varies 90–106 m (p5–p95), so a Station-based label would need normalising.
