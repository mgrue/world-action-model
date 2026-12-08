# Track-relative readout on the v1 encoders

Labels: wayfinder:prototype
Status: closed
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

### Resolution (2026-12-08)

Prototype [`readout_rel.py`](../prototypes/01-readout/readout_rel.py), full tables in [RESULTS.md](../prototypes/01-readout/RESULTS.md). Same Frames and readout as Step 10a ticket 01 (one MLP per label group; abs numbers reproduce Step 10a). Lateral and relative heading are measured relative to the direction of travel. Two Frame sets: **recorded** (`data/step3-v1`) and **displaced** (car moved U(±2 m) along the road normal and turned U(±30°), train and eval).

Findings (MLP, clean, p95):
- **Recorded v1 Frames can't measure track-relative readout.** Relative heading is 3.3–3.6° for every encoder, the same as predicting 0 (3.5°); lateral predict-0 is 0.21 m. The Expert never leaves the line.
- **Displaced:** `vae-v1` lateral 0.11 m / rel. heading 3.9° (pos 0.40 m); IDM-only 0.23–0.25 m / 9–12°; frozen target 1.76 m / 29.5° = predict-0 (1.89 m / 29.3°), i.e. no relative heading.
- **Direct beats derived:** reading lateral directly is ~3× better than projecting the read x, y onto the Track (`vae-v1` 0.11 vs 0.32 m).
- **Colour Probes break it:** `brown_grass`, `light_road`, `blue_car` push lateral to 1.6–2.8 m (near predict-0) for every encoder; branch accuracy drops from > 99 % to 28–95 %.
- **Max is a noisy tail:** `vae-v1` lateral max 1.94 m vs p95 0.11 m.
- **Single Frame:** lateral, relative heading and branch are determined by one Frame; Station is readable on one Track (p95 0.26 m) but is a distance from that Track's Fork, so it means nothing across Tracks.

**Decided (with the user):** for [Track-relative labels and readout](07-track-relative-labels-and-readout.md):
- the readout **gates on lateral offset (m) and relative heading (°)**, travel-relative, read directly (not derived from x, y), at **p95 with p99 in place of max**;
- scored on Frames where the car is **off the line** (render-time displacement as here, or recorded off-line driving; [Dataset v2](08-dataset-v2.md) decides which);
- **branch accuracy and absolute pose** in image coordinates are reported only;
- **Station is not a readout label**: stored for progress and evaluation within a Track;
- reference bar: `vae-v1` on displaced clean Frames, lateral 0.11 m, relative heading 3.9° p95.

