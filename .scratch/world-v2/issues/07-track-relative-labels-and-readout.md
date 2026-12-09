# Track-relative labels and readout

Labels: wayfinder:grilling
Status: closed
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

### Resolution (2026-12-09, grilled with the user)

**Track-relative labels.** Pure functions of (Track spec, State, Direction); where they are stored or computed is [Dataset v2](08-dataset-v2.md)'s call. All are Privileged.

| Label | Unit | Definition | Use |
|---|---|---|---|
| lateral offset | m | signed distance from the **nearest Route** (`track.locate`'s choice, ties → outer), + = right of the episode's **Direction** of travel | readout **gate**; closed loop |
| relative heading | ° | θ − tangent of the travel direction at the projection, wrapped to (−180, 180] | readout **gate**; closed loop |
| branch | class | nearest Route's Branch inside the fork section, else `shared` | readout, reported |
| curvature ahead | 1/m | mean signed curvature over the next 10 m of the nearest Route in the travel direction, + = turning right | readout, reported; Frames within 10 m before the Fork (in travel direction) are excluded from its score |
| Station | m | unchanged | bookkeeping only, not a readout label |

Dropped: speed (the speed reading is in the Observation, no encoder needs to read it from Frames).

Decisions, in grilling order:
1. **Travel = the episode Direction**, not the car's nose: one definition for dataset, readout and closed loop; a turned-round car shows ≈ 180° (wrong way is a real closed-loop failure). On readout Frames (Expert driving, displacement ≤ ±30°) the two coincide, so no Frame is asked for something it can't show.
2. **Nearest Route**, not the Planned Branch's: observable, Driver-independent, and |lateral| equals the Crash rule's / Step 9's `dist_m` distance. The sign jump where the nearest Route switches lies either near the Fork (small) or > 5.5 m from both Branches (already a Crash).
3. **Label list** as above; curvature ahead is new and report-only — it tests whether an encoder keeps the road beyond the car, which an inverse-dynamics objective does not force on random Tracks.
4. **Gate cell: held-out Tracks × training Looks.** The other three cells of {train, held-out} Tracks × {training, held-out} Looks are reported, plus per-Look-Probe rows. Held-out Looks are not gated (no reference; Probes measure, they don't define the job). Readout training Frames come from train Tracks × training Looks only. All cells use off-line Frames.
5. **Thresholds (MLP readout, gate cell):** lateral p95 ≤ 0.25 m, p99 ≤ 0.5 m; relative heading p95 ≤ 8°, p99 ≤ 16°. ≈ 2× `vae-v1`'s displaced-v1 reference (0.11 m / 3.9°); 0.25 m ≈ 0.4 px and 1/6 of the 1.55 m Crash margin. IDM-only at its v1 level would fail heading (9–12°), deliberately. The bar may be **revised once** by the follow-up map after `vae-v2` is measured, then frozen.
6. **Closed loop:** `EpisodeRecord` gains per-Tick lateral, relative heading and curvature at the projection. Report-only metrics: **outward offset** on arcs (−lateral × sign κ, + = outside of the curve; mean and p95 over arc Ticks — `wam-v1`'s failure as a number), relative heading |p95|, signed lateral mean on straights. `dist_*` metrics carry over unchanged (= |lateral|). Gates unchanged. The laps gate's dependence on Route length is passed to [Interface contract](09-interface-contract.md).
7. **Report layout**, one table per encoder:

| cell | Frames | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) | branch acc. | curv. ahead p50 / p95 (1/m) | abs. pos p95 (m) | abs. heading p95 (°) |
|---|---|---|---|---|---|---|---|
| **held-out Tracks × training Looks (GATE)** | | | | | | | |
| train Tracks × training Looks | | | | | | | |
| train Tracks × held-out Looks | | | | | | | |
| held-out Tracks × held-out Looks | | | | | | | |
| per Look Probe ×8 (held-out Tracks) | | | | | | | |
| v1 colour Probes ×4 (regression) | | | | | | | |
| predict-0 / majority class (gate cell) | | | | | | | |

   Plus a ridge row on the gate cell (lateral / heading p95, reported) and a verdict line: PASS / FAIL, the four gate numbers vs bars, and the threshold version. The readout is a pure function of an encoder's Latent grid, so it can later score imagined future Latents (follow-up model work).

Check: label list with definitions and units ✓, gate with numbers ✓, report table layout ✓.
