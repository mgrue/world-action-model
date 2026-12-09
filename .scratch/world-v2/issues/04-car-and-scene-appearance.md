# Car and scene appearance

Labels: wayfinder:grilling
Status: closed
Assignee: mgrue
Blocked by: 02-research-random-tracks-and-appearance.md
Parent: ../MAP.md

## Question

What varies in how a Frame looks, and over which ranges?

- Car colours: body and nose sampled independently over a wide range, or a palette; the nose must stay distinguishable from the body so heading is readable (Step 1's requirement).
- Car shape: visual only (length / width / nose shape drawn, physics unchanged) vs physical (wheelbase, size and the Crash rule change too). Visual-only keeps Step 1 physics and the expert untouched.
- Scene: grass / road / kerb colours over wider ranges, optional simple textures or noise, kerb pattern.
- Held-out looks for testing: the four v1 colour Probes become in-distribution, so which new held-out variations (e.g. unseen hues, unseen car shape) measure generalisation.
- Interaction with `wam.carcheck`: the car-region mask compares the Frame with an empty-Track render (works for any look, given the episode's Track and render params); the pose estimator matches the episode's body and nose colours, so it assumes a two-colour car. Shape variety or textures may break it.

Check: written ranges per knob, a contact sheet of sampled looks, a held-out list, and a statement of what stays fixed (physics, camera, Frame size).

## Comments
- From 02 ([research 02](../research/02-random-tracks-and-appearance.md), Deliverable 2): sample colours wide (CarRacing-style) instead of jittering v1's, with contrast rules in ΔE (road vs grass, car vs both, nose vs body) instead of narrow ranges; per-episode lighting gradient and static low-frequency grass texture (the largest effects in Tobin 2017 / Tremblay 2018 ablations; image noise negligible); car shape visual-only, ±10 %; kerb stripes are pointless at 0.3 m ≈ ½ px. Proposed held-out: cyan car, magenta grass, white road, checker grass, very dim / very bright lighting, long or wedge-nosed car. The v1 colour Probes become in-distribution regression checks. Thresholds are proposals to tune here.

### Resolution (2026-12-09)

Prototype [`looks.py`](../prototypes/04-appearance/looks.py) (plus `contrast.py`, `carcheck_lit.py`) on ticket 03's Tracks. Ranges, numbers and contact sheets are in [RESULTS.md](../prototypes/04-appearance/RESULTS.md).

**Decided (with the user):**
1. **A Look varies colours, lighting and texture** (research 02's option, not colours only). Colours are drawn wide in HSV. Per-episode lighting is brightness × U(0.8, 1.2), white balance × U(0.93, 1.07) per channel, and a linear gradient of up to ±15 levels. Textures are static: grass flat / value noise / two-colour gradient at 50 / 35 / 15 %, road flat / fine noise at 70 / 30 %. There is no per-Frame noise. The background therefore becomes per episode (Track + Look), about 27 ms at sub-pixel level in the prototype. Reason: texture and lighting are the largest domain-randomisation effects, and a flat background is the shortcut that let Step 10a's objectives drop the car.
2. **Contrast rules on the lit colours** (after brightness × white balance), in ΔE76. A Look that fails is redrawn.
   - grass–road ≥ 20
   - body–road, body–grass ≥ 25
   - **nose–road, nose–grass ≥ 25** (new: without it, ≈ 7 % of Looks had a nose merging with the road, leaving the heading ambiguous by 180°)
   - nose–body ≥ 30

   The body thresholds stay at 25. The `dim` Probe tests the hard end.
3. **Car shape is visual only.** Drawn length and width × U(0.9, 1.1), nose fraction U(0.25, 0.45), a rectangle body and a rectangle nose, two colours, centred on the physical car's centre. Physics, the Crash rule and the Expert keep 4.4 × 2.5 m. The drawn car never moves a pose label.
4. **Held-out Look Probes:** `cyan_car`, `magenta_grass`, `white_road`, `checker_grass`, `dim`, `bright`, `wedge_nose`, `decor` (decor discs 2–4 m across, not research 02's 1–2.5 m). `long_car` is dropped: it sits 0.4 px past the training maximum. A Probe redraws its knob inside the held-out range until the contrast rules hold. The v1 colour Probes (`brown_grass`, `light_road`, `blue_car`, `no_kerb`) and the v1 default Look all lie inside the training ranges and become in-distribution regression checks.
5. **Held-out-Look set** for the {train, held-out} Tracks × {train, held-out} Looks table: a training Look plus one Probe, uniform over the eight, chosen by the Look seed. The same episodes give per-Probe rows. The episode count is for [Dataset v2](08-dataset-v2.md).
6. **Identity:** a **Look seed** + sampler version produce a **Look spec**: every drawn value (five colours, texture kinds and parameters, lighting, car shape, decor, the Probe if any) plus the Look seed, which seeds the texture noise. Episodes store the Look spec; readers never resample. The renderer becomes `render(Track spec, Look spec, State)`. Look seeds are independent of Track seeds, so any Look can sit on any Track.
7. **`wam.carcheck`:**
   - The empty-Track background renders with the episode's full Look (texture, decor, lighting).
   - The pose estimator classifies car pixels against the **lit** body and nose colours per pixel (brightness × white balance + gradient at that pixel). Raw colours fail under `dim`: 66 % readable against 99.8 %.
   - The unreadable-share rule stays at 1 % on training Looks (measured 0.3 %) and relaxes to 5 % on Look Probes.
   - Position thresholds don't apply on `wedge_nose`, where the estimator's 0.59 m centroid bias comes from the shape. That row reports heading only.

**Fixed:** physics and the physical car, the overhead camera over the whole 40 m × 40 m frame, Frame size and supersampling (64 × 64, 0.625 m/px, 4×), road half-width 2.5 m and kerb 0.3 m, a two-colour car.

**Check met:**
- Written ranges per knob and the contrast rules: [RESULTS.md](../prototypes/04-appearance/RESULTS.md).
- Contact sheets: [sampled Looks](../prototypes/04-appearance/out/sheet.png), [Probes](../prototypes/04-appearance/out/probes.png), [car close-ups](../prototypes/04-appearance/out/cars.png).
- The held-out list and the held-out-Look set rule are above.
- The fixed list is above.
- Measured:
  - 1.5 draws per Look; on lit colours, p1 contrast ≥ 26 for every car pair.
  - The carcheck estimator reads 99.7 % of training Frames and ≥ 98 % on every Probe (heading p95 ≤ 15°).
  - CONTEXT.md gains Look, Look spec, Look seed and held-out Look; Probe and Stress condition are updated.
