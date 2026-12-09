# Car and scene appearance

Labels: wayfinder:grilling
Status: open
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
