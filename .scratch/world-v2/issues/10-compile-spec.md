# Compile SPEC.md

Labels: wayfinder:task
Status: open
Assignee: mgrue
Blocked by: 01-track-relative-readout-on-v1-encoders.md, 02-research-random-tracks-and-appearance.md, 03-random-track-family.md, 04-car-and-scene-appearance.md, 05-expert-on-random-tracks.md, 06-what-the-model-observes.md, 07-track-relative-labels-and-readout.md, 08-dataset-v2.md, 09-interface-contract.md
Parent: ../MAP.md

## Question

Compile every resolved ticket into `.scratch/world-v2/SPEC.md`, structured like `.scratch/step1-simulator/SPEC.md` and `.scratch/step3-dataset/SPEC.md`, with each section linking its ticket and a closing list of clarifications made while compiling.

Check: an agent can implement world v2 from SPEC.md alone; every ticket is linked; no open questions remain.

## Comments
- From [09](09-interface-contract.md) (decided): it holds the model-facing API: Observation / Observer, the Driver privilege flag, the Encoder protocol, the `wam.data` samplers, the `wam.readout` harness, the closed-loop sets, the Pace-ratio gate and counterfactual Fork references. It also holds the changed-module table and a **hand-off certificate** (checks 1–7) that belongs in SPEC.md as the acceptance section. PLAN.md gets its new world v2 section once SPEC.md exists (map Notes).
