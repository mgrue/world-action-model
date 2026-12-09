# Compile SPEC.md

Labels: wayfinder:task
Status: closed
Assignee: mgrue
Blocked by: 01-track-relative-readout-on-v1-encoders.md, 02-research-random-tracks-and-appearance.md, 03-random-track-family.md, 04-car-and-scene-appearance.md, 05-expert-on-random-tracks.md, 06-what-the-model-observes.md, 07-track-relative-labels-and-readout.md, 08-dataset-v2.md, 09-interface-contract.md
Parent: ../MAP.md

## Question

Compile every resolved ticket into `.scratch/world-v2/SPEC.md`, structured like `.scratch/step1-simulator/SPEC.md` and `.scratch/step3-dataset/SPEC.md`, with each section linking its ticket and a closing list of clarifications made while compiling.

Check: an agent can implement world v2 from SPEC.md alone; every ticket is linked; no open questions remain.

## Comments
- From [09](09-interface-contract.md) (decided): it holds the model-facing API: Observation / Observer, the Driver privilege flag, the Encoder protocol, the `wam.data` samplers, the `wam.readout` harness, the closed-loop sets, the Pace-ratio gate and counterfactual Fork references. It also holds the changed-module table and a **hand-off certificate** (checks 1–7) that belongs in SPEC.md as the acceptance section. PLAN.md gets its new world v2 section once SPEC.md exists (map Notes).

### Resolution (2026-12-09)

[SPEC.md](../SPEC.md) written: 19 sections, every ticket (01–09) linked, the hand-off certificate as §16, and 28 clarifications in §18. PLAN.md gains **Part 4: world v2** (step 12).

**Decided while compiling (with the user):** the `slow` Saboteur uses **`v_cap` 4.5** on the v2 sets.
- With `v_cap` 5, as ticket 09 named, the mean Pace ratio is 0.844 (p5 0.81, p95 0.88) on 120 prototype Tracks, failing the 0.85 bar by only 0.006.
- `v_cap` 4.5 gives 0.765.
- The v1 sets keep 5.
- Script: [`prototypes/10-compile/pace_slow.py`](../prototypes/10-compile/pace_slow.py).

**Check:**
- **Implementable from SPEC.md alone.** A fresh agent that hadn't seen the tickets read SPEC.md against the code, earlier specs and prototypes, and raised 12 blocking questions. All 12 are answered in the spec (§18 C23–C28 and inline):
  - "fail exactly their gate" means Step 9's gate sets with laps → Pace;
  - absolute-pose labels for Displaced Frames;
  - `PublicSpec` for learned Drivers in `reset`;
  - IDM target statistics;
  - v1 reproduction tolerance;
  - `--sets v1` without Recoverable starts;
  - no fallback on a recording crash;
  - train-cell overlap;
  - the bounding box from the drawn car;
  - world-space textures for viewer resolutions;
  - golden v1 Frames written before the renderer changes;
  - the Legacy marker in Run directories;
  - the curvature-exclusion end for ccw.

  Everything else it cross-checked matched (constants, generator and Look draw order, lighting, label signs, Token count, seed blocks).
- **Every ticket linked** ✓.
- **No open questions remain.** The remaining fog (model work, training compute) lies past the destination and goes to the follow-up map (SPEC §17).
