# A Pose State Token switch

Labels: wayfinder:task
Status: closed
Assignee: mgrue
Blocked by:
Parent: ../MAP.md

## Question

Build the **Pose State Token** (CONTEXT.md) as a `ModelConfig` switch of the v2 WAM, off by default: one extra Token holding lateral offset, relative heading (cos, sin) and speed. In training it reads them from Dataset v2's Track-relative labels. In the closed loop, a Policy with the switch on runs as a **privileged Driver** that reads them from the episode's State and Info, labelled so in reports, like the legacy `wam-v1`.

AFK. New code in `src/` with tests; no GPU budget beyond a smoke run.

- The Token count goes 194 → 195. Check what depends on it (`wam.model` stream layout, `wam.policy`, `wam.closedloop`, cards, `certify`).
- The Track-relative labels per Tick of a Window: look for the readout's label path (`EpisodeSet.labels`) before writing a new one.
- Normalise the fields (lateral in m, speed in m/s) as the Speed reading is.

## Check

- Tests: switch off gives bit-identical behaviour; switch on adds one Token, trains, and refuses to run as a Learned Driver.
- A 200-step smoke Run on `sup16` with the switch on, and a short closed-loop smoke (a few `dev` episodes) that shows the privileged label.
- `python -m wam.certify` still PASSES (or the reason it can't run, and the checks run instead).

## Comments

### Resolution (2026-12-15)

The switch is `--set pose_token=true` (`ModelConfig.pose_token`, off by default). ≈ 0.5 GPU-hours, most of it the certify.

1. **Layout:** one Token after the sensor Token, at RoPE position (0, 0, 0), so 194 → 195 Tokens.
   - It holds `model.pose_features` = (lateral / 2.5 m, the road half-width; cos and sin of the relative heading; true speed / 10), through its own `Linear(4, d)` and adaLN modulation: +198k parameters (8,426,752 in all).
   - The conditioning input becomes (B, 5) = Speed reading ‖ pose features in the Speed reading's slot, as the legacy State did, so `flow.py` is unchanged.
2. **Training:** `train.render_batch(…, pose=True)` reads the Window's own labels (`labels.lateral_m`, `labels.rel_heading`) and the true speed (`state_raw[3]`); no new label path. Off, a batch still has no State in it.
3. **Policy:** `act(obs, pose=…)` is required with the switch and refused without it. `Policy.privileged` and `label` follow the switch; the label is "privileged (Pose State Token)". `promote` refuses such a Run.
4. **Closed loop:** `PolicyDriver` is privileged. It keeps each episode's Track and Direction from `reset` and computes the pose of the true States with `toycar.track.relative_labels`, the same function as Dataset v2's labels. Without the privileged States, both `reset` and `act` raise. Offline evaluation (`evaluate.inputs`) computes the same features at 0.07 ms per Window, against 28 ms for the Frames.
5. **Off is bit-identical:**
   - `ModelConfig.to_dict` leaves the key out, so configs and cards are unchanged.
   - Against HEAD's `model.py`, the same seed gives identical parameters, position ids and outputs in four configurations.
   - Side effect: `model.py` is watched (`policy.WATCHED`), so loading a promoted Checkpoint such as `wam-v2` now prints the "changed since it was trained" warning.

**Checks:**
- **Tests:** [`tests/test_wam_pose_token.py`](../../../tests/test_wam_pose_token.py), 9 tests; the full suite passes, 298 tests.
- **Smoke training:** `runs/wam/20261215-1048-smoke-sup16-pose`, 200 steps on `sup16`, 114 s, 195 Tokens. Verdict FAIL, as expected at 200 steps.
- **Closed-loop smoke:** `runs/drive/20261215-1100-smoke-sup16-pose`, 6 `gate` episodes (a plain `eval` has no `dev` option; only sweeps use `dev`). No verdict (not a gate run); `label` and `report.md` show "privileged (Pose State Token)". 6/6 crash, as expected for 200 steps.
- **Certify:** `python -m wam.certify` PASSES, 10/10 checks ([report](../../../runs/certify/20261215-1019-certificate/report.md)). Check 5 reproduces `wam-v1`'s offline numbers and its v1 closed loop exactly.
