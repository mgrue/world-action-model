# What the model observes

Labels: wayfinder:grilling
Status: closed
Assignee: mgrue
Blocked by:
Parent: ../MAP.md

## Question

What does a model get as input at each Tick, now that the absolute State is a training label only?

- Frame history: how many past Frames (speed and turn rate need at least two), at which spacing; how they enter the WAM (more obs tokens vs stacked channels) and what that costs in tokens.
- The car's own sensors, as on a real R/C car: last Action (always known), wheel speed (a wheel encoder), maybe yaw rate (an IMU). Which ones, and whether noisy.
- What stays privileged: State, Track parameters and track-relative labels are used only for training labels, readouts and evaluation, never as model input.
- Effect on Windows (Step 3), on the Step 9 closed loop (Drivers get Frames + sensors, not State), and on the reset (the model needs a short history at episode start).

Check: the observation definition (fields, shapes, history length), the Window layout change, and a list of the code paths that today pass State to a model.

## Comments
- From 02 ([research 02](../research/02-random-tracks-and-appearance.md), Q5): pixel world models commonly use a 3–4 Frame stack spaced 2–3 Ticks (DQN, DIAMOND); recurrence gives no systematic gain when a few Frames suffice (DRQN). Speed from Frame differences is coarse at 0.625 m/px, so a noisy wheel-speed reading is recommended. The last Action risks the copycat / inertia problem in imitation (Wen 2020, Codevilla 2019): include it only with input dropout and a closed-loop check.
- **Resolution (2026-12-07, grilled with the user).** The **Observation** at Tick t is three Frames, one speed reading and the Instruction. Nothing else.

  | Field | Shape | Definition |
  |---|---|---|
  | `obs_frames` | (3, 64, 64, 3) uint8 | Frames at t − 6, t − 3, t (oldest first). Missing history (t < 6) is the **Pre-history**, see below |
  | `speed_reading` | () float32 | v_meas = max(0, v · b · (1 + ε)); ε ~ N(0, 0.02) fresh every Tick, b ~ U(0.97, 1.03) once per episode; at Tick t only |
  | `instruction` | () int64 | unchanged (`outer` / `inner` / `any`, Null for guidance) |

  Decisions, in grilling order:
  1. **Speed from a wheel-speed sensor**, not from Frames. Frame differencing at 0.625 m/px gives ≈ 4.7 / 1.2 / 0.6 m/s p95 error at a 1 / 4 / 8-Tick gap (from a 0.22 m readout), too coarse for the expert's 1.5 m/s corner-speed gap. Research 02 agrees.
  2. **Three Frames at t, t − 3, t − 6**: each step shows ≈ 3 px / up to 9° at 10 m/s, above the encoders' ≈ 2.3° heading resolution; the 6-Tick span matches the IDM encoder's training gap. Frames are re-rendered from States, so the choice costs no storage and can change.
  3. **Past Frames enter the WAM as more observed-Frame Tokens**, 16 each at RoPE time −6 and −3, through the shared `frame_in`, so past, present and future Frames share one time axis. 194 Tokens (+20 %), ≈ +40 min on a `wam-v1`-sized run (3 h 04 min today). Fallback if training time binds: stack the three Latents per cell (162 Tokens, wider obs input).
  4. **No last Action, no yaw rate.** `physics.step_state` has no actuator state, so (x, y, θ, v) is the whole state: Frames + speed reading determine it. Yaw rate = v · tan(steer · 35°) / wheelbase is redundant; the last Action adds only the copycat shortcut (Wen 2020, Codevilla 2019). It may return as a model-work ablation, not in the Observation.
  5. **Speed reading**: defined as in the table; one **sensor Token** (`v_meas / 10` through a linear layer, time 0) replaces the State Token: 48 + 1 + 1 + 128 + 16 = 194 Tokens. Computed from the stored State and a per-episode seed when a Window is built (not stored), and by the same function in closed loop.
  6. **Pre-history**: for Ticks before 0, render the car as if it had coasted straight: same θ and v, moved back by v · DT · k along its heading (no Crash check, Frames only). Same rule for dataset Windows and closed-loop resets; every t ≥ 0 stays a valid Window start. On a tight curve the ghost car is up to ≈ 2 m off the true path at − 6.
  7. **The privileged line**: model inputs are the Observation only (commands and perceptions). State, Track parameters and seed, track-relative labels, Station, Branch, Planned Branch, **Direction** (inferred from the history) and look parameters are labels / readout / evaluation only. The Expert and the Saboteurs stay privileged (teacher and reference); every learned Driver gets the Observation only.

  **Window layout change** (Step 3 `Windows.__getitem__`): `obs_frame` (64, 64, 3) → `obs_frames` (3, 64, 64, 3); new `speed_reading`; `state` (State features) is no longer a model input and `state_raw` stays as a label; `actions`, `executed`, `perturbed`, `future_frames`, `instruction` unchanged. Index rule unchanged (Pre-history covers t < 6).

  **Code paths that pass State to a model today** (all must take the Observation instead):
  1. `toycar.dataset.Windows.__getitem__`: `"state": s.features()`, single `obs_frame`.
  2. `wam.train.render_batch` / `to_batch`: `"state"` batched to a tensor; `obs_frame` encoded alone.
  3. `wam.flow`: `loss`, `guided`, `euler`, `sample` thread `state` through to the model.
  4. `wam.model`: `STATE_DIM = 5`, `state_in`, the `"state"` Stream, `position_ids` (obs at time 0 only), `embed`, `stream_lengths`.
  5. `wam.policy.Policy.act(frame, state, instruction)` and `Policy.sample` (validates `state` shape (5,)).
  6. `wam.drive.PolicyDriver.act`: builds `states[r].features()`; needs a per-episode Frame history buffer, the speed reading and the Pre-history at `reset`.
  7. `wam.drive.Driver` protocol: `act(rows, frames, states, infos)` passes only the current Frame; `states` stays for the Expert, Saboteurs and metrics.
  8. `wam.evaluate.inputs`: State features and the single observed Frame for the gates.
  9. `wam.closedloop` interactive viewer: `driver.act([0], frame, [s], [i])` with one Frame.

  Not affected: the Expert (`toycar.expert`, privileged by decision 7), `wam.carcheck` and the Pose readout (State as labels), `wam.compressor` (encodes one Frame at a time).
