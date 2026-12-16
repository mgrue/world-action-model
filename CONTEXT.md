# Toy world action model

A learning project: a tiny simulated car world and a toy FLUX-3-Action-style model that learns to drive it from demonstrations.

## Simulated world

**Track**:
One drivable world: two Routes and the road surface around them, inside the 40 m × 40 m frame. Each episode plays on one Track. World v2 draws them from the Track family; the stadium used through Step 10a is the **v1 Track**.
_Avoid_: map, circuit, level

**Track family**:
The Tracks the world v2 generator can draw: one symmetric Fork, then a loop of 4–8 corners rounded with arcs (R ≥ 4.5 m), fixed road width, passing the Track checks.
_Avoid_: track distribution, levels

**Track spec**:
The stored geometry that fully defines a Track: the Fork pose, the Fork's chord and bulge, and the list of lines and arcs from the Merge back to the Fork. Datasets and replays store it; readers never regenerate.
_Avoid_: track params (v1's `TrackParams` is one way to build a spec)

**Track seed**:
The integer the generator turns into a Track spec, together with the generator version. Provenance only.

**Held-out Track**:
A Track whose seed comes from a seed block never used in training.

**Route**:
One closed centerline through the Track, made of straight segments and circular arcs. There are two: the **outer route** and the **inner route**, identical except between the Fork and the Merge.
_Avoid_: path, lane, line

**Fork**:
The point where the outer and inner Routes split. **Merge** is the point where they rejoin.
_Avoid_: junction, split

**Branch**:
The part of a Route between the Fork and the Merge; the outer branch bulges outward, the inner branch into the infield.

**Island**:
The off-road area enclosed between the two Branches.

**Road surface**:
Every point within half the road width of either Route's centerline.
_Avoid_: track (when meaning the asphalt)

**Track units**:
Metres in a fixed 40 m × 40 m world, origin top-left, x right, y down; resolution-independent — pixels exist only after rendering.
_Avoid_: pixels (for world positions)

**Frame**:
One rendered 64×64 RGB image of the whole Track from the fixed overhead camera.
_Avoid_: screenshot, observation (when meaning the image alone)

**Look**:
How one episode appears, apart from its Track geometry: grass, road, kerb, car body and nose colours, lighting, grass and road texture, and the drawn car shape. Static over the episode. v1 had a fixed Look with per-episode colour jitter; world v2 draws a wide Look per episode. The drawn car shape never changes the physical car.
_Avoid_: render params, skin, theme, colour jitter (v1 only)

**Look spec**:
The stored values that fully define a Look, including the Probe applied, if any. Episodes store it; readers never resample.

**Look seed**:
The integer the Look sampler turns into a Look spec, together with the sampler version; it also seeds the texture noise. Independent of the Track seed, so any Look can sit on any Track.

**Held-out Look**:
A Look with exactly one Look Probe applied; never in training. In world v2 each episode's held-out Look is its own training Look with one Probe's knob redrawn, so the two differ only in that knob.

## Car and control

**State**:
The car's canonical physical state (x, y, θ, v): position in Track units, heading angle, speed. Fully determines the next State given an Action.
_Avoid_: observation, pose (when speed is included)

**State features**:
The model-facing encoding of a State: (x/40, y/40, cos θ, sin θ, v/10).
_Avoid_: state vector (ambiguous)

**Action**:
One tick's command [steer, throttle], each in [-1, 1].
_Avoid_: control, input, command

**Tick**:
One simulation step at 15 Hz: one Action applied, one State update, one Frame rendered.
_Avoid_: frame (when meaning time), step (when ambiguous)

**Crash**:
The event of any car corner leaving the road surface plus kerb (more than 2.8 m from both Routes); it ends the episode.
_Avoid_: collision, off-track (as a noun)

## Episode bookkeeping

**Station**:
Distance in metres along a Route from the Fork, increasing clockwise, in [0, Route length); identical on both Routes outside the Branches.
_Avoid_: arc length, position (for this scalar)

**Direction**:
The travel sense an episode is meant to follow: clockwise (cw, Station increasing) or counterclockwise (ccw).
_Avoid_: orientation, heading (heading is the car's angle)

**Progress**:
Distance accumulated along Station in the episode's Direction; negative when driving the wrong way.

**Lap**:
One full Route length (88 m) of accumulated Progress.

## Expert and instructions

**Instruction**:
The per-episode command the driver follows: `outer`, `inner` or `any`. It picks which Branch to take at every Passage. It does not include Direction, which comes from the start pose.
_Avoid_: command, task, goal

**Null Instruction**:
The model-side placeholder `null` that stands for "Instruction withheld": swapped in for a fraction of training Windows and used for the unconditioned pass of classifier-free guidance. Never in the data; distinct from `any`, which is a real Instruction.
_Avoid_: empty instruction, `any` (when meaning withheld)

**Passage**:
One traversal of the fork section, from entering it at one end (the Fork or the Merge) to leaving it at the other.
_Avoid_: fork crossing, branch visit

**Planned branch**:
The Branch the expert intends to take on its current or next Passage: the Instruction itself for `outer`/`inner`, or a fair coin for `any`, drawn at reset and on each exit from the fork section.

**Expert**:
The scripted driver that follows an Instruction using privileged State and Info (never Frames). It produces a clean Action (the label) and an executed Action (clean plus noise).
_Avoid_: oracle, teacher, autopilot

**Burst**:
A short triangular steering perturbation the Expert adds to the executed Action (never to the label) so the data shows recoveries.
_Avoid_: noise (when meaning one perturbation event), jitter

**Recoverable start**:
A start pose from which the Expert's feasibility rollout (clean control law, 3 s, no Crash, within 2.5 m of the Route) succeeds on at least one Route. World v2 redraws any other start from the same seeded stream, both when recording and in closed-loop evaluation; every v1 start on seeds 0–999 already is one.
_Avoid_: safe start, valid start (a valid start is only one that is not already a Crash)

## Dataset

**Split**:
One of the disjoint episode sets `train`, `val`, `test`, each recorded from its own seed block. Episodes are assigned to Splits whole; windows of one episode never appear in two Splits. In world v2 each episode has its own Track, so `val` and `test` are on held-out Tracks; Looks are chosen when Frames are rendered, not by Split.
_Avoid_: fold, partition

**Window**:
One training example cut from an episode at tick t: the observed Frame and State at t, the Instruction, the next H expert actions (clean labels) and the H Frames they cause (action k ↔ future Frame k). H = 16 by default.
_Avoid_: sample, clip, chunk (chunk = the predicted action sequence)

**Probe**:
A named world change outside the training distribution, reserved for generalisation tests and never used in training data. A **Look Probe** changes one knob of a Look into a held-out range (in world v2: `cyan_car`, `magenta_grass`, `white_road`, `checker_grass`, `dim`, `bright`, `wedge_nose`, `decor`). A **geometry Probe** changes the Track (`wide_fork`). v1's colour Probes are in-distribution in world v2 and serve as regression checks.
_Avoid_: variant, test set (a Probe is a world change, not a Split)

## Model

**Latent**:
The compressor's 8×8 grid of 16-channel values for one Frame (normalised per channel), the unit the world action model reads and predicts instead of pixels.
_Avoid_: embedding, code, feature map

**Checkpoint**:
A promoted, frozen set of trained weights with its provenance card, stored under `checkpoints/<name>/` and referred to by name (e.g. `vae-v1`); never overwritten.
_Avoid_: model file, weights (when meaning the named, frozen artefact)

**Pose readout**:
A small model fitted on top of a frozen frame encoder's feature grid (all 8×8 cells, not pooled) to read the car's x, y and heading, scored against the true State; it measures what the encoder keeps, not what it draws. The **MLP readout** gates an encoder; the **linear readout** (ridge regression) is reported only. On world v2 the gate is **readout version 2**: one conv head predicts car axis, road axis, centreline→car offset and nose, and derives lateral offset and relative heading from them; the flat MLP stays a reported row.
_Avoid_: probe, linear probe (a Probe is a world change)

**Run**:
One training run's scratch directory under `runs/` (config, logs, metrics, contact sheet, final weights); only a Checkpoint promoted from it is used by later Steps.
_Avoid_: experiment, job

**Token**:
One d-dimensional vector in the world action model's input sequence: a 2×2 patch of one Frame's Latent (4·C values), the Speed reading (the sensor Token), the Instruction, or one Action. The world v2 WAM has 194: 48 observed-Frame Tokens (t − 6, t − 3, t), 1 sensor, 1 Instruction, 128 future-Frame, 16 Action. Legacy v1 Checkpoints have a State Token in place of the sensor and one observed Frame (162).
_Avoid_: patch (when meaning the projected vector), embedding

**Stream**:
All Tokens of one kind in a Window's sequence, sharing an input projection and (if predicted) an output head: observed Frames, sensor, Instruction, future Frame, Action (legacy v1: State in place of sensor).
_Avoid_: modality, channel

**Chunk**:
The sequence of H = 16 Actions the model predicts for one Window (the action Stream's output); Step 9 executes its first few and replans.
_Avoid_: trajectory, plan, window

**Noise level**:
The flow-matching time t ∈ [0, 1] of a Token: x_t = t·noise + (1 − t)·clean, so 0 is clean and 1 is pure noise. One per Window for the predicted Streams; always 0 for the conditioning Streams.
_Avoid_: timestep (when meaning the value), sigma, diffusion step


## Closed loop

**Evaluation set**:
One of the disjoint closed-loop episode lists `dev`, `gate`, `robustness`, each a fixed seed range inside `CLOSED_LOOP_SEED_BLOCK`; episode k of a set plays Instruction × Direction combination k mod 6. Every driver runs the same list. Only the `gate` set produces a verdict, and it is never used for tuning. In world v2 (the default) each episode plays its own Held-out Track from the set's sub-block of `CLOSED_LOOP_TRACK_BLOCK` and its own Look, from a Recoverable start; `--sets v1` keeps the Step 9 lists on the v1 Track.
_Avoid_: Split (that is recorded data), test set, validation set

**Fractional laps**:
`progress_m / track.length_m` at the end of an episode — the Lap count without the floor. The Step 9 laps gate uses it (kept on `--sets v1`); on the world v2 sets the Pace ratio gates instead and Fractional laps is report-only.
_Avoid_: laps (when meaning the fractional value)

**Fork flip**:
A Passage approach where the replans in the 1–12 Ticks before fork entry select Chunks that classify (against the Fork references) to different Branches. Report-only. In world v2 each replan is classified against its own counterfactual Fork references, so `wide_fork` and `v1_track` get Fork flips too.
_Avoid_: dithering, wobble

**Saboteur**:
A deliberately broken driver (the clean Expert with one defect) used to prove a gate fails when it should.
_Avoid_: baseline, negative control (when meaning these drivers)

**Stress condition**:
One report-only change to the gate-style episode used by the robustness report. World v2: the episode's held-out Look (`heldout_look`), an off-distribution start (`offset_start`, still Recoverable), Pushes, a training Track with its training Look (`train_tracks`), or a named Track (`v1_track`, `wide_fork`); the v1 colour Probes stay selectable. `none` is the unstressed baseline on the same seeds and Tracks.
_Avoid_: test case, scenario

**Push**:
A loop-side disturbance: for a few Ticks a fixed steer offset (random sign) is added to whatever the driver commands; the driver is not told, and recovers from the State it finds. The simulator itself is unchanged.
_Avoid_: perturbation (too broad), burst (that is the Expert's recording noise)

**Driver**:
Anything the closed loop can run: each Tick it gets the Observations of its episodes (and, only if privileged, their States and Infos) and returns one Action per episode. A Policy is wrapped as a Driver by the replanning Scheme; the Expert and the Saboteurs are Drivers directly.
_Avoid_: agent, controller (when meaning the closed-loop interface)

**Scheme**:
The loop-side settings that turn a Policy into a Driver: actions executed per replan, samples and selection, Euler steps, guidance, noise seeding. The Step 9 default is execute 1, best of 4 by coherence, 4 steps, no guidance, per-replan noise.
_Avoid_: config (too broad), strategy

## World v2 (planned)

Terms from the world v2 spec (`.scratch/world-v2/`), not yet implemented. Until then the entries above describe the code.

**Observation**:
Everything a model gets at a Tick in world v2: the Frames at t − 6, t − 3 and t, the Speed reading, and the Instruction. Replaces State features as model input.
_Avoid_: state (the State is privileged), input (too broad)

**Speed reading**:
The car's own wheel-speed sensor value v_meas = max(0, v · b · (1 + ε)): per-Tick jitter ε ~ N(0, 0.02), per-episode bias b ~ U(0.97, 1.03). Computed from the State when a Window or closed-loop step is built, never stored.
_Avoid_: speed (that is the State's v), odometry

**Pre-history**:
The Frames rendered for Ticks before 0, so every Tick has a full Observation: the car coasting straight back from its first State (same heading and speed, moved back v · DT · k along the heading). Used for dataset Windows and closed-loop resets alike.
_Avoid_: padding, warm-up

**Track-relative labels**:
The car's pose relative to the road, measured from the nearest Route in the episode's Direction of travel: **lateral offset** (m, + = right of travel), **relative heading** (θ minus the travel tangent, in (−180°, 180°]), branch, and **curvature ahead** (mean signed curvature over the next 10 m, + = turning right). Privileged; the world v2 Pose readout reads them instead of absolute x, y, heading.
_Avoid_: lane offset, cross-track error (when meaning these labels), absolute pose (that is x, y, θ)

**Displaced Frame**:
A Frame of a recorded Tick with the car moved sideways off the road's centreline and turned (up to ±2 m, ±30°), seeded per Tick, with Track-relative labels taken at the moved pose. The Pose readout's Frames, because the Expert barely leaves the line. Rendered on demand; never a model training Frame.
_Avoid_: perturbed Frame (Perturbed is an Action flag), augmented Frame

**Outward offset**:
In the closed loop, the lateral offset on an arc signed toward the outside of the curve (+ = drifting outward, − = cutting the corner).
_Avoid_: drift (too vague)

**Privileged**:
Known to the simulator but never a model input: State, Track parameters, track-relative labels, Station, Branch, Planned branch, Direction, the Look spec. Used for labels, readouts and evaluation, and by the Expert and Saboteurs, which stay privileged Drivers.
_Avoid_: ground truth (when meaning the input boundary)


**Pace ratio**:
A closed-loop episode's Progress divided by the clean Expert's Progress on the same episode (same Track, Look, start and Instruction); the world v2 laps gate is its mean over the gate set (≥ 0.85). Replaces Fractional laps as the gate, which on random Tracks depends on Route length and corner tightness.
_Avoid_: speed ratio, laps (when meaning the gate)

**Encoder**:
A frozen Checkpoint that turns a Frame into an 8×8 grid of C normalised channels (a Latent); the world action model and the Pose readout accept any Encoder. A VAE is one kind, and can also decode; others (e.g. inverse-dynamics) cannot.
_Avoid_: compressor (only the VAE kind compresses), backbone

**Fork reference**:
One of the two steer curves (one per Branch) that a predicted Chunk is classified against to decide which Branch it commits to. In world v2 they are counterfactual: the clean Expert rolled out from the same State once committed to each Branch, so they fit each Track's Fork.
_Avoid_: template, prototype curve

**Clip**:
Frames of one episode at a few fixed Tick offsets from a start Tick, with the executed Actions between them; the training sample of inverse-dynamics and temporal encoder objectives. A pair (offsets 0 and 6) is the shortest Clip.
_Avoid_: pair (when more than two Frames), Window (that is the world action model's sample), sequence

**Learned Driver**:
A Driver that receives only the Observation, never State or Infos; every Policy is one. The Expert and the Saboteurs are privileged Drivers. A legacy Checkpoint that needs State input runs as a privileged Driver and is labelled so in reports.
_Avoid_: model driver, policy (when meaning the Driver)

**Pose State Token**:
A diagnostic Token that hands a world v2 WAM the car's exact Track-relative pose: lateral offset, relative heading (cos, sin) and speed, from the simulator. Privileged, so a Policy trained with it runs as a privileged Driver and is never promoted. It asks whether the WAM recipe drives when the pose doesn't have to be read from Latents. Not the legacy v1 State Token, which held the absolute pose.
_Avoid_: State Token (that is v1's absolute pose), pose input

**Latent cache**:
Every train Frame of a Dataset v2 split, encoded once by one frozen Encoder and stored next to the Dataset (`cache/latents_train_<Encoder card hash>.npy`), so WAM training reads Latents instead of rendering and encoding Frames at every step (`wam.policy train --latent-cache`). Tied to the Encoder and the Dataset by their hashes and spot-checked at every Run start. On MPS training with it is bit-identical to training without; on CPU it matches to float noise. The closed loop never uses it: it renders live.
_Avoid_: feature cache, embedding cache

**DAgger round**:
One pass of DAgger on a WAM: it drives fresh training-distribution episodes (seeds and Tracks of their own, never an Evaluation set's), every visited State the clean Expert can still recover from is kept, and each is labelled with the clean Expert law rolled 16 Ticks forward from it (the Action Chunk, and the States whose Frames are the video target). Stored per round next to Dataset v2 (`data/dagger-sup16/round-N/`, `wam.dagger collect`) with the drawn Track and Look, so any machine renders it identically; training mixes its **DAgger Windows** into Dataset v2 batches at a set share (`wam.policy train --dagger … --dagger-frac`).
_Avoid_: on-policy data, intervention data

**Screen**:
A short WAM training Run (8k steps instead of 32k) that ranks recipe variants against a baseline trained the same way, judged on the closed-loop `dev` set. A Screen's winner earns a full-length Run.
_Avoid_: pilot, smoke run (that checks only that training runs)
