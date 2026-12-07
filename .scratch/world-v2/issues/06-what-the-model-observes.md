# What the model observes

Labels: wayfinder:grilling
Status: open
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
