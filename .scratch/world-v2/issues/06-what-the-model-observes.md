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
