# vae-v2: the Step 4 VAE recipe on Dataset v2

Labels: wayfinder:prototype
Status: open
Assignee: mgrue
Blocked by:
Parent: ../MAP.md

## Question

Does the Step 4 VAE recipe, trained unchanged on Dataset v2 (train Tracks × the `train` Look), give an Encoder whose Latents keep the car on random Tracks and Looks? And does the Track-relative readout read the pose from those Latents?

- **Train** with the existing CLI: `caffeinate -i uv run python -m wam.compressor train --data data/step3-v2 --name vae-v2`. Use the Step 4 recipe as is: same architecture (8 × 8 × 16 Latent), steps, loss and seed. Build the background disk cache first (`uv run python -m toycar.dataset cache --split train`). Record the training time and the loss curve next to `vae-v1`'s.
- **Carcheck** on v2 val: `wam.compressor eval <run> --data data/step3-v2`. This covers clean and noisy Latents, the eight Look Probes and the four v1 colour Probes. Report reconstruction PSNR (car / background) as well as the pose numbers.
- **Readout** on v2 val: `wam.readout eval <run> --split val`. This is the development split, so no verdict. Show the table next to `vae-v1`, the pixel control and predict-0 (MAP.md Notes). Keep `test` untouched until the threshold revision ticket.
- **Promote** to the Checkpoint `vae-v2` only if the ticket's recommendation is to build on it. Checkpoint names are never reused.

## Check

Tables of carcheck and readout val results, with `vae-v2`, `vae-v1`, the pixel control and predict-0 side by side, plus one recommendation:

- **(a)** The readout reads the pose well: build `wam-v2` on `vae-v2` and file the threshold revision ticket.
- **(b)** The car is dropped (carcheck fails on clean val, or the readout is near baseline): file an IDM-anchored Encoder ticket.
- **(c)** The carcheck passes but the readout stays near baseline: the readout recipe is the problem. File a ticket on the readout recipe. This needs the user, because the readout harness is a certified interface.

## Comments

- From world v2 slice 11 (PLAN.md Part 4 results): the readout on `vae-v1` and on a lossless pixel Encoder is at the predict-0 baseline on v2, and the Frames and labels are aligned. Outcome (c) is a live possibility. A good carcheck alone does not answer the readout question.
- From Step 10a ([ticket 09](../../step10a-jepa/issues/09-jepa-objective-that-keeps-the-car.md)): objectives that can predict the background drop the car. A reconstruction loss weights the car by its pixel share (0.7 %). `vae-v1` kept it on one Track; random backgrounds make the background costlier to reconstruct, so the car's share of the loss falls further.
- Budget: `vae-v1` trained in ≈ 84 min on MPS. Readout val ≈ 7–9 min, carcheck ≈ 5 min.
