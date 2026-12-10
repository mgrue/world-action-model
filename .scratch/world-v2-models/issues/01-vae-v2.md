# vae-v2: the Step 4 VAE recipe on Dataset v2

Labels: wayfinder:prototype
Status: closed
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

### Resolution (2026-12-10)

Prototype run of the Step 4 recipe, unchanged, on Dataset v2: `runs/vae/20261210-1018-vae-v2`, 154.8 min (half `vae-v1`'s throughput). Numbers, loss curves and contact sheet in [RESULTS.md](../prototypes/01-vae-v2/RESULTS.md).

| v2 val | carcheck pos p95 (m) | carcheck head p95 (°) | PSNR / car (dB) | readout lateral p95 (m) | readout rel. heading p95 (°) |
|---|---|---|---|---|---|
| `vae-v2` | 0.52 | 39.8 | 38.1 / 30.8 | 2.57 | 37.6 |
| `vae-v1` | 0.40 | 180 | 15.7 / 13.8 | 2.20 | 33.6 |
| pixel control | — | — | lossless | 2.35 | — |
| predict-0 | — | — | — | 1.91 | 29.6 |

**Found:**
1. `vae-v2` keeps the car (found 100 %, position p95 0.52 m) but loses the **nose**: heading p95 40°, so the carcheck FAILs. That's not Step 10a's failure (car dropped).
2. The readout sits at or below predict-0 on every cell and Probe. It's no better on fresh Frames of the train Tracks (lateral p95 2.33 m). It reads the Branch (92 % vs 72.5 % majority) but not the car's pose. The decoder places the car at 0.52 m, the MLP at 3.66 m.
3. Three different inputs (16 dB `vae-v1`, 38 dB `vae-v2`, lossless pixels) give the same readout result. So the readout recipe is the bottleneck, whatever the Encoder.

**Decided (with the user):** outcome **(c)**. File a ticket on the readout recipe (a certified interface, so HITL). `vae-v2` is **not promoted** (the run stays in `runs/`, and the name `vae-v2` is free). The nose loss goes to the map's fog for a later Encoder. An IDM-anchored Encoder isn't filed yet: it would face the same readout.
