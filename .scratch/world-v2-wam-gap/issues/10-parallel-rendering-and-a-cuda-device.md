# Parallel rendering and a CUDA device

Labels: wayfinder:task
Status: open
Assignee: mgrue
Blocked by:
Parent: ../MAP.md

## Question

How do we make training fast enough that the remaining tickets (the full-length Runs, DAgger rounds, maybe RL) fit the budget with room to spare: on the M1 Pro, and on a rented CUDA GPU if the user rents one?

**Why:** the training loop renders every Window's Frames on the CPU in one thread, inside the main process (`render_batch` in `src/wam/train.py`, called once per step before `to_batch`), and the GPU waits for it. Measured in [Recipe Screens on sup16](03-recipe-screens-on-sup16.md): the baseline trains at ≈ 79 Windows/s with 3 + 8 Frames per Window, horizon 8 (3 + 4) at ≈ 132, and no video stream (3 Frames) at ≈ 232, so rendering takes a large part of each step. On a rented RTX 4090 the GPU would mostly sit idle. The code also knows only `mps` and `cpu` (`--device` choices, `default_device`, `runs._sync`).

**What it covers:**

1. **Parallel rendering:** render the next batches in CPU worker processes while the GPU trains on the current one (a prefetch queue or a `DataLoader` with workers), keeping the order. The sampler draws the indices in the main process as now, so the batches and the trained weights stay **bit-identical** to the serial path at the same seed, and resume still works.
2. **A `cuda` device:** in the training, closed-loop and certify CLIs and in `runs._sync`. CUDA isn't bit-identical to MPS, so certify needs a tolerance on CUDA where it expects exact equality on MPS (to decide in the ticket).
3. **Measure first:** time rendering, Encoder, and model step separately on the M1 Pro, to see how much parallel rendering can win before building it. One alternative to weigh: caching each Frame's Latent once per episode (the Encoder is frozen), if Frames don't vary between draws of the same Window. That would remove both rendering and encoding from training.

**To decide with the user:**
- whether rented GPU hours count against the map's 40 GPU-hour budget (it currently names "the one M1 Pro"), and a money budget if they don't;
- the machine: a single RTX 4090 with 16–32 fast CPU cores in Europe, verified, reliability ≥ 99 % (≈ $0.46/h on Vast.ai on 2026-12-15); data to upload: `data/step3-v2` (1.0 GB) and the `sup16` Encoder Run (12 MB).

## Check

- Windows/s before and after on the M1 Pro, for the baseline recipe and for d=384/depth 12.
- Serial vs parallel rendering: the same batches and the same weights after a short Run at the same seed; resume still matches.
- Existing tests pass; certify PASS on MPS.
- If a CUDA machine is rented: certify on it (with the decided tolerance) and one Screen timed there.
- GPU time used.
