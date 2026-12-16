# Parallel rendering and a CUDA device

Labels: wayfinder:task
Status: closed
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

## Comments

### Progress (2026-12-15)

**Measured first** ([`timing.py`](../prototypes/10-parallel-rendering/timing.py)), per step at batch 32 on MPS: baseline render 103 ms, encode 120 ms, model step 285 ms; bigger network 72 / 126 / 687 ms. MPS runs asynchronously, so the CPU already renders the next batch while the GPU works: **parallel rendering would gain almost nothing on the Mac**. The frozen Encoder is the real extra cost. Agreed with the user: **a Latent cache in place of parallel rendering** (float32, one cache at a time on the Mac: 24 GB free).

**Built:**
- `src/wam/latents.py`: the Latent cache (`python -m wam.latents build|list|remove`). Every train Frame (ticks −6 … length) encoded once, `data/<dataset>/cache/latents_train_<Encoder card sha256[:16]>.npy` + `.json` (Encoder, card hash, manifest hash, shape). Every open spot-checks 64 Frames against a fresh render + encode (tolerance 1e-4: float noise ≤ 1e-5, another Encoder ≈ 1).
- `wam.policy train --latent-cache` (config key `latent_cache`; builds the cache if missing; resume keeps it). `to_batch` takes cached Latents.
- `cuda` device: `compressor.best_device` (cuda, else mps, else cpu), `--device` choices in `wam.policy train`, `wam.closedloop eval|show`, `wam.certify`; `runs._sync` synchronises CUDA.
- `tests/test_wam_latents.py` (9 tests); `CONTEXT.md` gains **Latent cache**.

**Checks:**
- sup16 cache: 1,473,600 Frames, 5.6 GiB, built in 10.7 min (7 render workers + MPS).
- Exactness: on MPS the Encoder is bit-exact for any batch of ≥ 8 Frames (training encodes ≥ 96; the build pads its last call to 64), so **cached batches are bit-identical** to rendered + encoded ones (all fields, real training batches). On CPU they match within ≈ 1e-5. MPS training itself isn't bit-reproducible: two uncached runs at the same seed differ by max |Δw| 2.4e-7 after 300 steps, exactly like cached vs uncached; losses agree to 6 decimals.
- Speed ([`check.py`](../prototypes/10-parallel-rendering/check.py), `runs/latents-check/`): baseline **79 → 114 Windows/s (+44 %)**, bigger network **39–40 → 45 Windows/s (+15 %)**; 32k steps of the bigger network ≈ 6.3 h instead of 7.4.
- Full test suite: 307 passed. **Certify PASS** 10/10 (`runs/certify/20261215-2153-certificate`), v1 closed loop exact.
- **CUDA is untested** (no CUDA machine). The first rented session runs the test suite and certify there before any real Run, builds its own Latent cache (the spot check refuses one built on MPS if it isn't within tolerance), and times one Screen.
- GPU time so far ≈ 1.0 h (cache build 0.2, checks and timing 0.3, certify 0.5).

### Progress (2026-12-16): first rented CUDA session

Machine: Vast.ai, 1× RTX 4090 (driver 610, CUDA 13.2), 12 cores, 31 GB RAM, 32 GB disk, Ubuntu 24.04, $0.378/h. Set up from the Mac over SSH: a git bundle of `master` (no backup refs), `data/step3-v1`, `data/step3-v2` without caches, the sup16 Encoder run and the wam-v1 Step 9 run (≈ 350 MB); `uv sync --locked` gives Python 3.14.10, torch 2.15.0+cu132 (96 s, 5.3 GB).

- **Test suite:** 300 passed, 2 failed. `test_golden_look_sets`: Look colours differ in the last float digit (Linux libm vs macOS). `test_render_speed_cached_v2_look`: 7,786 Frames/s on this CPU, below the test's 10,000 floor.
- **Certify FAIL** on 2 of 10 (`runs/certify/20261216-0857-certificate` on the machine):
  - verify: every Frame rendered from the recorded specs matches the recording's hashes (all 6,000 episodes are checked first), but **Tracks and Looks drawn from a seed differ in the last float digit** on Linux (298 / 300 Tracks, 296 / 300 Looks). Training renders from the recorded specs, so it is unaffected; closed loops draw their Tracks from seeds, so dev and gate numbers made on Linux are close to, not identical with, the Mac's. **Run closed loops on the Mac.** Data recorded on Linux won't pass verify on the Mac (relevant to DAgger on sup16).
  - v1: needs bit-exact numbers from the Mac. **TF32** (cuDNN convolutions default to it on CUDA) moved the Encoder by up to 6.0e-3; now off in `wam.compressor` (9.5e-6 without it). After that: vae-v1 carcheck max dev 1.4e-3, wam-v1 offline 4.7e-3, closed loop 34 vs 37 crashes of 120. Not bit-exact across hardware, as expected.
  - recording, v1_data, expert, saboteurs, parity (180,000 identical), fork_refs, readout 16/16, privilege: PASS.
- **Timing** (`timing.py --device cuda`, batch 32): model step baseline 25 ms (Mac 285), bigger network 65 ms (Mac 687); render 125 ms on this CPU. Model step alone: baseline ≈ 1,270 Windows/s, bigger network ≈ 495 W/s (Mac with cache: 114 / 45). Without the cache rendering caps the bigger network at ≈ 256 W/s. Encoder batch-invariant (exact) on CUDA.
- **Latent cache** built on CUDA in 2.4 min (11 render workers). Against the Mac's cache on 4,096 random Frames: max |Δ| 8.6e-6, mean 3.2e-7.
- Rented time so far ≈ 0.75 h (≈ $0.30).

### Resolution (2026-12-16)

**Training is now fast enough on both machines, with a Latent cache instead of parallel rendering.** On MPS the GPU already hides rendering (measured); the frozen Encoder was the extra cost, so every train Frame's Latent is encoded once (`python -m wam.latents build`, `wam.policy train --latent-cache`). Mac: baseline 79 → 114 Windows/s, bigger network 39 → 45. Rented RTX 4090 (`--device cuda`): bigger network ≈ 440 Windows/s in a real Run, about 10× the Mac; there the cache matters more, since this CPU's rendering alone would cap it near 256.

**Decided with the user:**
- Rented GPU time gets its **own money budget of $20**, separate from the 40 GPU-hours on the M1 Pro.
- The machine: any verified Vast.ai single RTX 4090 in Europe with Max CUDA ≥ 13.0 (the locked torch is built for CUDA 13), ≥ 32 GB RAM, reliability ≥ 98 %, a fast download, disk ≥ 32 GB (40 is comfortable). Template "NVIDIA CUDA" (`vastai/base-image`); `uv sync --locked` brings Python and torch. A Vast-only SSH key, no secrets on the machine, code sent as a git bundle of `master`.

**Certify tolerance on CUDA (point 2):** no tolerance added. Certify stays a Mac certificate: its exact checks (verify's re-drawn specs, v1's numbers) can't hold across platforms, and on CUDA they fail only there (8 / 10 pass, parity 180,000 identical). Instead: **TF32 off** (full float32 on CUDA, within 1e-5 of the Mac), **train on CUDA, evaluate closed loops on the Mac**, and the CUDA Latent cache matches the Mac's within 8.6e-6.

GPU time: ≈ 1.0 h on the M1 Pro; rented ≈ 0.75 h (≈ $0.30) for setup, tests, certify, timing and the cache.
