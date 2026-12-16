# Toy world action model

A from-scratch, laptop-sized version of a FLUX-style **world action model**: a model that looks at a picture of the world, is told what to do, and produces the next few actions while also imagining what the world will look like.

Everything is a toy, small enough to train on a 16 GB Apple Silicon Mac:

- **`toycar`**: a deterministic 2D car simulator with a 64 × 64 overhead camera, a track that forks into two branches, a scripted expert driver, and a dataset recorder.
- **`wam`**: a small convolutional VAE that compresses each picture to an 8 × 8 × 16 Latent, and an 8.2 M-parameter transformer that learns by **flow matching** to generate 16 actions and 8 future pictures from one picture, the car's State and an Instruction (`outer`, `inner` or `any`).

The point of the exercise is the Fork. With Instruction `any` the expert takes either branch. A plain regression model averages the two and steers into the island between them; a flow-matching model should commit to one branch per sample.

The full plan is in [`PLAN.md`](PLAN.md); the vocabulary (Frame, State, Window, Latent, Chunk, …) is defined in [`CONTEXT.md`](CONTEXT.md).

## Status

| PLAN Step | What | State |
| --- | --- | --- |
| 1 | Simulator, keyboard driving | done |
| 2 | Scripted expert with Instructions | done |
| 3 | Dataset of expert episodes and training Windows | done |
| 4 | Frame compressor `vae-v1` | done, Checkpoint committed |
| 5–8 | World action model: Instruction encoding, transformer, flow-matching training, sampler | done, Checkpoint `wam-v1` committed |
| 9 | Closed-loop driving in the simulator | implemented; `wam-v1` gate run: FAIL (30.8 % crashes, 3.36 laps; Fork gates pass), see [`docs/step9-closed-loop.md`](docs/step9-closed-loop.md) |
| 10–11 | Experiments, comparison with the expert | not started |
| 12 | World v2: random Tracks, Looks, the Observation instead of State | implemented; Dataset v2 recorded, hand-off certificate PASS (`python -m wam.certify`) |

## Documentation

Plain-language explainers, for readers without a machine-learning background:

- [`docs/step4-vae.md`](docs/step4-vae.md): the VAE frame compressor, what it does, how it is trained and checked.
- [`docs/step5-8-wam.md`](docs/step5-8-wam.md): the main model, flow matching, how it is trained and the checks it must pass.
- [`docs/step9-closed-loop.md`](docs/step9-closed-loop.md): letting the model drive, the replanning Scheme, the gates and what `wam-v1` does.

The exact, buildable specifications behind each Step live in `.scratch/` (one folder per Step, each with a `SPEC.md`, the decision tickets and the prototypes that measured things):

- [`.scratch/step1-simulator/SPEC.md`](.scratch/step1-simulator/SPEC.md)
- [`.scratch/step2-expert/SPEC.md`](.scratch/step2-expert/SPEC.md)
- [`.scratch/step3-dataset/SPEC.md`](.scratch/step3-dataset/SPEC.md)
- [`.scratch/step4-vae/SPEC.md`](.scratch/step4-vae/SPEC.md)
- [`.scratch/step5-8-model/SPEC.md`](.scratch/step5-8-model/SPEC.md)
- [`.scratch/step9-closed-loop/SPEC.md`](.scratch/step9-closed-loop/SPEC.md)

## Requirements

- macOS on Apple Silicon (training uses PyTorch's MPS backend; everything also runs on the CPU, just much slower).
- [uv](https://docs.astral.sh/uv/). It installs Python 3.14 and every dependency.

## Setup

```sh
uv sync                      # Python 3.14, numpy, pygame-ce, torch, einops, pytest
uv sync --group viz          # optional: matplotlib, for plots and contact sheets
uv run pytest                # all tests, CPU; about 2 minutes
```

Tests that need the recorded dataset or a trained Checkpoint skip themselves until those exist.

Commands that draw pictures (`plot`, `show`, contact sheets) need the `viz` group: either `uv sync --group viz` once, or prefix the command with `uv run --group viz`.

## Build and run, Step by Step

Each Step leaves something you can check before moving on. Long runs are wrapped in `caffeinate -i` so the Mac doesn't sleep.

### Step 1: drive the car yourself

```sh
uv run python -m toycar.drive [--seed N] [--direction cw|ccw] [--route outer|inner] [--speed V] [--record DIR]
```

Keys: ↑/W throttle, ↓/S brake, ←/A →/D steer, H hi-res, Tab info panel, P pause, R next seed, Shift+R same seed, Esc/Q quit.

Replay a recording made with `--record`:

```sh
uv run python -m toycar.replay FILE.npz [--show] [--export-png DIR]
```

### Step 2: watch and score the scripted expert

```sh
uv run python -m toycar.expert show [--seed N] [--instruction outer|inner|any] [--direction cw|ccw] [--clean]
uv run python -m toycar.expert eval [--n 1000] [--instruction ...] [--direction ...] [--clean] [--workers K]
```

`show` opens a window with the expert driving; `eval` runs many episodes and reports laps, crashes and whether the Instruction was followed. `--clean` turns off the expert's deliberate steering perturbations.

### Step 3: record the dataset (required for everything below)

The dataset is not in the repository (`data/` is gitignored). Steps 4–9 read the v1 dataset (one fixed Track); record it once:

```sh
uv run python -m toycar.dataset record --out data/step3-v1 --format-version 1   # ≈ 1 min, ≈ 100 MB
uv run python -m toycar.dataset verify data/step3-v1     # re-renders and re-simulates to check it
uv run python -m toycar.dataset stats data/step3-v1      # episode and Window counts
uv run --group viz python -m toycar.dataset plot data/step3-v1 --split val --seed 0 --out window.png   # look at one Window
```

World v2 (Part 4 of `PLAN.md`) records Dataset v2 by default: one random Track and a set of Looks per episode.

```sh
uv run python -m toycar.dataset record           # ≈ 4 min on 8 workers, ≈ 150 MB in data/step3-v2/
uv run python -m toycar.dataset verify           # re-renders, re-draws Track and Look specs, re-simulates
uv run python -m toycar.dataset cache --split train   # optional: background disk cache (≈ 0.9 GB) for random access
uv run --group viz python -m toycar.dataset plot --look heldout --displace --out window.png
```

Recording is deterministic: the same code always produces the same bytes. Pictures are not stored; they are re-rendered from the stored States (and Track and Look specs) when needed.

### Step 4: the frame compressor `vae-v1`

`checkpoints/vae-v1/` is committed, so **you can skip training** and go straight to Step 5–8. To check it, or to retrain from scratch:

```sh
uv run python -m wam.compressor eval vae-v1                                   # car-visibility check; exit 0 on PASS
uv run --group viz python -m wam.compressor show vae-v1 --out contact.png     # originals vs reconstructions

# retraining (only if you want to reproduce it; ≈ 1 h 35 min on MPS)
caffeinate -i uv run python -m wam.compressor train --name vae-v1
uv run python -m wam.compressor promote runs/vae/<run> --name vae-v2         # Checkpoint names are never reused
```

On Dataset v2 (`--data data/step3-v2`), `eval` also scores the eight held-out Look Probes (5 % unreadable allowed; `wedge_nose` gates on heading only) next to the v1 colour Probes. On `data/step3-v1` it reproduces the Step 4 numbers exactly.

The **Track-relative readout** (world v2) asks whether any frozen Encoder's Latents say where the car sits relative to the road. Readout version 2 fits one conv head on 131,072 Displaced train Frames. The head predicts car axis, road axis, offset and nose, and lateral and relative heading are derived from them. It scores held-out Tracks and Looks against thresholds version 2: lateral p95 ≤ 0.4 m, p99 ≤ 0.8 m; relative heading p95 ≤ 13°, p99 ≤ 24°. It needs Dataset v2:

```sh
uv run python -m wam.readout eval vae-v1 --split val     # development; prints the table, no verdict
uv run python -m wam.readout eval vae-v1                 # test split: exit 0 on PASS, 1 on FAIL
```

It writes `runs/readout/<YYYYMMDD-HHMM>-<encoder>/` (`report.md`, `metrics.json`, `heads.pt`, `config.json`).

Loading `vae-v1` prints a warning that `src/wam/compressor.py` changed since it was trained. That is expected: shared helpers were moved out of that file afterwards. The weights are unaffected.

### Steps 5–8: the world action model `wam-v1`

```sh
# 1. quick Run: 3,200 steps, ≈ 20 min. Its "Step 7 loss check" line must say PASS.
caffeinate -i uv run python -m wam.policy train --quick --name quick

# 2. full Run: 32,000 steps, ≈ 3 h. Exit 0 means every check passed.
caffeinate -i uv run python -m wam.policy train --name v1

#    if it is interrupted, continue exactly where it stopped:
caffeinate -i uv run python -m wam.policy train --resume runs/wam/<run>

#    on world v2: a frozen Encoder other than vae-v1 (default) and Dataset v2
caffeinate -i uv run python -m wam.policy train --name v2 --encoder vae-v2 --data data/step3-v2

# 3. look at runs/wam/<run>/samples.png, then freeze it and commit checkpoints/wam-v1/
uv run python -m wam.policy promote runs/wam/<run> --name wam-v1

# 4. re-check the frozen Checkpoint
uv run python -m wam.policy eval wam-v1 [--json out.json] [--sweeps]
uv run --group viz python -m wam.policy show wam-v1 --out samples.png
```

`eval` and `show` take either a Checkpoint name or a Run directory. Every Run writes `config.json`, `log.csv` (picture and action losses logged separately), `metrics.json`, `stdout.txt`, `samples.png` and `checkpoint.pt` to `runs/wam/<date-time>-<name>/`. `promote` refuses a Run that failed its checks unless you pass `--force`.

The training switches for the Step 10 experiments go through `--set`:

```sh
uv run python -m wam.policy train --name reg   --set objective=regression --set video_stream=false
uv run python -m wam.policy train --name novid --set video_stream=false
uv run python -m wam.policy train --name h8    --set horizon=8
uv run python -m wam.policy train --name nocfg --set p_uncond=0
```

Other switches: `video_loss_weight`, `action_loss_weight`, `t_shift`, `future_stride` (see [spec §5.5](.scratch/step5-8-model/SPEC.md)). Invalid combinations exit with code 2.

### Using a trained Policy from Python

```python
import wam.policy

policy = wam.policy.load("wam-v1")                 # EMA weights + the frozen vae-v1, on MPS if available
result = policy.act(frame, state.features(), "outer", n_samples=1, seed=0, return_latents=True)
result.actions[0, 0]                               # (16, 2) steer, throttle in [-1, 1]
policy.compressor.decode(result.latents[0, 0])     # (8, 64, 64, 3) imagined future Frames
```

One call takes about 70 ms on an M1 Pro. Optional arguments: `n_steps` (default 10), `cfg_action` / `cfg_video` (classifier-free guidance, default off), `noise=(x_z, x_a)` (supply the initial noise yourself instead of `seed`).

Loading `wam-v1` warns that `src/wam/flow.py` changed since it was trained: Step 9 added the optional `noise=` entry to the sampler. The weights and the sampling maths are unchanged.

### Step 9: let the model drive

```sh
uv run python -m wam.closedloop eval expert                    # reference driver: all four gates PASS
uv run python -m wam.closedloop eval saboteur:<name>           # zero-steer, averaged-fork, slow, wrong-branch, always-outer:
                                                               #   each fails exactly its gate(s)
caffeinate -i uv run python -m wam.closedloop eval wam-v1      # 120-episode gate run (≈ 46 min); exit 0 PASS, 1 FAIL
caffeinate -i uv run python -m wam.closedloop eval wam-v1 --sweep replan       # also: cfg, samples, steps (60 dev episodes per point)
caffeinate -i uv run python -m wam.closedloop eval wam-v1 --robustness         # 8 Stress conditions, 60 episodes each (≈ 3.5 h)
caffeinate -i uv run python -m wam.closedloop eval wam-v1 --sets v1            # the Step 9 sets verbatim (v1 reproduction)
uv run python -m wam.closedloop show wam-v1 --imagine          # watch it live (pygame); Space pause, N next, Esc quit
uv run python -m wam.closedloop show wam-v1 --k 17 --noise-offset 1   # the same episode with another (repeatable) noise draw
uv run --group viz python -m wam.closedloop video runs/drive/<run> --episode K [--hires]   # PNG Frames + trajectory.png
```

`<driver>` is a Checkpoint name, a Run directory, `expert` or `saboteur:<name>`. Every `eval` also runs the clean expert on the same episodes as the reference row, and writes `config.json`, `episodes.jsonl` (with each episode's Track spec and Look), `ticks.npz`, `metrics.json`, `report.md` and `stdout.txt` to `runs/drive/<date-time>-<name>/`.

World v2 (the default `--sets v2`, `.scratch/world-v2/SPEC.md` §12): every episode plays its own held-out generated Track and its own Look from a Recoverable start. A Driver sees the Observation only (three Frames, the Speed reading, the Instruction); only privileged Drivers (the Expert, the Saboteurs, a legacy State-input Checkpoint such as `wam-v1`, labelled "privileged (legacy State input)") also get the States. The four gates are: crashes ≤ 5 %, Pace ratio ≥ 0.85 (driver Progress / clean-Expert Progress on the same episode), Instruction followed ≥ 95 %, `any` outer fraction between 0.30 and 0.70. Fork flips use counterfactual Fork references. Any Policy at the default Scheme on the full 120-episode gate set gets a PASS/FAIL verdict. Robustness conditions: `none`, `heldout_look`, `offset_start`, `push`, `push_strong`, `train_tracks`, `v1_track`, `wide_fork` (the v1 colour Probes stay selectable).

`--sets v1` keeps Step 9 verbatim: the v1 Track with v1 colour jitter, Fractional laps ≥ 3.5 in place of Pace (printed alongside), `slow` at v_cap 5, pooled Fork references, and a verdict only for `wam-v1`. Every other run prints the table with a reason instead. Scheme overrides: `--execute-k --n-samples --n-steps --cfg-action --cfg-video --select first|coherence --rho --seed-mode per_replan|per_episode`.

### World v2: the hand-off certificate

`wam.certify` runs the acceptance checks of `.scratch/world-v2/SPEC.md` §16 before any model is trained on world v2: the recording facts (`record` complete, `verify`, `data/step3-v1` opens) and checks 1–7. These are the clean Expert and the Saboteurs on the v2 gate set, Observer parity on val, Fork-reference sanity, v1 reproduction, a readout smoke run, and privilege.

```sh
caffeinate -i uv run python -m wam.certify           # all checks (≈ 45 min); exit 0 when every check passes
uv run python -m wam.certify --only expert saboteurs parity fork_refs privilege   # the quick ones
```

The v1 closed-loop reproduction compares the newest `closedloop eval wam-v1 --sets v1` gate run with Step 9 (it runs one, ≈ 46 min, if there is none; `--v1-closedloop RUN` picks one). Results go to `runs/certify/<date-time>-certificate/` (`report.md`, `certificate.json`, `stdout.txt`).

## Repository layout

```
src/toycar/          simulator (torch-free): track, physics, render, env, expert, dataset, drive, replay
src/wam/             models (PyTorch)
  compressor.py      Step 4 VAE: train / eval / show / promote, load / encode / decode (the `vae` Encoder kind)
  encoder.py         world v2 Encoder protocol: load any frozen Encoder by its card's kind, Latent normalisation
  data.py            world v2 training samplers: Frames, Clips (the IDM pair), Windows; train Look only
  readout.py         world v2 Track-relative readout: fit heads on a frozen Encoder, the gate table and verdict
  carcheck.py        car-visibility check: is the car's position and heading readable in a Frame? (lit Look colours)
  runs.py            Run directories and provenance helpers
  model.py           ModelConfig, token layout, RoPE, transformer blocks, WAM network
  flow.py            action normalisation, noise levels, losses, Euler sampler, guidance
  train.py           training loop, EMA, validation, logging, resume
  evaluate.py        eval sets, Fork references, metrics, gates, contact sheet
  policy.py          Policy API (load / act / sample / promote) and the wam.policy CLI
  drive.py           Step 9 Drivers (Policy + Scheme, expert, Saboteurs), Stress conditions, the lockstep loop
  closedloop.py      Evaluation sets (v2 and Step 9's v1), metrics, gates, sweeps, robustness report and the wam.closedloop CLI
  certify.py         world v2 hand-off certificate: the recording facts and SPEC §16 checks 1–7 in one report
tests/               pytest suite (CPU, tiny models and a tiny recorded dataset)
checkpoints/         promoted, frozen Checkpoints with their card.json (committed)
docs/                plain-language explainers
.scratch/            per-Step specs, decision tickets, prototypes and measurements
data/, runs/         recorded dataset, training Runs and closed-loop Runs (gitignored)
```

## Credits

The model design mirrors FLUX 3 Action (Black Forest Labs), shrunk to a toy. No code from it is imported.
