# Readout version 2 in the harness

Labels: wayfinder:task
Status: open
Assignee: mgrue
Blocked by:
Parent: ../MAP.md

## Question

Put readout version 2 (the decomposed joint conv head, decided in [Readout recipe on random Tracks](02-readout-recipe-on-random-tracks.md)) into `wam.readout`, with tests. Then measure `vae-v2` and `vae-v1` with it on val, so [Readout threshold revision](04-readout-threshold-revision.md) can set the bars on real harness numbers.

This is a task: the recipe is decided. It unblocks the threshold decision. The prototype ([RESULTS.md](../prototypes/02-readout-recipe/RESULTS.md), [heads.py](../prototypes/02-readout-recipe/heads.py)) is the reference implementation.

### The recipe (readout version 2)

- **Training Frames:** as SPEC §11.2 (`FrameSampler(train, seed, stream 13, displace=True)`, train Look), but `n_train` = **131,072** by default.
- **Gate head targets**, from the labels, all in frame coordinates (θ = `theta`, τ = θ − `rel_heading`, lat = `lateral_m`), 7 columns:
  - car axis (cos 2θ, sin 2θ);
  - road axis (cos 2τ, sin 2τ);
  - offset (−lat · sin τ, lat · cos τ) in m;
  - nose (cos θ, sin θ).
- **Derived predictions** (what `predict` returns as `lateral_m` and `rel_heading`):
  - relative heading = ½ atan2(car axis) − ½ atan2(road axis), wrapped to (−90°, 90°];
  - τ̂ = ½ atan2(road axis), or that + π, whichever lies within 90° of the predicted nose;
  - lateral = −offset_x · sin τ̂ + offset_y · cos τ̂.
- **Head:**
  - input: the (C, 8, 8) grid, standardised **per channel** on the training Frames, plus 2 coordinate channels (linspace(−1, 1, 8) for x and y);
  - trunk: 3 × [Conv3×3 → 128, GELU];
  - attention pooling: 4 heads; logits Conv1×1(128 → 4), softmax over the 64 cells; values Conv1×1(128 → 128) split into 4 × 32 and pooled per head → 128;
  - MLP: Linear 128 → 256, GELU, Linear 256 → 7;
  - targets standardised per column, summed MSE;
  - training: AdamW lr 1e-3, wd 1e-4, cosine over **8,000** steps, batch 256, `torch.manual_seed(seed)`, batches drawn with a seeded `torch.Generator`.
- **Report-only groups unchanged:** branch, curvature ahead and absolute pose keep the §11.2 flat MLPs and the ridge. The flat lateral and relative-heading MLPs stay too, as a reported "readout version 1 (flat MLP)" row on the gate cell, so certificate check 6 still reproduces.
- **Report additions** (gate cell, reported):
  - nose accuracy (cos(θ̂ − θ) > 0);
  - car-axis and road-axis errors (mod 180°, p50 / p95);
  - |offset| error (p50 / p95);
  - lateral with the true travel direction (p95).
- **Versioning:**
  - a `RECIPE = {"version": 2, ...}` constant next to `THRESHOLDS`, written to `config.json`, `metrics.json` and the verdict line;
  - `heads.pt` format 2;
  - `Readout.load` refuses an unknown format.
  - `THRESHOLDS` stays version 1 here: the bars are [Readout threshold revision](04-readout-threshold-revision.md)'s call.
- **SPEC:** amend world v2 SPEC §11.2 / §11.3 with the version 2 recipe, and §16 with "recipe + thresholds, revised once together". Leave a dated note pointing at ticket 02.

## Check

- Tests (`tests/`):
  - derive(targets(labels)) reproduces `lateral_m` and `rel_heading` exactly (wrapped);
  - the nose picks the travel direction;
  - a seeded fit is deterministic;
  - a small smoke fit + `predict` round-trips through `save` / `load`;
  - format-1 `heads.pt` is refused.
- `uv run python -m wam.readout eval runs/vae/20261210-1018-vae-v2 --split val` and `... eval vae-v1 --split val` fill the §11.3 table. The `vae-v2` gate cell matches the prototype within seed noise: lateral p50 ≈ 0.23 m, relative heading p50 ≈ 6.6°, nose ≈ 85 %.
- The v1 regression: on displaced v1 Frames, the recipe reads `vae-v1` at ≈ 0.07 m / 2.5° p95 (prototype `cache.py --data data/step3-v1`). It must stay at or below the flat MLP's 0.11 m / 3.9°.
- Certificate check 6 still passes (`python -m wam.certify`, or at least its readout smoke step).
- Record the fit and eval wall time.
- `test` stays untouched.

## Comments

- From the prototype:
  - trained per target, the pixel CNN stalled on offset and nose (loss stays 1.0); the **joint** head fixes that, so keep it joint;
  - head fit ≈ 5 min on MPS for 8,000 steps, plus ≈ 1 min encoding 131 k Frames.
- The pixel CNN positive control isn't part of the harness. It stays a prototype fact.
