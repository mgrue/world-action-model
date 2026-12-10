# Readout version 2 in the harness

Labels: wayfinder:task
Status: closed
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

### Resolution (2026-12-10)

Done: readout version 2 is in `wam.readout`, with tests and the SPEC amended. Numbers in [prototypes/03-readout-v2/RESULTS.md](../prototypes/03-readout-v2/RESULTS.md).

**What was built:**
- `RECIPE = {"version": 2, …}` next to `THRESHOLDS` (still version 1), written to `config.json`, `metrics.json` and the verdict line. `gate_targets`, `derive`, `GateHead`, `parts`. `heads.pt` format 2; `Readout.load` refuses any other format.
- The gate head trains on all 131,072 Frames on the Encoder's device. The version 1 flat MLPs and the ridge train on the **first 65,536 Frames** of the same draw, so their rows reproduce the pre-change harness **bit for bit** (checked on `vae-v2` and `vae-v1`). The ridge λ rule keeps the version 1 scales (0.25 m / 8°) whatever the thresholds become.
- Report: a "readout version 1 (flat MLP, gate cell)" row and a gate-head parts table for every cell (nose accuracy, car- and road-axis errors, |offset| error, lateral with the true direction).
- SPEC §11.1–§11.3 and §16 amended, with dated notes pointing at ticket 02.
- Two corrections to this ticket's spec:
  - the head has **8** output columns, not 7 (2 + 2 + 2 + 2, as in the prototype);
  - the loss is the MSE over all columns (the prototype's scale), not a sum over columns.

**Check:**
- Tests: 20 in `tests/test_wam_readout.py` (derive ∘ gate_targets inverts the labels, the nose picks the travel direction, seeded determinism, save / load round trip, format 1 refused, flat heads independent of `n_train`, `RECIPE` pinned). Full suite: 287 passed.
- val, gate cell (p50 / p95 / p99):

  | | lateral (m) | rel. heading (°) | nose |
  |---|---|---|---|
  | `vae-v2` | 0.225 / 2.787 / 3.652 | 6.5 / 23.0 / 48.2 | 85.4 % |
  | `vae-v1` | 0.702 / 3.149 / 3.647 | 15.0 / 30.9 / 57.0 | 54.9 % |
  | predict-0 | 0.978 / 1.913 / 2.038 | 15.1 / 29.6 / 58.2 | — |

  This matches the prototype (`vae-v2` 0.23 m / 6.6° / 84.7 %). `vae-v2` with the true travel direction reads lateral at 0.614 m p95.
- v1 regression: `vae-v1` on displaced v1 Frames reads 0.067 m / 2.45° p95 (flat MLP 0.113 m / 4.0°). Nose 100 %.
- Certificate check 6: PASS, 16 / 16 cells (`runs/certify/20261210-1820-partial`, 722 s).
- Wall time: fit ≈ 10.5 min (encoding 131 k Frames ≈ 7 min, flat MLPs ≈ 1 min, gate head 150 s) + val eval ≈ 1–1.5 min, so **≈ 12 min per Encoder**.
- `test` untouched.

**For the next tickets:**
- [Readout threshold revision](04-readout-threshold-revision.md) now has harness numbers. The head costs 150 s per 8,000 steps, so a larger step budget is cheap; encoding is the real cost of more Frames (≈ 3.5 min per 65 k).
- On Look Probes, `vae-v2`'s nose drops to 73 % (`cyan_car`, `white_road`), and its axes degrade on textured grass (`checker_grass` car axis p95 56°). That is input for [An Encoder that keeps the nose](05-an-encoder-that-keeps-the-nose.md).
