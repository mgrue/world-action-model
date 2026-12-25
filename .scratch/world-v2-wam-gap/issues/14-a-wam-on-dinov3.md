# A WAM on DINOv3

Labels: wayfinder:prototype
Status: closed
Assignee: mgrue
Blocked by:
Parent: ../MAP.md

## Question

Does the most precise label-free pose we have turn into better driving? With the WAM's three Frames, frozen DINOv3 reads the nose 99.95 % right and the lateral offset to 0.43 m p95 ([three-Frame readout](../RESULTS.md#the-three-frame-readout-2026-12-25)): better than `vae-v2` (0.59 m), short of `sup16` (0.22 m from one Frame). `vae-v2` passes the same 1.0 m bar and its WAM still crashes in 95.8 % of `gate` episodes, so a good readout alone promises nothing. This ticket tests it with one training Run.

HITL. The user approved the plan, the decision rule and at most $1.15 of rented time on 2026-12-25, before training.

## Plan (approved 2026-12-25)

One Run, `dino-big-64k`: the recipe of `runs/wam/20261221-2148-vae-big-64k` with only the Encoder changed.

- Encoder `runs/dino/20261220-2302-dinov3-s16-split` (C = 32), Dataset v2, d=384, depth 12, 64k steps, batch 32, lr 3e-4, seed 0, no DAgger. 26.16M params against 26.11M (wider Frame Tokens in and out).
- **Action normalisation pinned to the old constants.** Since b57e455 a new Run on Dataset v2 measures its own (throttle std 0.477, not 0.373). That would be a second change and would make the action losses incomparable with `vae-big-64k` and `full-big-64k`.

      uv run python -m wam.latents build --encoder runs/dino/20261220-2302-dinov3-s16-split --data data/step3-v2 --device cuda
      uv run python -m wam.policy train --name dino-big-64k --encoder runs/dino/20261220-2302-dinov3-s16-split \
          --data data/step3-v2 --steps 64000 --set d=384 --set depth=12 \
          --set 'action_mean=[0.0,0.077]' --set 'action_std=[0.618,0.373]' --latent-cache --device cuda

- Rented RTX 4090 through `wam.vast run`, uploading Dataset v2 and the Encoder's Run directory; the DINOv3 weights download from Hugging Face on the machine. Closed loops on the Mac, one at a time.
- **Preflight on the machine, before the cache is built:** CUDA works, and encoding the same Frames in batches of 1,024 and 64 agrees within 1e-4. The Latent cache's spot check needs that; on MPS the difference is exactly 0, on CUDA it is unmeasured. It also stops if the cache would take over 35 min to encode.
- Script: [run.sh](../prototypes/14-dinov3-wam/run.sh), one try, log `runs/dino-wam.log`.

## Decision rule (approved; fixed before training)

Reference values, all 64k steps, no DAgger:

| | `vae-v2` | `sup16` | halfway |
|---|---|---|---|
| offline steer RMSE, k ≤ 4 | 0.300 | 0.231 | 0.266 |
| offline steer RMSE, all k | 0.284 | 0.269 | |
| EMA val action loss | 0.346 | 0.231 | |
| offline `follow` | 95.8 % | 59.1 % | |
| `dev` crashes / median crash Tick | 100 % / 78.5 | 81.7 % / 213 | |
| `gate` crashes / median crash Tick | 99.2 % / 82 | 77.5 % / 256 | 88 % / |

1. **Offline.** Go on to `dev` if steer RMSE (k ≤ 4) is below 0.300 and `follow` ≥ 90 %. Otherwise stop: the better pose didn't reach the action.
2. **`dev` (60 episodes).** Go on to `gate` if the paired Δ crash Tick against `vae-big-64k` has a 95 % CI above 0. Otherwise stop.
3. **`gate` (120 episodes)**, against `vae-big-64k` on the same episodes:
   - **clear gain:** paired Δ crash Tick CI above 0 **and** crashes ≤ 88 % (halfway to `sup16`). The pose precision carries over; DAgger rounds on DINOv3 are the next proposal.
   - **some gain:** only the CI is above 0. Discuss with the user before spending more.
   - **no gain:** neither. Pose precision in the readout doesn't predict driving, and the next lever is how the WAM uses the Latents.
4. **Passing the v2 `gate`** (crashes ≤ 5 %) isn't expected without DAgger. If it happens, promotion is decided with the user: the Encoder is label-free, so it is possible.

Also report steer~lateral (Expert ≈ −0.5, `vae-v2` −0.06, `sup16` −0.17), Pace, and wrong / scored passages.

## Cost estimate

| | expected | worst case |
|---|---|---|
| rented | ≈ $0.45–0.65 | $1.15 (enforced by the run script; 2.5 h limit) |
| Mac: `dev`, then `gate` if earned | ≈ 0.8–1.5 h | ≈ 4–5 h if most episodes survive |

- Basis: `vae-big-64k` took 76 min and $0.40 in all. DINO adds the cache: 1.47M Frames, 11.2 GiB instead of 5.6. Its encoding speed on the 4090 is **not measured** (≈ 100 Frames/s on the Mac, where the cache would take ≈ 4 h).
- On the Mac the closed loop encodes three Frames per Tick, so DINO adds ≈ 30 ms per live episode and Tick: at most ≈ 27 min for `dev` and ≈ 54 min for `gate`.
- Left before this ticket: $14.17 of $20 rented, ≈ 9.5 of 40 Mac GPU-hours.
- Not included: DAgger. Three rounds cost ≈ $0.95 on `vae-v2` (failed tries left out) and $1.71 on `sup16`; that would be a separate decision.

## Limits

- One Run with one seed. The closed-loop comparison is paired over episodes, but doesn't cover the spread between training seeds.
- DINOv3 differs from `vae-v2` in more than pose precision (32 channels instead of 16, other features and video targets), so a gain can't be pinned on the pose alone.

## Check

- The offline numbers, and `dev` / `gate` as far as the rule allows, next to `vae-big-64k` and `full-big-64k`.
- The outcome by the rule above, agreed with the user.
- Rented cost and Mac GPU time.

## Results (2026-12-25)

[Results](../prototypes/14-dinov3-wam/RESULTS.md). Step 1 passed narrowly: steer RMSE (k ≤ 4) 0.289 against 0.300, `follow` 98.9 %. Step 2 stopped the ticket: `dev` crashes 100 %, median crash Tick 105 (`vae-v2` 78.5), paired Δ crash Tick **+2.7 [−47.6, +52.3]**, steer~lateral 0.07: no correction reflex. No `gate` run. Rented $0.61, Mac ≈ 0.3 h.

## Resolution (2026-12-25)

**No measurable gain: the most precise label-free pose readout we have doesn't turn into better driving by itself.** Reading agreed with the user. Stopped at step 2 of the rule, before the `gate`.

- A pose that a separate readout can recover from the Latents isn't enough. DINOv3 beats `vae-v2` on the readout and on the action loss, and the driving is about the same: every `dev` episode crashes and the steer doesn't react to the lateral offset.
- Limits: one training seed, no DAgger, and a CI of about ± 50 Ticks.
- No DAgger on DINOv3. Reading the lateral offset from the WAM's hidden layers was considered and dropped with the user: it would explain the crashes, not reduce them, and either answer leads to more work with poor odds.
- Run `runs/wam/20261225-1115-dino-big-64k`, not promoted.
