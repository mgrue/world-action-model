# World v2 WAM gap: recipe or State

Labels: wayfinder:map
Status: closed (2026-12-25) — question answered, see RESULTS.md; the stretch goal (a WAM that passes the `gate`) was not reached
Tracker: local markdown — tickets are files in `issues/`, each with `Parent: ../MAP.md`.
Ticket header fields: `Labels:` (wayfinder type), `Status:` (open/closed), `Assignee:` (empty = unclaimed — the claim), `Blocked by:` (ticket files; unblocked when all are closed).
Frontier = open, unblocked, unassigned tickets in `issues/`.

## Destination

An answer, with numbers, to: **with pose-readable Latents (`sup16`), is the remaining closed-loop gap on world v2 the WAM recipe, the missing State, or both?** The stretch goal is a WAM that passes the v2 closed-loop `gate` set. The map records the best `gate` result it reached either way.

Done when these exist, or the **40 GPU-hour** budget is spent (then the map records what it has):

- the recipe diagnosis: a Scheme sweep and four Screens on `sup16`, the Screen winner trained at full length with its `gate` verdict, and the winner re-run on `vae-v2`, the real label-free Encoder;
- the State diagnosis: a WAM on `sup16` with a Pose State Token, Screened and trained at full length, with its `gate` verdict;
- the pretrained-Encoder branch: a frozen pretrained Encoder kind with its readout version 2 screen, and a WAM on it only if it clearly beats the label-free plateau;
- a write-up in `RESULTS.md` here and a paragraph in PLAN.md.

Side-track of [World v2 models](../world-v2-models/MAP.md), charted with the user on 2026-12-15. That map's answer was "no": `wam-v2` on `vae-v2` crashes within ≈ 2 s, and even the WAM on the pose-supervised `sup16` crashes in 98 % of `gate` episodes ([A WAM on the pose-supervised Encoder](../world-v2-models/issues/10-a-wam-on-the-pose-supervised-encoder.md)).

## Notes

- Domain: learning project, a toy world action model mirroring FLUX 3 Action (`PLAN.md`, `README.md`). Vocabulary follows repo-root `CONTEXT.md`, which gained **Pose State Token** and **Screen** for this map.
- **This map trains models** through the existing CLIs (`wam.policy train --encoder … --set KEY=VALUE`, `wam.closedloop eval`, `wam.readout eval`). New code goes in `src/` with tests when a ticket needs it. Throwaway code stays in `prototypes/`.
- **Budget: 40 GPU-hours** on the one M1 Pro (16 GB, MPS). Every ticket records the GPU time it used, and the map keeps the running total below. One job at a time on MPS. The user runs long jobs **overnight**, so tickets that train should leave a queue script (`prototypes/<ticket>/queue.sh`) that runs unattended under `caffeinate -i`, with progress printouts.
- **Rented CUDA GPU** (decided with the user, 2026-12-16): its own **$20 budget**, separate from the 40 GPU-hours. Train there with `--latent-cache --device cuda`; run closed loops on the Mac (Linux draws seeded Tracks differently in the last digit). Setup and machine choice: [Parallel rendering and a CUDA device](issues/10-parallel-rendering-and-a-cuda-device.md).
- Budget used: 30.8 h of 40 (Scheme sweep 1.5, Pose State Token switch 0.5, Recipe Screens 4.7, Parallel rendering and a CUDA device 1.0, The Screen winner at full length 3.2, DAgger on sup16 6.8, A Pose State Token Run on sup16 5.8, A pretrained Encoder kind and its readout screen 3.2, The winner on vae-v2 2.2, the three-Frame readout ≈ 1.6, A WAM on DINOv3 0.3). Rented: $6.44 of $20 (Parallel rendering and a CUDA device 0.30, The Screen winner at full length 0.80, DAgger on sup16 1.71, A Pose State Token Run on sup16 0.94, The winner on vae-v2 2.08, A WAM on DINOv3 0.61); `python -m wam.vast ledger`.
- **Baseline:** the WAM on `sup16` from the parent map (`runs/wam/20261214-2250-diag-sup16`; closed loop `runs/drive/20261215-0236-20261214-2250-diag-sup16`): `gate` crashes 98.3 %, median crash Tick 127 (8.5 s), Pace 0.176, steer vs lateral corr. −0.15 (the Expert's −0.51), offline steer RMSE 0.405.
- **Diagnostics stay Runs.** `sup16` (`runs/proto-nose/20261214-1213-sup16`, loaded from its Run directory) and every WAM on it or with a Pose State Token are never promoted. A Promoted Checkpoint is only possible for a WAM on a label-free Encoder that passes the `gate`.
- **Ranking rule for Screens** (decided at charting): 8k steps each, against an 8k baseline Screen of the unchanged recipe. Rank by the closed loop on the `dev` set (60 episodes): median crash Tick and the steer's correlation with the lateral offset. Offline numbers (EMA val action loss, k ≤ 4 steer RMSE) are a sanity check. The `gate` set is used only for full-length Runs.
- The verdict is the v2 closed-loop `gate` (crashes ≤ 5 %, Pace ratio ≥ 0.85, followed ≥ 95 %, balance 30–70 %). Robustness runs only on a `gate` pass.
- Crash-mode scripts from the parent map: [`crash_modes.py`, `steer_bias.py`](../world-v2-models/prototypes/09-closed-loop-wam-v2/).
- Git: single local repo, no branches. Commit to `master` with `Claim: <ticket> (world v2 WAM gap)` / `Resolve: <ticket> (world v2 WAM gap)`. `.scratch` is gitignored, so add with `git add -f`.

## Decisions so far

<!-- one line per closed ticket -->
- [Scheme sweep on the sup16 WAM](issues/01-scheme-sweep-on-the-sup16-wam.md) — the Scheme isn't the gap: all 15 points crash 98–100 % on `dev`; keep the default Scheme (replan every Tick; cfg_action=2 best but within noise); [results](prototypes/01-scheme-sweep/RESULTS.md)
- [A Pose State Token switch](issues/02-a-pose-state-token-switch.md) — `--set pose_token=true`: one privileged Token (lateral, cos/sin rel. heading, speed), 195 Tokens; privileged Driver labelled so, never promoted; off is bit-identical; certify PASS
- [Recipe Screens on sup16](issues/03-recipe-screens-on-sup16.md) — capacity helps most: the bigger network (d=384, depth 12) survives 2.3× longer on `dev` at 8k steps (Δ +39 Ticks, CI excludes 0); no video stream is worse, horizon 8 slightly better; no Screen has the correction reflex; [results](prototypes/03-recipe-screens/RESULTS.md)
- [Parallel rendering and a CUDA device](issues/10-parallel-rendering-and-a-cuda-device.md) — a Latent cache instead of parallel rendering (the Encoder, not rendering, was the cost): Mac 45 Windows/s for the bigger network, a rented RTX 4090 ≈ 440 with `--device cuda`, TF32 off; rented time has its own $20 budget; closed loops stay on the Mac
- [The Screen winner at full length](issues/05-the-screen-winner-at-full-length.md) — no `gate` pass, but the best `sup16` WAM so far: the bigger network at 64k steps crashes 77.5 % (baseline 98.3 %), 18.3 % finish, median crash Tick 256; steps helped more than capacity; the correction reflex doesn't move (−0.17); [results](prototypes/05-winner-full-length/RESULTS.md)
- [Research: a pretrained frozen Encoder](issues/07-research-a-pretrained-frozen-encoder.md) — one `dino` Encoder kind, screened with DINOv3 ViT-S/16 and DINOv2 ViT-S/14 reg4: patch tokens at 16 × 16, 2 × 2 fold to 8 × 8, PCA to 32 channels with half the basis from within-episode differences (the car). Small-object fit untested; [findings](research/pretrained-encoder.md)
- [DAgger on sup16](issues/09-dagger-on-sup16.md) — missing recovery data was a main cause: three rounds cut `gate` crashes 77.5 % → 22.5 % (median crash Tick 900, Pace 0.773), still FAIL; gains in rounds 1–2, reflex −0.17 → −0.23; instruction following didn't improve (27 % of `outer`/`inner` Fork passages wrong); best `sup16` WAM `runs/wam/20261216-2051-dagger-r3`; [results](prototypes/09-dagger/RESULTS.md)
- [A Pose State Token Run on sup16](issues/04-a-pose-state-token-run-on-sup16.md) — the missing State is not the gap: with the exact pose (bigger network, DAgger rounds 1–3 plus its own round 4) the `gate` gives 15.0 % crashes and 83.3 % followed, within noise of round 3 for both; the pose buys lane keeping (dist 0.22 → 0.06 m, Pace 0.894) but not fewer crashes or right Branches; [results](prototypes/04-pose-token/RESULTS.md)
- [A pretrained Encoder kind and its readout screen](issues/08-a-pretrained-encoder-kind-and-its-readout-screen.md) — frozen DINO doesn't beat the label-free plateau: it places the car (lateral with the true direction 0.52 m) and reads the scene (branch 96.8 %), but front vs back stays at 55–74 % (plateau 79–91 %), so lateral p95 3.2–3.4 m fails the bar (≤ 1.0 m, nose ≥ 95 %); no WAM on it; [results](prototypes/08-dino/RESULTS.md) **Revised 2026-12-25:** that was one Frame; with the WAM's three, DINOv3 passes the bar (lateral p95 0.43 m, nose 99.95 %; `vae-v2` 0.59 m); [results](RESULTS.md#the-three-frame-readout-2026-12-25)
- [The winner on vae-v2](issues/06-the-winner-on-vae-v2.md) — for the label-free WAM the gap is the Encoder: the `sup16` winner's recipe (64k bigger network + 3 DAgger rounds) on `vae-v2` gives `gate` crashes 95.8 % (median crash Tick 112; `wam-v2` 100 %, `sup16` 22.5 %), 4–6 % of the `sup16` gain; no correction reflex (steer~lateral −0.02), DAgger starved by early crashes; [results](prototypes/06-vae-v2/RESULTS.md)
- [The write-up](issues/13-the-write-up.md) — [RESULTS.md](RESULTS.md) and a PLAN.md §12 paragraph: recipe was the larger gap on `sup16`, the State is not the gap, the Encoder is the gap for the label-free WAM; no WAM passes the `gate`; [RL fine-tuning on sup16](issues/11-rl-fine-tuning-on-sup16.md) and [Instruction following at the Fork](issues/12-instruction-following-at-the-fork.md) stayed open at the user's call, and were closed as not pursued on 2026-12-25. Corrected 2026-12-25: front vs back was a single-Frame readout result, and following at the Fork depends on the Encoder
- [A WAM on DINOv3](issues/14-a-wam-on-dinov3.md) — no measurable gain from the most precise label-free Encoder: better offline (action loss 0.275 vs 0.346), but `dev` crashes 100 % and paired Δ crash Tick +2.7 [−47.6, +52.3] vs `vae-v2`; no correction reflex; stopped before the `gate`; a readable pose alone isn't enough; [results](prototypes/14-dinov3-wam/RESULTS.md)

## Not yet specified

Nothing: the map is closed. An attempt that changes what the WAM sees (a bigger or marked car, a higher resolution, a view centred on the car) would be a new map.

## Out of scope

<!-- 2026-12-25, with the user: "A WAM on the pretrained Encoder" moved back into scope, because DINOv3 beats the label-free plateau with three Frames: issues/14-a-wam-on-dinov3.md -->

- Pose-label training signals for a promoted Encoder (ruled out on the parent map); `sup16` and the Pose State Token are diagnostics only.
- Changing world v2 (simulator, Tracks, Looks, Expert, Observation, gates) or a world v3 (zoom, ego-centric crop, a bigger or marked car).
- Spending past 40 GPU-hours on the Mac, or past $20 of rented GPU time, without the user redrawing the budget.
