# A pretrained Encoder kind and its readout screen

Labels: wayfinder:prototype
Status: closed
Assignee: mgrue
Blocked by: 07-research-a-pretrained-frozen-encoder.md
Parent: ../MAP.md

## Question

Does a frozen pretrained Encoder beat the label-free plateau? Build the candidate from [Research: a pretrained frozen Encoder](07-research-a-pretrained-frozen-encoder.md) as a new Encoder `kind` (no pose labels anywhere, including the channel reduction), and run readout version 2 on val (≈ 12 min). The plateau of nine label-free recipes: lateral p95 2.1–2.96 m, rel. heading p95 20.6–24.7°, nose 79–91 %. `sup16`: 0.222 m / 8.3°, nose 99.8 %.

HITL: the bar for "clearly beats the plateau", which graduates the fog patch "A WAM on the pretrained Encoder", is set with the user before the readout runs. Budget ≈ 1–2 GPU-hours.

## Check

- The readout v2 val table next to the plateau and `sup16`, with nose accuracy and lateral with the true direction.
- The bar and the verdict against it.
- GPU time used.

## Comments

- 2026-12-15, from [Research: a pretrained frozen Encoder](07-research-a-pretrained-frozen-encoder.md): build the `dino` kind from the [findings](../research/pretrained-encoder.md)' sketch and screen **both** weight sets (DINOv3 ViT-S/16, DINOv2 ViT-S/14 reg4) on readout v2 val. Before writing code:
  - check that timm and torchvision install for this torch and Python 3.14 (else load DINOv2 with torch.hub);
  - check that the timm DINOv3 weights download without a gate;
  - measure Frames/s on MPS.

  Compare plain PCA with the within-episode split. Download needs the user's OK: it's an outside service.
- 2026-12-20, the bar (agreed with the user before the readout): **lateral p95 ≤ 1.0 m and nose ≥ 95 %** on the val `gate` cell (held-out Tracks × training Looks), "halfway to `sup16`". Passing it graduates "A WAM on the pretrained Encoder". Pre-checks: `timm` 1.0.32 and torchvision 0.29.2 install with torch 2.15 / Python 3.14; both weight sets download from Hugging Face without a gate (timm mirrors, 21.6 M params each); MPS matches CPU to 1e-4; ≈ 97 Frames/s at 256 px (DINOv3) and 95 at 224 (DINOv2), 433 at 128. Code: `wam.dino` (e830d8f); queue [prototypes/08-dino/queue.sh](../prototypes/08-dino/queue.sh), log `runs/dino-08.log`.
- 2026-12-21, readouts done ([results](../prototypes/08-dino/RESULTS.md)): all three fail the bar. DINOv3 split 3.38 m / nose 59 %, DINOv2 split 3.33 m / 64 %, DINOv2 plain 3.44 m / 55 %. Position and axis are at or slightly above the plateau (lateral with the true direction 0.52 m), branch 96.8 %, but front vs back is near chance. Open with the user: one nose-aimed variant (block 8, nearest upscaling; or a higher input resolution) before resolving, or resolve now.
- 2026-12-21, nose-aimed variant ([results](../prototypes/08-dino/RESULTS.md#nose-aimed-variant-2026-12-21)): DINOv2 split, block 8, nearest upscaling: lateral p95 3.17 m, nose 74.1 % (+10 over the last block), lateral with the true direction 0.61 m, branch 95.6 %. Fails the bar; the nose stays below the plateau's 79–91 %. Ticket 08 used ≈ 3.2 Mac GPU-hours.

### Resolution (2026-12-21)

**A frozen pretrained Encoder doesn't beat the label-free plateau: frozen DINO finds the car, its axis and the scene, but not its front vs back.** All four screens fail the bar agreed in advance (lateral p95 ≤ 1.0 m and nose ≥ 95 % on the val `gate` cell). So "A WAM on the pretrained Encoder" is not built. Reading agreed with the user. [Results](../prototypes/08-dino/RESULTS.md).

| val, `gate` cell | plateau (9 label-free) | DINOv3 split | DINOv2 split | DINOv2 plain | DINOv2 split, block 8, nearest | `sup16` |
|---|---|---|---|---|---|---|
| lateral p95 | 2.10–2.96 m | 3.38 m | 3.33 m | 3.44 m | 3.17 m | 0.22 m |
| nose | 79–91 % | 59.4 % | 64.1 % | 55.0 % | 74.1 % | 99.8 % |
| lateral with the true direction, p95 | 0.60–0.92 m | 0.52 m | 0.59 m | 0.60 m | 0.61 m | 0.22 m |
| branch | 92.2–96.7 % | 96.8 % | 96.3 % | 96.0 % | 95.6 % | 97.3 % |

- Position, axis and branch are at or slightly above the plateau; the nose is near chance with the last block and reaches 74 % with an earlier block and nearest upscaling, still below the plateau. A wrong nose flips the lateral sign, so lateral p95 is worse than predicting 0 (1.91 m).
- The label-free bottleneck is front vs back, for the trained recipes and for frozen DINO alike.
- Not tried: a higher input resolution (≈ 2.5–3 h on the Mac; at best it would reach the plateau, not the bar), a fine-tuned backbone, V-JEPA 2.
- Code kept: `wam.dino` (the `dino` Encoder kind with `--block`, `--interp`, split or plain PCA), tests in `tests/test_wam_dino.py`.
- GPU time: Mac ≈ 3.2 h; rented $0.

### Addendum (2026-12-25): the failure was a single-Frame result

The screen read one Frame, but the WAM sees three (t − 6, t − 3, t). The same gate head on three Frames, val `gate` cell, mean of two seeds:

| | DINOv3 split, one Frame repeated (control) | DINOv3 split, three Frames | bar |
|---|---|---|---|
| lateral p95 | 3.41 m | **0.43 m** | ≤ 1.0 m |
| nose | 57.6 % | **99.95 %** | ≥ 95 % |

- **DINOv3 passes the bar with three Frames**, and reads the pose more precisely than `vae-v2` does with three (lateral p95 0.59 m). "The label-free bottleneck is front vs back" holds for one Frame only.
- So the reason given above for not building a WAM on the pretrained Encoder no longer holds. Whether to build one is open, for the user to decide. The readout doesn't promise that it drives: `vae-v2` passes the same bar with three Frames and its WAM still crashes.
- The DINOv2 variants weren't rerun. Details: [RESULTS.md](../RESULTS.md#the-three-frame-readout-2026-12-25).
