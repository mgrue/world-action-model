# A pretrained Encoder kind and its readout screen

Labels: wayfinder:prototype
Status: open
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
