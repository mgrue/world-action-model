# A pretrained Encoder kind and its readout screen

Labels: wayfinder:prototype
Status: open
Assignee:
Blocked by: 07-research-a-pretrained-frozen-encoder.md
Parent: ../MAP.md

## Question

Does a frozen pretrained Encoder beat the label-free plateau? Build the candidate from [Research: a pretrained frozen Encoder](07-research-a-pretrained-frozen-encoder.md) as a new Encoder `kind` (no pose labels anywhere, including the channel reduction), and run readout version 2 on val (≈ 12 min). The plateau of nine label-free recipes: lateral p95 2.1–2.96 m, rel. heading p95 20.6–24.7°, nose 79–91 %. `sup16`: 0.222 m / 8.3°, nose 99.8 %.

HITL: the bar for "clearly beats the plateau", which graduates the fog patch "A WAM on the pretrained Encoder", is set with the user before the readout runs. Budget ≈ 1–2 GPU-hours.

## Check

- The readout v2 val table next to the plateau and `sup16`, with nose accuracy and lateral with the true direction.
- The bar and the verdict against it.
- GPU time used.
