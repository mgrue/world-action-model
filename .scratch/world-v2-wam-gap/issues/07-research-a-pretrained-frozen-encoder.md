# Research: a pretrained frozen Encoder

Labels: wayfinder:research
Status: open
Assignee:
Blocked by:
Parent: ../MAP.md

## Question

Which 1–2 pretrained vision models are the best candidates for a frozen, label-free Encoder `kind` on world v2? It must turn a 64 × 64 Frame into a (C, 8, 8) grid (the `wam.encoder` protocol) that keeps a car of ≈ 7 × 4 px with its nose (≈ 15 px) against random backgrounds. For each candidate: downloadable weights and licence, size and MPS speed (≈ 15k Frames/s isn't needed, but the readout and WAM training encode millions of Frames), input resolution and patch size, how to get an 8 × 8 grid (upscale, crop, pool), the native channel count and a label-free reduction to ≈ 16–32 channels (e.g. PCA), and any evidence on small-object or dense, local features.

AFK, no GPU budget. Findings in [research/pretrained-encoder.md](../research/pretrained-encoder.md).

## Check

- 1–2 recommended models with the facts above and sources, and a sketch of the Encoder `kind` (preprocessing, pooling, reduction) for [A pretrained Encoder kind and its readout screen](08-a-pretrained-encoder-kind-and-its-readout-screen.md).
