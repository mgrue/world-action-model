# Research: a pretrained frozen Encoder

Labels: wayfinder:research
Status: closed
Assignee: mgrue
Blocked by:
Parent: ../MAP.md

## Question

Which 1–2 pretrained vision models are the best candidates for a frozen, label-free Encoder `kind` on world v2? It must turn a 64 × 64 Frame into a (C, 8, 8) grid (the `wam.encoder` protocol) that keeps a car of ≈ 7 × 4 px with its nose (≈ 15 px) against random backgrounds. For each candidate: downloadable weights and licence, size and MPS speed (≈ 15k Frames/s isn't needed, but the readout and WAM training encode millions of Frames), input resolution and patch size, how to get an 8 × 8 grid (upscale, crop, pool), the native channel count and a label-free reduction to ≈ 16–32 channels (e.g. PCA), and any evidence on small-object or dense, local features.

AFK, no GPU budget. Findings in [research/pretrained-encoder.md](../research/pretrained-encoder.md).

## Check

- 1–2 recommended models with the facts above and sources, and a sketch of the Encoder `kind` (preprocessing, pooling, reduction) for [A pretrained Encoder kind and its readout screen](08-a-pretrained-encoder-kind-and-its-readout-screen.md).

## Comments

### Resolution (2026-12-15)

Desk research by a subagent, 0 GPU-hours, no downloads. Findings: [research/pretrained-encoder.md](../research/pretrained-encoder.md).

1. **One Encoder `kind`, `dino`, screened with two weight sets:** DINOv3 ViT-S/16 (timm `vit_small_patch16_dinov3.lvd1689m`, 21.6 M params, DINOv3 License; the best small-model dense and keypoint numbers) and DINOv2 ViT-S/14 with registers (timm `vit_small_patch14_reg4_dinov2.lvd142m`, 22.1 M, Apache-2.0, ungated). DINOv2 is the direct prior art: DINO-WM drives a world model on its frozen patch tokens. The fallback is DINOv3 ConvNeXt-T.
2. **Ruled out:** CLIP-style models (weak dense keypoints) and ImageNet-supervised CNNs.
3. **The sketch:**
   - upscale 64 → 256 (patch 16) or 224 (patch 14), bilinear, ImageNet normalisation;
   - take the last block's patch tokens (block 8 as a variant), giving 16 × 16 × 384;
   - fold each 2 × 2 into one cell (space-to-depth), giving 8 × 8 × 1536;
   - PCA to C = 32, one basis shared by all cells: 16 components from ordinary PCA, 16 from **within-episode PCA**. Within an episode the Track, Look and camera are fixed, so the differences are mostly the car. Label-free, with no `car_mask`;
   - then the usual per-channel normalisation, `can_decode=False`.
4. **Open for ticket 08:**
   - nothing tests objects of ≈ 7 × 4 px; plain PCA likely drops the car, and the within-episode split is untested;
   - M1 Pro speed is a FLOP-based guess (≈ 100–200 Frames/s at 256);
   - a WAM would need cached Latents (≈ 2–4 GPU-hours, 3–6 GB);
   - whether a torchvision build exists for this torch and Python 3.14 (timm needs it; torch.hub DINOv2 doesn't);
   - whether the timm DINOv3 weights are ungated;
   - bicubic resampling on MPS.
