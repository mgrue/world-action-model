# Research: a pretrained frozen Encoder

Ticket: [07 Research: a pretrained frozen Encoder](../issues/07-research-a-pretrained-frozen-encoder.md), feeding [08](../issues/08-a-pretrained-encoder-kind-and-its-readout-screen.md). Desk research only, with no downloads and no GPU time (0 GPU-h). Every throughput figure below is an estimate, not a measurement.

## Recommendation

Build one Encoder `kind`, `dino`, that loads any timm ViT. Screen it with two weight sets:

1. **DINOv3 ViT-S/16 distilled** (`timm: vit_small_patch16_dinov3.lvd1689m`, 21.6 M params, 4 registers, RoPE). It has the best dense and keypoint numbers among the small backbones: NAVI geometric keypoints 56.3 vs 53.4 for DINOv2-S, NYU depth 0.403 vs 0.446, ADE20k 47.0 vs 45.5. Its RoPE positions need no resampling at an off-size input, and its feature maps are reported as "stable and consistent across resolutions".
2. **DINOv2 ViT-S/14 with registers** (`timm: vit_small_patch14_reg4_dinov2.lvd142m`, 22.1 M params). It is the most directly relevant prior art: DINO-WM drives a world model on frozen DINOv2 ViT-S/14 patch tokens. Its Apache-2.0 weights are ungated. Within the S size its dense numbers are close to DINOv3 (SPair 51.6 vs 50.4).

Use the patch tokens at 4× upscale (16×16 tokens), fold 2×2 → 8×8 with space-to-depth, then PCA to C = 32 fitted label-free. The PCA basis takes 16 components from ordinary PCA (background and road) and 16 from within-episode PCA (what moves, which is the car).

Not recommended:
- **CLIP-style models.** SigLIP 2 and PE-core are far weaker on dense keypoints. At B size on SPair: SigLIP 2 32.8, PE-core 13.7, DINOv3 57.2. CLIP is also the weakest family in 3D-awareness probes.
- **ImageNet-supervised CNNs.** A supervised ConvNeXt-T scores 24.8 ADE20k mIoU against 42.7 for its DINOv3-distilled twin. In DINO-WM, an ImageNet ResNet-18 trails the DINOv2 patch tokens badly (Push-T 0.20 vs 0.90).
- **DINOv3 ConvNeXt-T** (27.8 M params, any input size, no positional embedding) is the fallback if the ViTs are too slow or have MPS trouble. Its dense numbers are lower than the ViT-S (ADE20k 42.7 vs 47.0).

## Comparison

| | DINOv3 ViT-S/16 | DINOv2 ViT-S/14 reg4 | DINOv3 ConvNeXt-T (fallback) |
|---|---|---|---|
| Weights | timm `vit_small_patch16_dinov3.lvd1689m`; HF `facebook/dinov3-vits16-pretrain-lvd1689m` (gated); torch.hub `dinov3_vits16` (Meta request form) | timm `vit_small_patch14_reg4_dinov2.lvd142m`; torch.hub `dinov2_vits14_reg` (ungated) | timm `convnext_tiny.dinov3_lvd1689m`; torch.hub `dinov3_convnext_tiny` |
| Licence | DINOv3 License (custom, royalty-free, includes derivatives; redistribution must carry the licence; publications must acknowledge) | Apache-2.0 | DINOv3 License |
| Params | 21.6 M | 22.1 M | 27.8 M |
| Native training input | 256 (timm cfg); high-res adaptation at 512/768 | 518 (timm cfg) | 224 (timm cfg) |
| Patch / stride | 16 | 14 | stages at strides 4/8/16/32 (96/192/384/768 ch) |
| Dim | 384 | 384 | 384 at stride 16 |
| 64 → 256 (/16) or 224 (/14) | 16×16×384 | 16×16×384 | stage 3: 16×16×384; stage 4: 8×8×768 |
| 64 → 128 or 112 | 8×8×384 directly | 8×8×384 directly | stage 3: 8×8×384 |
| Positions | RoPE, nothing to resample | learned absolute positions, bicubic-resampled from 37×37 | none |
| Compute per Frame (estimated) | ≈ 6 GMACs at 256; ≈ 1.5 at 128 | ≈ 6 at 224; ≈ 1.5 at 112 | ≈ 5.9 at 256; ≈ 1.5 at 128 |
| M1 Pro MPS throughput (**guess**, fp32, batch 256) | ≈ 100–200 Frames/s at 256; ≈ 400–700 at 128 | same as DINOv3-S | similar or a little faster (convs suit MPS) |
| Dense evidence (Table 14 of the DINOv3 paper, S size) | NAVI 56.3, SPair 50.4, ADE 47.0, NYU 0.403 | NAVI 53.4, SPair 51.6, ADE 45.5, NYU 0.446 | ADE 42.7, NYU 0.448 (at 512) |

How I estimated the throughput: about 2.6 TMAC/s fp32 peak for the 16-core M1 Pro GPU, at 25–40 % utilisation. Stopping after the chosen block (`stop_early=True`) and fp16 should each save some time. Ticket 08 should time 1,000 Frames before committing.

## Sketch of the `dino` kind

The kind lives in `src/wam/dino.py` (ticket 08), and `encoder.KINDS["dino"] = _load_dino` registers it. Its Checkpoint `checkpoints/<name>/` holds three files:
- `card.json`: `kind: "dino"`, the timm model name, weights tag and SHA-256, `input_size`, `interp`, `block`, `fold`, `C`, the PCA fit seed and stream, and the provenance.
- `pca.pt`: the mean μ (D) and basis W (D × C).
- `norm.pt`: the per-channel mean and std.

`grid = (C, 8, 8)`, `can_decode = False`, and `decode` raises.

1. **Preprocess.** Convert uint8 (B, 64, 64, 3) to float in [0, 1], then permute to (B, 3, 64, 64). Resize to 256 (/16) or 224 (/14) with `F.interpolate(mode="bilinear", align_corners=False)`. Antialiasing is irrelevant when upscaling. Then apply the ImageNet normalisation (mean 0.485/0.456/0.406, std 0.229/0.224/0.225), which is the same for both models. Nearest-neighbour resizing keeps the car's hard edges and is the one-line ablation.
2. **Backbone.** Use `timm.create_model(name, pretrained=True, img_size=S)`. For DINOv2 this resamples the position embedding once, on CPU at load time, so no per-forward bicubic runs on MPS. Then `.eval()`, `requires_grad_(False)`, and move to MPS.
3. **Features.** Use `forward_intermediates(x, indices=[block], norm=True, stop_early=True, intermediates_only=True)`, which returns NCHW (B, 384, 16, 16) with the prefix and register tokens dropped. Default to the last block, and screen block 8 as a variant. Intermediate layers keep more positional information, and Amir et al. find that positional bias changes gradually through the layers.
4. **To 8×8.** `F.pixel_unshuffle(f, 2)` gives (B, 1536, 8, 8). It keeps where the car sits inside each 8-px cell, which the readout needs: `sup16` reaches a lateral p95 of 0.22 m, about 0.35 px. A 2×2 average pool (384 dims) is the cheaper variant. The 128/112 input gives 8×8 natively and is about 4× cheaper. In that case the car (≈ 14×8 px after upscaling) sits inside one or two tokens, so heading must survive inside a token.
5. **PCA to C, label-free.** Treat each cell vector as one sample, so one basis is shared by all 64 cells. This stays translation-consistent for the conv readout.
   - Fit on train-Look Frames from their own FrameSampler / ClipSampler stream, not streams 13 or 14: 4,096 Frames × 64 cells ≈ 262 k samples of 1536 dims. A covariance in float64 on CPU plus `torch.linalg.eigh` is seconds of work.
   - **Risk-driven split.** The car covers about 1–2 of the 64 cells. Plain PCA's top components will therefore describe grass and road, and can drop the car.
     - Fit **C/2 components by ordinary PCA**: road, kerb and background.
     - Fit **C/2 components on within-episode residuals**: feature(t) minus the mean over a ClipSampler clip of the same episode, for example offsets (0, 30, …, 270). The Look, the Track and the camera are static over an episode, so the residual is essentially the car. No pose labels and no `car_mask` are used.
     - Orthogonalise the second set against the first, and keep W = [W_bg | W_car].
6. **Normalise.** Apply `encoder.normalisation(encode_raw, es)` (16,384 Frames, stream 14) after PCA, as for any kind, and store the statistics in the card.
7. **Cost.** Readout v2 encodes 131 k Displaced train Frames plus val Frames: an estimated 15–25 min extra at 256, a few minutes at 128. A WAM on this Encoder must cache Latents, because online encoding of about 20 Frames per Window is too slow. The 4,800 × 300 train Frames take about 1.4 M × 32 × 64 × 2 B ≈ 5.9 GB as fp16 at C = 32, or 3 GB at C = 16. Encoding them once is an estimated 2–4 GPU-h at 256.

## Risks

- **Tiny-object fidelity is untested.** No source evaluates objects of 7×4 px. The evidence covers parts, keypoints and orientation at natural-image scale:
  - DINO-WM Push-T needs the T-block's orientation, and works at 224 from frozen patches.
  - Orient Anything's DINOv2 initialisation beats CLIP and MAE for orientation (azimuth Acc@22.5° 71.9 vs 58.4), but there the encoder was fine-tuned.

  Ticket 08's readout is the real test.
- **Domain gap.** These are flat, rendered, procedurally textured Frames upscaled 3.5–4×, far from the LVD natural photos. DINOv3 reports slightly worse global performance at low resolution.
- **PCA discards the car.** The within-episode split mitigates this. If nose accuracy stays at plateau level, try C = 32 from the residual PCA alone plus a few background components, before blaming the backbone.
- **Registers.** High-norm artifacts appear in DINOv2 ViT-L and above, not ViT-S, so registers matter little at S. They are harmless and cost 4 tokens.
- **Dependencies.**
  - `timm` pulls in `torchvision`, `huggingface_hub` and `safetensors`. A torchvision build matching torch 2.15 and Python 3.14 must exist, and I have not checked that it does. The fallback is torch.hub for DINOv2, which needs only torch.
  - DINOv3's official weights are gated: the Meta form for torch.hub, or an HF agreement. The timm mirror shows no gating notice, but I could not verify that it is ungated.
  - The DINOv3 License is custom but permits this use.
- **MPS.**
  - `aten::upsample_bicubic2d` has been reported missing on MPS (a third-party report), which is why step 2 resizes the positions once at load and step 1 uses bilinear.
  - SDPA, LayerNorm and GELU are standard on MPS.
  - Check fp16 against fp32 before using it.
  - I found no DINO-specific MPS issues, but none were searched for in torch 2.15 specifically.
- **Budget.** Caching the WAM-training Latents at 256 could cost 2–4 of the 40 GPU-h. Size the cache after the readout verdict.

## Sources

- DINOv3 paper, Siméoni et al. 2025, arXiv:2508.10104: Table 4 (keypoints vs SigLIP 2 / PE), Table 14 (distilled S/B/L vs DINOv2 / SigLIP 2 / PE), Table 15 (ConvNeXts), §5.1 (resolution). https://arxiv.org/abs/2508.10104
- DINOv3 repo, model list, hub names and licence: https://github.com/facebookresearch/dinov3 and https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md
- DINOv3 ViT-S/16 model card (gated, 4 registers, RoPE, dense numbers): https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m
- timm cards: https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m, https://huggingface.co/timm/vit_small_patch14_reg4_dinov2.lvd142m, https://huggingface.co/timm/convnext_tiny.dinov3_lvd1689m
- DINOv2 repo (Apache-2.0, torch.hub names): https://github.com/facebookresearch/dinov2. DINOv2 paper: https://arxiv.org/abs/2304.07193
- Darcet et al., Vision Transformers Need Registers (outliers only from ViT-L in DINOv2): https://arxiv.org/abs/2309.16588
- DINO-WM, Zhou et al. 2024 (frozen DINOv2 patch tokens vs CLS / R3M / ResNet, Table 2): https://arxiv.org/abs/2411.04983
- El Banani et al., Probing the 3D Awareness of Visual Foundation Models (DINOv2 best, CLIP poor): https://arxiv.org/abs/2404.08636
- Orient Anything (DINOv2 vs CLIP / MAE initialisation, Table 5): https://arxiv.org/abs/2412.18605
- Amir et al., Deep ViT Features as Dense Visual Descriptors: https://arxiv.org/abs/2112.05814
- timm API (`forward_intermediates`, `img_size` / `set_input_size`, `dynamic_img_size`), via Context7: https://github.com/huggingface/pytorch-image-models/blob/main/hfdocs/source/feature_extraction.mdx
- bicubic upsampling on MPS (third-party report): https://github.com/kijai/ComfyUI-SUPIR/issues/47
