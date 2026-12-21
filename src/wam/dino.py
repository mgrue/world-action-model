"""The `dino` Encoder kind: a frozen pretrained timm ViT (DINOv3 / DINOv2) → (C, 8, 8) Latents, label-free.

    python -m wam.dino build --name dinov3-s16                 # fit the PCA + normalisation → runs/dino/<stamp>-<name>/
    python -m wam.dino build --name dinov2-s14 --model dinov2-s14 --pca plain
    python -m wam.readout eval runs/dino/<stamp>-dinov3-s16 --split val

Pipeline (world v2 WAM gap, ticket 08; research/pretrained-encoder.md):
1. uint8 (B, 64, 64, 3) → [0, 1] → upscale (`interp`: bilinear, or nearest to keep the car's few pixels sharp) to `input_size` (16 patches a side) → ImageNet normalisation;
2. the backbone's patch tokens after block `block` (final norm applied): (B, D, 16, 16);
3. `pixel_unshuffle(2)` → (B, 4D, 8, 8), which keeps where the car sits inside each 8-px cell;
4. PCA to C channels, one basis shared by all 64 cells, fitted label-free on train-Look Frames:
   `split` = C/2 components of ordinary PCA (road, kerb, background) plus C/2 of within-episode residuals
   (a cell's feature minus its mean over a Clip of the same episode: the Look, Track and camera are static, so
   what is left is the car), orthogonal to the first; `plain` = C components of ordinary PCA;
5. per-channel normalisation (`encoder.normalisation`, 16,384 Frames, stream 14).

No pose labels and no car mask are used anywhere. A built Encoder is a Run directory (config.json = its card,
pca.pt, norm.pt); the backbone weights come from timm's Hugging Face cache and are checked by a SHA-256 over
their tensors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from toycar.dataset import DEFAULT_DIR, open_dataset

from . import encoder as E
from .compressor import pick_device
from .data import ClipSampler, FrameSampler
from .runs import _git_info, _new_run_dir, _now, _rel, _sha256, data_path

KIND = "dino"
MODELS = {  # short name → (timm name, input size giving 16 × 16 patch tokens)
    "dinov3-s16": ("vit_small_patch16_dinov3.lvd1689m", 256),
    "dinov2-s14": ("vit_small_patch14_reg4_dinov2.lvd142m", 224),
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TOKENS = 16  # patch tokens a side before the 2 × 2 fold
FOLD = 2
DEFAULT_C = 32
FIT_FRAMES = 4096  # Frames for the ordinary PCA (× 64 cells)
FIT_CLIPS = 512  # Clips for the residual PCA (× 10 Frames × 64 cells)
CLIP_OFFSETS = tuple(range(0, 300, 30))  # 0, 30, …, 270
FIT_SEED = 0
FRAME_STREAM = 20  # ordinary PCA Frames (streams 0–14 are taken)
CLIP_STREAM = 21  # residual PCA Clips
CHUNK = 128  # Frames per backbone call (256 × 256 inputs)
INTERPS = ("bilinear", "nearest")
RUNS_DIR = Path("runs/dino")


def weights_sha256(model: torch.nn.Module) -> str:
    """SHA-256 over the backbone's tensors (sorted names, float32 bytes): the identity of its weights."""
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().float().numpy().tobytes())
    return h.hexdigest()


def create_backbone(timm_name: str, input_size: int, *, pretrained: bool = True, model_kwargs: dict | None = None):
    """The frozen timm backbone at `input_size` (positions resized once, at load, on CPU)."""
    import timm  # the `model` group; imported here so the rest of wam doesn't need it

    if not pretrained:
        torch.manual_seed(0)  # tests: a reproducible random backbone
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = timm.create_model(timm_name, pretrained=pretrained, img_size=input_size, num_classes=0,
                              **(model_kwargs or {}))
    return m.eval().requires_grad_(False)


class DinoEncoder:
    """A frozen `dino` Encoder (the `encoder.Encoder` protocol); `can_decode` is False."""

    kind = KIND
    can_decode = False

    def __init__(self, backbone: torch.nn.Module, cfg: dict, *, pca_mean: Tensor | None = None,
                 pca_basis: Tensor | None = None, norm_mean: Tensor | None = None, norm_std: Tensor | None = None,
                 device=None, name: str | None = None) -> None:
        self.device = pick_device(device)
        self.backbone = backbone.to(self.device)
        self.cfg = cfg
        self.card = cfg
        self.name = name
        self.input_size = int(cfg["input_size"])
        self.block = int(cfg["block"])
        self.interp = cfg.get("interp", "bilinear")
        if self.interp not in INTERPS:
            raise ValueError(f"interp {self.interp!r}: known {INTERPS}")
        self.C = int(cfg["C"])
        self.grid = (self.C, E.GRID, E.GRID)
        self._px_mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self._px_std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        self.set_pca(pca_mean, pca_basis)
        self.set_norm(norm_mean, norm_std)

    def set_pca(self, mean: Tensor | None, basis: Tensor | None) -> None:
        self.pca_mean = None if mean is None else mean.to(self.device, torch.float32)
        self.pca_basis = None if basis is None else basis.to(self.device, torch.float32)

    def set_norm(self, mean: Tensor | None, std: Tensor | None) -> None:
        self.norm_mean = None if mean is None else mean.to(self.device, torch.float32).view(1, -1, 1, 1)
        self.norm_std = None if std is None else std.to(self.device, torch.float32).view(1, -1, 1, 1)

    @staticmethod
    def _frames(frames) -> Tensor:
        t = torch.from_numpy(np.ascontiguousarray(frames)) if isinstance(frames, np.ndarray) else frames
        if not isinstance(t, Tensor) or t.dtype != torch.uint8 or tuple(t.shape[-3:]) != (64, 64, 3):
            raise ValueError(f"frames must be uint8 (..., 64, 64, 3), got {getattr(t, 'dtype', type(t))} "
                             f"{tuple(getattr(t, 'shape', ()))}")
        return t

    @torch.inference_mode()
    def features(self, frames) -> Tensor:
        """uint8 (B, 64, 64, 3) → folded patch features (B, 4D, 8, 8), float32 on self.device."""
        t = self._frames(frames).reshape(-1, 64, 64, 3)
        outs = []
        for i in range(0, t.shape[0], CHUNK):
            x = t[i : i + CHUNK].to(self.device).permute(0, 3, 1, 2).float() / 255.0
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode=self.interp,
                              align_corners=False if self.interp == "bilinear" else None)
            x = (x - self._px_mean) / self._px_std
            f = self.backbone.forward_intermediates(x, indices=[self.block], norm=True, stop_early=True,
                                                    intermediates_only=True)[0]
            if tuple(f.shape[-2:]) != (TOKENS, TOKENS):
                raise ValueError(f"backbone gave {tuple(f.shape)}, need {TOKENS} × {TOKENS} patch tokens")
            outs.append(F.pixel_unshuffle(f.float(), FOLD))
        return torch.cat(outs) if outs else torch.empty((0, 1, E.GRID, E.GRID), device=self.device)

    def _project(self, f: Tensor) -> Tensor:
        if self.pca_basis is None:
            raise RuntimeError("this dino Encoder has no PCA yet (build() fits it)")
        z = torch.einsum("bdhw,dc->bchw", f - self.pca_mean.view(1, -1, 1, 1), self.pca_basis)
        return z

    def encode_raw(self, frames) -> Tensor:
        """uint8 (B, 64, 64, 3) → un-normalised (B, C, 8, 8)."""
        return self._project(self.features(frames))

    @torch.inference_mode()
    def encode(self, frames) -> Tensor:
        """uint8 (..., 64, 64, 3) → float32 (..., C, 8, 8), normalised per channel, on self.device."""
        if self.norm_mean is None:
            raise RuntimeError("this dino Encoder has no normalisation yet (build() fits it)")
        t = self._frames(frames)
        lead = t.shape[:-3]
        flat = t.reshape(-1, 64, 64, 3)
        outs = [(self.encode_raw(flat[i : i + 1024]) - self.norm_mean) / self.norm_std
                for i in range(0, flat.shape[0], 1024)]
        z = torch.cat(outs) if outs else torch.empty((0, *self.grid), device=self.device)
        return z.reshape(*lead, *self.grid)

    def decode(self, latents: Tensor) -> Tensor:
        raise NotImplementedError("the dino Encoder cannot decode (can_decode is False)")


# -- the label-free PCA --------------------------------------------------------------------
def _cells(f: Tensor) -> Tensor:
    """(B, D, 8, 8) → (B·64, D) float64 on CPU."""
    return f.permute(0, 2, 3, 1).reshape(-1, f.shape[1]).cpu().double()  # MPS has no float64


def _top(cov: Tensor, k: int) -> Tensor:
    vals, vecs = torch.linalg.eigh(cov)
    return vecs[:, torch.argsort(vals, descending=True)[:k]]


def _progress(what: str, done: int, total: int, t0: float) -> None:
    el = time.time() - t0
    eta = el / done * (total - done) if done else float("nan")
    print(f"  {what}: {done}/{total}  {el:.0f} s  ETA {eta:.0f} s", flush=True)


def fit_pca(enc: DinoEncoder, es, *, C: int, mode: str, n_frames: int = FIT_FRAMES, n_clips: int = FIT_CLIPS,
            seed: int = FIT_SEED, offsets: Sequence[int] = CLIP_OFFSETS, batch: int = 256,
            log: bool = True) -> tuple[Tensor, Tensor, dict]:
    """The label-free PCA of `enc`'s folded features: (mean (D,), basis (D, C), info)."""
    if mode not in ("split", "plain"):
        raise ValueError(f"mode must be 'split' or 'plain', got {mode!r}")
    if mode == "split" and C % 2:
        raise ValueError("the split PCA needs an even C")
    t0 = time.time()
    fs = FrameSampler(es, seed=seed, stream=FRAME_STREAM)
    s1 = s2 = None
    n = 0
    for i in range(0, n_frames, batch):
        x = _cells(enc.features(fs.sample(min(batch, n_frames - i))["frames"]))
        s1 = x.sum(0) if s1 is None else s1 + x.sum(0)
        s2 = x.T @ x if s2 is None else s2 + x.T @ x
        n += x.shape[0]
        if log:
            _progress("PCA Frames", min(i + batch, n_frames), n_frames, t0)
    mean = s1 / n
    cov = s2 / n - torch.outer(mean, mean)
    total_var = float(cov.trace())
    k_bg = C // 2 if mode == "split" else C
    W_bg = _top(cov, k_bg)
    info = {"mode": mode, "fit_frames": n_frames, "frame_stream": FRAME_STREAM, "seed": seed,
            "bg_var_frac": float((W_bg.T @ cov @ W_bg).trace()) / total_var}
    if mode == "plain":
        return mean.float(), W_bg.float(), info
    cs = ClipSampler(es, seed=seed, stream=CLIP_STREAM, offsets=offsets, actions=False)
    K = len(cs.offsets)
    per = max(1, batch // K)
    r2 = None
    m = 0
    t0 = time.time()
    for i in range(0, n_clips, per):
        b = min(per, n_clips - i)
        f = enc.features(cs.sample(b)["frames"].reshape(-1, 64, 64, 3))
        f = f.reshape(b, K, *f.shape[1:])
        r = _cells((f - f.mean(dim=1, keepdim=True)).reshape(b * K, *f.shape[2:]))
        r2 = r.T @ r if r2 is None else r2 + r.T @ r
        m += r.shape[0]
        if log:
            _progress("PCA Clips", i + b, n_clips, t0)
    rcov = r2 / m
    P = torch.eye(rcov.shape[0], dtype=rcov.dtype) - W_bg @ W_bg.T
    W_car = _top(P @ rcov @ P, C - k_bg)
    W = torch.cat([W_bg, W_car], dim=1)
    rt = float(rcov.trace())
    info.update(fit_clips=n_clips, clip_stream=CLIP_STREAM, clip_offsets=list(cs.offsets),
                car_resid_var_frac=float((W_car.T @ rcov @ W_car).trace()) / rt,
                bg_resid_var_frac=float((W_bg.T @ rcov @ W_bg).trace()) / rt,
                ortho_err=float((W.T @ W - torch.eye(C, dtype=W.dtype)).abs().max()))
    return mean.float(), W.float(), info


# -- build / load --------------------------------------------------------------------------
def build(es, *, name: str, model: str = "dinov3-s16", C: int = DEFAULT_C, pca: str = "split", block: int = -1,
          interp: str = "bilinear", runs: Path = RUNS_DIR, device=None, pretrained: bool = True, model_kwargs: dict | None = None,
          timm_name: str | None = None, input_size: int | None = None, n_frames: int = FIT_FRAMES,
          n_clips: int = FIT_CLIPS, offsets: Sequence[int] = CLIP_OFFSETS, norm_frames: int = E.NORM_FRAMES,
          dataset_path: Path | None = None,
          log: bool = True) -> Path:
    """Fit a `dino` Encoder on split `es` (train) and write its Run directory."""
    if timm_name is None:
        if model not in MODELS:
            raise ValueError(f"unknown model {model!r}; known: {sorted(MODELS)}")
        timm_name, size = MODELS[model]
        input_size = input_size or size
    if input_size is None:
        raise ValueError("input_size is needed with a custom timm_name")
    t0 = time.time()
    bb = create_backbone(timm_name, input_size, pretrained=pretrained, model_kwargs=model_kwargs)
    commit, dirty = _git_info()
    cfg = {"kind": KIND, "model": model, "timm_name": timm_name, "pretrained": pretrained,
           "model_kwargs": model_kwargs or {}, "weights_sha256": weights_sha256(bb), "input_size": input_size,
           "interp": interp, "pixel_norm": "imagenet", "block": block, "fold": FOLD, "C": C, "pca": pca,
           "dataset": _rel(dataset_path) if dataset_path else None, "split": es.name, "created": _now(),
           "git_commit": commit, "git_dirty": dirty, "torch_version": torch.__version__,
           "code_sha256": _sha256(Path(__file__)), "labels_used": False}
    enc = DinoEncoder(bb, cfg, device=device, name=None)
    if log:
        print(f"dino {name}: {timm_name} at {input_size} px ({interp}), block {block}, PCA {pca} to C = {C}, on {enc.device}",
              flush=True)
    mean, W, info = fit_pca(enc, es, C=C, mode=pca, n_frames=n_frames, n_clips=n_clips, offsets=offsets, log=log)
    enc.set_pca(mean, W)
    nm, ns = E.normalisation(enc.encode_raw, es, n=norm_frames)
    enc.set_norm(nm, ns)
    cfg.update(pca_info=info, norm={"frames": norm_frames, "seed": E.NORM_SEED, "stream": E.NORM_STREAM},
               feature_dim=int(W.shape[0]), build_s=round(time.time() - t0, 1))
    run = _new_run_dir(runs, name)
    torch.save({"mean": mean, "basis": W}, run / "pca.pt")
    torch.save({"mean": nm, "std": ns}, run / "norm.pt")
    (run / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    if log:
        print(f"wrote {run} ({cfg['build_s']:.0f} s); PCA {json.dumps(info)}", flush=True)
    return run


def load(name: str | Path, device=None, root: Path = E.CHECKPOINTS) -> DinoEncoder:
    """A built `dino` Encoder from its Run directory (or `root/<name>/` holding the same three files)."""
    p = Path(name)
    d = p if p.is_dir() and (p / "config.json").exists() else Path(root) / str(name)
    cfg_file = d / ("config.json" if (d / "config.json").exists() else "card.json")
    cfg = json.loads(cfg_file.read_text())
    bb = create_backbone(cfg["timm_name"], cfg["input_size"], pretrained=cfg["pretrained"],
                         model_kwargs=cfg.get("model_kwargs"))
    sha = weights_sha256(bb)
    if sha != cfg["weights_sha256"]:
        raise ValueError(f"dino Encoder {str(name)!r}: backbone weights {sha[:16]}… differ from the card's "
                         f"{cfg['weights_sha256'][:16]}…")
    pca = torch.load(d / "pca.pt", map_location="cpu", weights_only=True)
    norm = torch.load(d / "norm.pt", map_location="cpu", weights_only=True)
    return DinoEncoder(bb, cfg, pca_mean=pca["mean"], pca_basis=pca["basis"], norm_mean=norm["mean"],
                       norm_std=norm["std"], device=device, name=None if p.is_dir() else str(name))


# -- CLI ------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wam.dino", description="The `dino` Encoder kind (frozen DINO ViT).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="fit the label-free PCA and normalisation; writes runs/dino/<stamp>-<name>/")
    b.add_argument("--name", required=True)
    b.add_argument("--model", choices=sorted(MODELS), default="dinov3-s16")
    b.add_argument("--pca", choices=("split", "plain"), default="split")
    b.add_argument("--C", type=int, default=DEFAULT_C)
    b.add_argument("--block", type=int, default=-1, help="backbone block (−1 = last)")
    b.add_argument("--interp", choices=INTERPS, default="bilinear", help="upscaling of the 64-px Frame")
    b.add_argument("--data", default=str(DEFAULT_DIR), help="Dataset v2 directory")
    b.add_argument("--runs", type=Path, default=RUNS_DIR)
    b.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)
    try:
        ds = open_dataset(data_path(a.data), check=True)
        if ds.version < 2:
            raise ValueError(f"{a.data}: needs Dataset v2")
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    build(ds.split("train"), name=a.name, model=a.model, C=a.C, pca=a.pca, block=a.block, interp=a.interp, runs=a.runs,
          device="cpu" if a.cpu else None, dataset_path=ds.path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
