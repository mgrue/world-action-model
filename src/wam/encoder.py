"""The Encoder protocol (world v2 SPEC §8): a frozen Frame → (C, 8, 8) Latent map under the WAM.

    enc = encoder.load("vae-v1")            # dispatches on card["kind"]; a card without one is "vae"
    z = enc.encode(frames)                  # uint8 (…, 64, 64, 3) → float32 (…, C, 8, 8), normalised per channel
    x = enc.decode(z)                       # only if enc.can_decode → uint8 (…, 64, 64, 3)

`wam.compressor.Compressor` is the `vae` kind. A new kind registers a loader in `KINDS`; it normalises
its Latents per channel with `normalisation` (16,384 train Frames, `FrameSampler` stream 14) and stores
the statistics in its card. `vae-v1` keeps its Step 4 statistics as a frozen artifact.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import torch
from torch import Tensor

from toycar.dataset import EpisodeSet

from . import compressor as C
from .data import FrameSampler
from .runs import CHECKPOINTS

GRID = 8  # the spatial size is fixed; the channel count C is free
DEFAULT_KIND = "vae"
NORM_FRAMES = 16_384
NORM_SEED = 0
NORM_STREAM = 14  # world v2 SPEC §18 C12
NORM_BATCH = 256


@runtime_checkable
class Encoder(Protocol):
    name: str | None
    card: dict | None
    device: torch.device
    kind: str
    grid: tuple[int, int, int]  # (C, 8, 8)
    can_decode: bool

    def encode(self, frames: np.ndarray | Tensor) -> Tensor: ...

    def decode(self, latents: Tensor) -> Tensor: ...


def _load_vae(name: str | Path, device, root: Path) -> Encoder:
    return C.load(name, device, root=root)


def _load_dino(name: str | Path, device, root: Path) -> Encoder:
    from . import dino  # needs timm (the `model` group); imported only for a dino card

    return dino.load(name, device, root)


KINDS: dict[str, Callable[[str | Path, object, Path], Encoder]] = {"vae": _load_vae, "dino": _load_dino}


def card_of(name: str | Path, root: Path = CHECKPOINTS) -> dict:
    """The card of Checkpoint `root/<name>/` (card.json), or of a Run directory (config.json)."""
    p = Path(name)
    if p.is_dir() and (p / "config.json").exists():
        return json.loads((p / "config.json").read_text())
    f = Path(root) / str(name) / "card.json"
    if not f.exists():
        raise FileNotFoundError(f"no Encoder Checkpoint {str(name)!r} in {root} (card.json missing)")
    return json.loads(f.read_text())


def card_sha256(card: dict | None) -> str:
    """The identity of an Encoder's card: SHA-256 of its canonical JSON (sorted keys, compact). Readouts
    (and later WAMs) store it and refuse an Encoder whose card differs."""
    if card is None:
        raise ValueError("this Encoder has no card, so nothing can be tied to it")
    return hashlib.sha256(json.dumps(card, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load(name: str | Path, *, device: str | torch.device | None = None, root: Path = CHECKPOINTS) -> Encoder:
    """A frozen Encoder by Checkpoint name (or Run directory), built by its card's `kind`."""
    kind = card_of(name, root).get("kind", DEFAULT_KIND)
    if kind not in KINDS:
        raise ValueError(f"Encoder {str(name)!r} has unknown kind {kind!r}; known: {sorted(KINDS)}")
    enc = KINDS[kind](name, device, Path(root))
    if enc.kind != kind or len(enc.grid) != 3 or tuple(enc.grid[1:]) != (GRID, GRID):
        raise ValueError(f"Encoder {str(name)!r}: loader gave kind {enc.kind!r}, grid {enc.grid}")
    return enc


@torch.no_grad()
def normalisation(encode_raw: Callable[[np.ndarray], Tensor], es: EpisodeSet, n: int = NORM_FRAMES,
                  *, seed: int = NORM_SEED, stream: int = NORM_STREAM) -> tuple[Tensor, Tensor]:
    """Per-channel mean / std of a new Encoder's raw (C, 8, 8) Latents over n train Frames, train Look,
    from `FrameSampler(es, seed, stream)`. `encode_raw` maps uint8 (B, 64, 64, 3) → (B, C, 8, 8)."""
    sampler = FrameSampler(es, seed=seed, stream=stream)
    s1 = s2 = None
    cnt = 0
    for i in range(0, n, NORM_BATCH):
        z = encode_raw(sampler.sample(min(NORM_BATCH, n - i))["frames"]).detach().cpu().double()
        if z.ndim != 4 or tuple(z.shape[-2:]) != (GRID, GRID):
            raise ValueError(f"encode_raw must give (B, C, {GRID}, {GRID}), got {tuple(z.shape)}")
        a, b = z.sum(dim=(0, 2, 3)), z.pow(2).sum(dim=(0, 2, 3))
        s1, s2 = (a, b) if s1 is None else (s1 + a, s2 + b)
        cnt += z.shape[0] * GRID * GRID
    if not cnt:
        raise ValueError("normalisation needs n ≥ 1 Frames")
    mean = s1 / cnt
    std = (s2 / cnt - mean.pow(2)).clamp_min(1e-12).sqrt()
    return mean.float(), std.float()
