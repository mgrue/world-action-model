"""The v1 world action model network, kept only to load frozen v1 Checkpoints (world v2 SPEC §10.4, §13).

`LegacyWAM` is the Steps 5–8 network: one observed Frame (16 Tokens at RoPE time 0) and one State Token from
the five State features (x/40, y/40, cos θ, sin θ, v/10), 162 Tokens at the defaults. Its state dict has the
keys `wam-v1` was saved with (`state_in`, `mods.state`). `wam.policy.load` builds it for a Checkpoint or Run
without the `"observation": "v2"` marker and wraps it in a `LegacyPolicy`, a privileged Driver.

Nothing new is trained in this shape: `wam.train` builds only the v2 `WAM`.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor

from .model import FRAME_TOKENS, WAM, ModelConfig, frame_ids, patchify, tail_ids
from .runs import CHECKPOINTS, _sha256

STATE_DIM = 5
LATENT_CHANNELS = 16  # the v1 compressor's C
STREAMS = ("obs", "state", "instr", "fut", "act")
LABEL = "privileged (legacy State input)"


def stream_lengths(cfg: ModelConfig) -> dict[str, int]:
    lens = {"obs": FRAME_TOKENS, "state": 1, "instr": 1}
    if cfg.video_stream:
        lens["fut"] = FRAME_TOKENS * cfg.n_future
    lens["act"] = cfg.horizon
    return lens


def position_ids(cfg: ModelConfig) -> Tensor:
    """(N, 3) long (t, h, w) per token: obs Frame at 0, State, Instruction, future Frames, actions."""
    return torch.cat([frame_ids(0), torch.zeros(2, 3, dtype=torch.long), tail_ids(cfg)])


class LegacyWAM(WAM):
    """The v1 network: forward(obs (B,16,8,8), state (B,5), instr, x_fut, x_act, t)."""

    def __init__(self, cfg: ModelConfig) -> None:
        if cfg.latent_channels != LATENT_CHANNELS:
            raise ValueError(f"the legacy network reads {LATENT_CHANNELS}-channel Latents, got {cfg.latent_channels}")
        if cfg.pose_token:
            raise ValueError("the legacy network has a State Token; pose_token is a v2 switch")
        super().__init__(cfg)

    def _cond_in(self, d: int) -> None:
        self.state_in = nn.Linear(STATE_DIM, d)

    @property
    def stream_lengths(self) -> dict[str, int]:
        return stream_lengths(self.cfg)

    def position_ids(self) -> Tensor:
        return position_ids(self.cfg)

    def clean_tokens(self, obs: Tensor, cond: Tensor) -> list[Tensor]:
        B = obs.shape[0]
        if tuple(obs.shape[1:]) != self.cfg.latent_shape:
            raise ValueError(f"obs must be (B, 16, 8, 8), got {tuple(obs.shape)}")
        if tuple(cond.shape) != (B, STATE_DIM):
            raise ValueError(f"state must be (B, {STATE_DIM}) = ({B}, {STATE_DIM}), got {tuple(cond.shape)}")
        return [self.frame_in(patchify(obs)), self.state_in(cond)[:, None]]


def compressor_card_sha256(name: str, root: Path = CHECKPOINTS) -> str:
    """sha256 of the compressor's card.json file: how v1 Checkpoints pin their compressor."""
    card = Path(root) / name / "card.json"
    if not card.exists():
        raise FileNotFoundError(f"no compressor Checkpoint {name!r} in {root} (card.json missing)")
    return _sha256(card)
