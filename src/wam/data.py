"""Training samplers over a Dataset split (world v2 SPEC §9): Frames, Clips and Windows, train Look only.

Every sampler draws from numpy `default_rng([seed, stream])`, keeps its position in `get_state()` /
`set_state()`, and renders through the background disk cache (SPEC §7.8) on world v2 data. On v1 data
(flat Looks, a background costs ≈ 0.1 ms) it renders without one.

    FrameSampler(es, seed=0, stream=0).sample(128)         # Encoder training: single recorded Frames
    FrameSampler(es, seed=0, stream=13, displace=True)     # readout training: Displaced Frames + labels
    ClipSampler(es, seed=0, stream=2, offsets=(0, 6))      # the IDM pair; idm_target / idm_stats
    WindowSampler(es, seed=0, stream=1, horizon=16)        # WAM training (a permutation per pass)
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import numpy as np

from toycar.dataset import EpisodeSet

from . import carcheck as cc

TRAIN_LOOK = "train"


class _Base:
    """Seeded, resumable sampling over one split under the train Look."""

    def __init__(self, es: EpisodeSet, *, seed: int, stream: int, look: str = TRAIN_LOOK) -> None:
        if look != TRAIN_LOOK:  # world v2 SPEC §7.2, §16 check 7: training never sees another Look
            raise ValueError(f"training samplers render the train Look only, got look={look!r}")
        self.es = es
        self.look = look
        self.rng = np.random.default_rng([int(seed), int(stream)])
        if es.version >= 2 and es.path is not None and len(es):
            es.background_cache(look)

    def base(self, e: int) -> np.ndarray:
        """Episode e's lit 64 × 64 empty-Track Frame under the train Look."""
        return self.es.background(e, self.look).base

    def car_mask(self, frames: np.ndarray, episodes: Sequence[int]) -> np.ndarray:
        """`carcheck.car_region` of each Frame against its episode's lit base Frame: (…, 64, 64) bool."""
        bases = np.stack([self.base(int(e)) for e in episodes])
        if frames.ndim == 5:
            bases = bases[:, None]
        return cc.car_region(frames, bases)

    def get_state(self) -> str:
        return json.dumps(self.rng.bit_generator.state)

    def set_state(self, s: str) -> None:
        self.rng.bit_generator.state = json.loads(s)


class _Ticks(_Base):
    """Uniform with replacement over (episode, t) with lo ≤ t ≤ length − hi per episode."""

    def _index(self, lo: int, hi: int) -> None:
        self._lo = lo
        counts = np.maximum(self.es.arrays["length"].astype(np.int64) + 1 - lo - hi, 0)
        self._offsets = np.concatenate([[0], np.cumsum(counts)])
        if self._offsets[-1] == 0:
            raise ValueError(f"split {self.es.name} has no valid ticks for this sampler")

    def _draw(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        idx = self.rng.integers(int(self._offsets[-1]), size=n)
        ep = np.searchsorted(self._offsets, idx, side="right") - 1
        return ep.astype(np.int64), (idx - self._offsets[ep] + self._lo).astype(np.int64)


class FrameSampler(_Ticks):
    """Single Frames, uniform over every (episode, t ∈ [0, T]) of the split."""

    def __init__(self, es: EpisodeSet, *, seed: int, stream: int, displace: bool = False,
                 look: str = TRAIN_LOOK) -> None:
        super().__init__(es, seed=seed, stream=stream, look=look)
        self.displace = bool(displace)
        self._index(0, 0)

    def sample(self, n: int) -> dict:
        """frames (n, 64, 64, 3) uint8, car_mask (n, 64, 64) bool, episode, tick (n,) int64; with
        `displace`, Displaced Frames and their `labels` (dict of (n,) arrays incl. x, y, theta)."""
        ep, tick = self._draw(n)
        frames = np.empty((n, 64, 64, 3), np.uint8)
        labels: list[dict] = []
        for j, (e, t) in enumerate(zip(ep, tick)):
            frames[j] = self.es.frames(int(e), [int(t)], self.look, self.displace)[0]
            if self.displace:
                labels.append(self.es.labels(int(e), [int(t)], displace=True))
        out = {"frames": frames, "car_mask": self.car_mask(frames, ep), "episode": ep, "tick": tick}
        if self.displace:
            keys = labels[0].keys() if labels else self.es.labels(0, [0]).keys()
            out["labels"] = {k: np.concatenate([lab[k] for lab in labels]) if labels else np.empty(0)
                             for k in keys}
        return out


class ClipSampler(_Ticks):
    """Frames of one episode at t + offset, uniform over the t whose every t + offset lies in [0, T].
    `offsets=(0, 6)` is the IDM pair."""

    def __init__(self, es: EpisodeSet, *, seed: int, stream: int, offsets: Sequence[int], actions: bool = True,
                 look: str = TRAIN_LOOK) -> None:
        offs = tuple(int(o) for o in offsets)
        if not offs:
            raise ValueError("offsets must not be empty")
        super().__init__(es, seed=seed, stream=stream, look=look)
        self.offsets = offs
        self.actions = bool(actions)
        self._index(max(0, -min(offs)), max(0, max(offs)))

    @property
    def span(self) -> int:
        return max(self.offsets) - min(self.offsets)

    def sample(self, n: int) -> dict:
        """frames (n, K, 64, 64, 3), car_mask (n, K, 64, 64), speed_reading (n, K), episode, tick (n,);
        with `actions`, executed (n, span, 2) for ticks [t + min(offsets), t + max(offsets))."""
        ep, tick = self._draw(n)
        K, lo = len(self.offsets), min(self.offsets)
        frames = np.empty((n, K, 64, 64, 3), np.uint8)
        speed = np.empty((n, K), np.float32)
        executed = np.empty((n, self.span, 2), np.float32)
        ex = self.es.arrays["executed"]
        for j, (e, t) in enumerate(zip(ep, tick)):
            ticks = [int(t) + o for o in self.offsets]
            frames[j] = self.es.frames(int(e), ticks, self.look)
            speed[j] = self.es.speed_reading(int(e), ticks)
            executed[j] = ex[e, t + lo : t + lo + self.span]
        out = {"frames": frames, "car_mask": self.car_mask(frames, ep), "speed_reading": speed,
               "episode": ep, "tick": tick}
        if self.actions:
            out["executed"] = executed
        return out


def idm_stats(es: EpisodeSet, gap: int = 6) -> tuple[float, float]:
    """μ, σ of the gap-mean executed steer over every valid t (ticks [t, t + gap) recorded) of the split."""
    steer = es.arrays["executed"][..., 0].astype(np.float64)  # (E, T)
    cs = np.concatenate([np.zeros_like(steer[:, :1]), np.cumsum(steer, 1)], 1)
    means = (cs[:, gap:] - cs[:, :-gap]) / gap  # (E, T − gap + 1), start tick t
    n_valid = es.arrays["length"].astype(np.int64) - gap + 1
    vals = np.concatenate([means[e, : max(int(k), 0)] for e, k in enumerate(n_valid)])
    if not len(vals):
        raise ValueError(f"split {es.name} has no {gap}-tick gaps")
    return float(vals.mean()), float(vals.std())


def idm_target(executed: np.ndarray, stats: tuple[float, float]) -> np.ndarray:
    """(mean steer over the gap − μ) / σ: (n, gap, 2) executed actions → (n,) float32."""
    mu, sd = stats
    return ((np.asarray(executed, np.float64)[..., 0].mean(-1) - mu) / sd).astype(np.float32)


class WindowSampler(_Base):
    """Uniform over the split's Windows (SPEC §7.9): a seeded permutation per pass (Step 5–8 behaviour)."""

    def __init__(self, es: EpisodeSet, *, seed: int, stream: int, look: str = TRAIN_LOOK, **window_kwargs) -> None:
        super().__init__(es, seed=seed, stream=stream, look=look)
        self.windows = es.windows(look=look, **window_kwargs)
        self.pass_state = super().get_state()
        self.perm = self.rng.permutation(len(self.windows))
        self.pos = 0
        self.passes = 0

    def indices(self, n: int) -> np.ndarray:
        if not len(self.windows):
            raise ValueError(f"split {self.es.name} has no Windows")
        out = []
        while n:
            if self.pos == len(self.perm):
                self.pass_state = super().get_state()
                self.perm = self.rng.permutation(len(self.windows))
                self.pos = 0
                self.passes += 1
            k = min(n, len(self.perm) - self.pos)
            out.append(self.perm[self.pos : self.pos + k])
            self.pos += k
            n -= k
        return np.concatenate(out) if out else np.empty(0, np.int64)

    def sample(self, n: int) -> dict:
        """n Windows stacked field by field (`labels` stays a dict of stacked arrays)."""
        items = [self.windows[int(i)] for i in self.indices(n)]
        out = {k: np.stack([it[k] for it in items]) for k in items[0] if k != "labels"}
        out["labels"] = {k: np.stack([it["labels"][k] for it in items]) for k in items[0]["labels"]}
        return out

    def get_state(self) -> str:
        return json.dumps({"pass_state": self.pass_state, "pos": self.pos, "passes": self.passes})

    def set_state(self, s: str) -> None:
        d = json.loads(s)
        self.rng.bit_generator.state = json.loads(d["pass_state"])
        self.pass_state = d["pass_state"]
        self.perm = self.rng.permutation(len(self.windows))
        self.pos, self.passes = int(d["pos"]), int(d["passes"])
