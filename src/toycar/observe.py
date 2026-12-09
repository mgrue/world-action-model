"""What a model observes in world v2 (SPEC §5): the Observation (Frames at t − 6, t − 3, t, the Speed
reading, the Instruction), the Pre-history before Tick 0, and the wheel-speed sensor.

Everything here is a pure function of (Track, Look, States, episode seed, Instruction), so the
dataset reader and the closed loop build the same Observations (SPEC §16 check 3).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .look import LookSpec, RenderParams
from .physics import DT
from .render import render
from .state import Direction, State
from .track import Track

__all__ = ["OBS_OFFSETS", "HISTORY", "Observation", "Observer", "pre_history", "speed_reading"]

OBS_OFFSETS = (-6, -3, 0)  # observed Ticks relative to t, oldest first
HISTORY = -OBS_OFFSETS[0] + 1  # Frames the Observer keeps: t − 6 … t

SPEED_BIAS = (0.97, 1.03)  # per-episode wheel-speed bias b ~ U(SPEED_BIAS), stream [seed, 7]
SPEED_NOISE = 0.02  # per-Tick relative jitter ε ~ N(0, SPEED_NOISE), stream [seed, tick, 8]


@dataclass(frozen=True)
class Observation:
    """A batch of Observations (numpy). Nothing else reaches a learned model (SPEC §5.4)."""

    frames: np.ndarray  # (B, 3, 64, 64, 3) uint8, Frames at OBS_OFFSETS
    speed: np.ndarray  # (B,) float32, the Speed reading at t
    instruction: np.ndarray  # (B,) int64, INSTRUCTIONS id

    def __len__(self) -> int:
        return len(self.speed)

    @staticmethod
    def stack(obs: list[Observation]) -> Observation:
        """Concatenate Observations along the batch axis."""
        return Observation(
            np.concatenate([o.frames for o in obs]),
            np.concatenate([o.speed for o in obs]),
            np.concatenate([o.instruction for o in obs]),
        )


def pre_history(s0: State, k: int) -> State:
    """The Pre-history State k ≥ 1 Ticks before Tick 0: the car coasted straight, same θ and v, moved
    back v · DT · k along its heading. No Crash check: these States only make Frames (SPEC §5.2)."""
    if k < 1:
        raise ValueError(f"Pre-history needs k ≥ 1, got {k}")
    d = s0.v * DT * k
    return State(s0.x - d * math.cos(s0.theta), s0.y - d * math.sin(s0.theta), s0.theta, s0.v)


def _speed_bias(episode_seed: int) -> float:
    return float(np.random.default_rng([episode_seed, 7]).uniform(*SPEED_BIAS))


def _speed_noise(episode_seed: int, tick: int) -> float:
    if tick < 0:
        raise ValueError(f"the Speed reading exists for Ticks ≥ 0, got {tick}")
    return float(np.random.default_rng([episode_seed, tick, 8]).normal(0.0, SPEED_NOISE))


def speed_reading(v: float | np.ndarray, episode_seed: int, tick: int | np.ndarray) -> np.float32 | np.ndarray:
    """The wheel-speed sensor: max(0, v · b · (1 + ε)) as float32 (SPEC §5.3).

    b is fixed per episode, ε is fresh every Tick; both come from their own `default_rng` keys, so a
    reading is a pure function of (v, episode seed, Tick). `v` and `tick` broadcast against each other.
    """
    b = _speed_bias(episode_seed)
    ticks = np.asarray(tick)
    eps = np.array([_speed_noise(episode_seed, int(t)) for t in ticks.ravel()]).reshape(ticks.shape)
    out = np.maximum(0.0, np.asarray(v, dtype=np.float64) * b * (1.0 + eps)).astype(np.float32)
    return out[()] if out.ndim == 0 else out


def _instruction_id(instruction: str) -> int:
    from .expert import INSTRUCTIONS  # lazy: `python -m toycar.expert` must not import expert twice

    if instruction not in INSTRUCTIONS:
        raise ValueError(f"unknown Instruction {instruction!r}")
    return INSTRUCTIONS.index(instruction)


class Observer:
    """Builds one episode's Observations Tick by Tick: renders the Pre-history at `reset`, then one
    Frame per `step`, kept in a ring buffer of the last HISTORY Frames."""

    def __init__(self, resolution: int = 64) -> None:
        self.resolution = resolution
        self._frames: deque[np.ndarray] = deque(maxlen=HISTORY)
        self._state: State | None = None
        self.tick = -1

    def reset(
        self,
        track: Track,
        look: LookSpec | RenderParams,
        state: State,
        direction: Direction,
        instruction: str,
        episode_seed: int,
    ) -> None:
        """Start an episode at Tick 0 = `state`. `direction` is kept for bookkeeping only: it is
        Privileged and never enters the Observation."""
        self.track, self.look, self.direction = track, look, direction
        self.instruction, self.episode_seed = instruction, episode_seed
        self._instruction_id = _instruction_id(instruction)
        self._frames.clear()
        for k in range(HISTORY - 1, 0, -1):
            self._frames.append(render(pre_history(state, k), track, look, self.resolution))
        self._frames.append(render(state, track, look, self.resolution))
        self._state, self.tick = state, 0

    def step(self, state: State) -> None:
        """Advance one Tick to `state`."""
        if self._state is None:
            raise RuntimeError("call reset() first")
        self._frames.append(render(state, self.track, self.look, self.resolution))
        self._state, self.tick = state, self.tick + 1

    def observation(self) -> Observation:
        """The Observation at the current Tick, B = 1."""
        if self._state is None:
            raise RuntimeError("call reset() first")
        frames = np.stack([self._frames[HISTORY - 1 + o] for o in OBS_OFFSETS])[None]
        speed = np.array([speed_reading(self._state.v, self.episode_seed, self.tick)], dtype=np.float32)
        return Observation(frames, speed, np.array([self._instruction_id], dtype=np.int64))
