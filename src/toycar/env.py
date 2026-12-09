"""Stateful episode wrapper: start poses, progress/lap bookkeeping, termination (SPEC §6), and
Recoverable starts (world v2 SPEC §4.1)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import cast

import numpy as np

from .look import LookSpec, RenderParams
from .physics import step_state, wrap
from .render import render
from .state import Branch, Direction, Info, StartSpec, State, StepResult, Termination
from .track import Track, TrackSpec

WRONG_WAY_M = 5.0
MAX_RESET_ATTEMPTS = 1000  # start draws per reset, Crash and `accept` redraws together

Look = LookSpec | RenderParams
Accept = Callable[[State, Direction], bool]


class CarEnv:
    def __init__(
        self,
        track: Track | None = None,
        look: Look | None = None,
        max_steps: int = 900,
        resolution: int = 64,
    ) -> None:
        self._track = track if track is not None else Track.default()
        self._look: Look = look if look is not None else RenderParams()
        self.max_steps = max_steps
        self.resolution = resolution
        self._state: State | None = None
        self._ended = True
        self.start_redraws = 0  # draws rejected by `accept` in the last reset (Crash redraws not counted)

    # -- properties -------------------------------------------------------------------------
    @property
    def state(self) -> State:
        if self._state is None:
            raise RuntimeError("call reset() first")
        return self._state

    @property
    def track(self) -> Track:
        return self._track

    @property
    def look(self) -> Look:
        """The Look as given (a v1 `RenderParams` is lifted only when rendering)."""
        return self._look

    @property
    def render_params(self) -> Look:
        """v1 name of `look`."""
        return self._look

    # -- episode ----------------------------------------------------------------------------
    def _sample_start(self, rng: np.random.Generator, start: StartSpec) -> tuple[State, Direction]:
        track = self._track
        direction = cast(Direction, ["cw", "ccw"][int(rng.integers(2))])
        route = cast(Branch, ["outer", "inner"][int(rng.integers(2))])
        station = float(rng.uniform(0.0, track.length_m))
        lateral = float(rng.uniform(-1.0, 1.0))
        heading_offset = float(rng.uniform(-math.pi / 18, math.pi / 18))
        speed = float(rng.uniform(0.0, 6.0))

        if start.direction is not None:
            direction = start.direction
        if start.route is not None:
            route = start.route
        if start.station_m is not None:
            station = float(start.station_m)
        if start.lateral_m is not None:
            lateral = float(start.lateral_m)
        if start.heading_offset is not None:
            heading_offset = float(start.heading_offset)
        if start.speed is not None:
            speed = float(start.speed)

        px, py, t = track.route(route).pose_at(station)
        x = px + lateral * -math.sin(t)
        y = py + lateral * math.cos(t)
        theta = wrap(t + (math.pi if direction == "ccw" else 0.0) + heading_offset)
        return State(x, y, theta, speed), direction

    def reset(
        self,
        seed: int,
        start: StartSpec | None = None,
        *,
        track_spec: TrackSpec | None = None,
        look: Look | None = None,
        accept: Accept | None = None,
    ) -> tuple[State, Info]:
        """Draw a start from `default_rng(seed)`; a draw that is a Crash or fails `accept` is redrawn from the
        same stream. `track_spec` / `look` switch the Track / Look for this and later episodes; `None` keeps them."""
        if track_spec is not None and track_spec != self._track.spec:
            self._track = Track.of(track_spec)
        if look is not None:
            self._look = look
        rng = np.random.default_rng(seed)
        spec = start if start is not None else StartSpec()
        redraws = 0
        for _ in range(MAX_RESET_ATTEMPTS):
            state, direction = self._sample_start(rng, spec)
            if self._track.is_crash(state):
                continue
            if accept is not None and not accept(state, direction):
                redraws += 1
                continue
            break
        else:
            self.start_redraws = redraws
            raise ValueError(f"no valid start pose after {MAX_RESET_ATTEMPTS} attempts for {spec} "
                             f"({redraws} rejected by accept)")

        self.start_redraws = redraws
        self._state = state
        self._direction: Direction = direction
        self._steps = 0
        self._progress = 0.0
        self._max_progress = 0.0
        self._laps = 0
        self._wrong_way = False
        self._station, self._branch = self._track.locate(state.x, state.y)
        self._last_branch: Branch | None = None
        self._passages = 0
        # branch and travel sense (+1 = cw) at the most recent crossing of the section midpoint, this passage
        self._mid_branch: Branch | None = None
        self._mid_sense = 0
        self._termination: Termination = None
        self._ended = False
        return state, self._info()

    def _info(self) -> Info:
        return Info(
            station_m=self._station,
            progress_m=self._progress,
            laps=self._laps,
            direction=self._direction,
            wrong_way=self._wrong_way,
            branch=self._branch,
            last_branch=self._last_branch,
            passages=self._passages,
            steps=self._steps,
            termination=self._termination,
        )

    def step(self, action: Sequence[float]) -> StepResult:
        if self._ended:
            raise RuntimeError("episode ended; call reset()")
        track = self._track
        L = track.length_m

        state = step_state(self.state, action)
        self._state = state
        self._steps += 1

        s_new, branch_new = track.locate(state.x, state.y)
        delta = s_new - self._station
        if delta > L / 2:
            delta -= L
        elif delta < -L / 2:
            delta += L
        self._progress += delta if self._direction == "cw" else -delta
        self._max_progress = max(self._max_progress, self._progress)
        self._laps = max(0, math.floor(self._progress / L))
        self._wrong_way = self._progress < self._max_progress - WRONG_WAY_M

        prev = self._branch
        mid = track.merge_station_m / 2.0
        s_old = self._station
        if branch_new is not None and (s_old < mid <= s_new or s_new < mid <= s_old):
            # crossing the midpoint: branch centres are far apart here, so `locate` is unambiguous
            self._mid_branch, self._mid_sense = branch_new, (1 if s_new > s_old else -1)
        if prev is not None and branch_new is None:
            exit_sense = 1 if delta > 0 else -1  # +1 = past the Merge, −1 = past the Fork
            # completed passage: crossed the midpoint and left in the same travel sense
            if self._mid_branch is not None and exit_sense == self._mid_sense:
                self._last_branch = self._mid_branch
                self._passages += 1
            self._mid_branch, self._mid_sense = None, 0
        self._station, self._branch = s_new, branch_new

        terminated = truncated = False
        if track.is_crash(state):
            terminated = True
            self._termination = "crash"
        elif self._steps >= self.max_steps:
            truncated = True
            self._termination = "max_steps"
        self._ended = terminated or truncated
        return StepResult(state, terminated, truncated, self._info())

    def render(self) -> np.ndarray:
        return render(self.state, self._track, self._look, self.resolution)
