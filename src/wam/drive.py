"""The generic closed loop (Step 9 SPEC §4, §8.1; world v2 SPEC §12.1): Drivers, the replanning Scheme and
`run_episodes`.

A Driver is anything that, once per Tick, turns the running episodes' Observations into one Action each: a
`wam.policy` Policy wrapped by a Scheme (`PolicyDriver`), the clean scripted Expert (`ExpertDriver`) or a Saboteur
(the clean expert with one defect). `run_episodes` plays a list of `EpisodeSpec`s in lockstep, keeps one `Observer`
per episode, applies the Stress condition of each spec and returns one `EpisodeRecord` per episode.

Privilege is decided by construction (world v2 SPEC §5.4, §12.1): only Drivers with `privileged = True` (the
Expert, the Saboteurs, `LegacyPolicy`'s Driver) receive the States and Infos, in `reset` and in `act`. A Learned
Driver gets `PublicSpec`s and `None` in `reset`, and `privileged=None` in `act`: the Observation is all it sees.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

import numpy as np

from toycar.env import CarEnv
from toycar.expert import (EpisodeScore, Expert, ExpertParams, Instruction, fork_reference, recoverable,
                           score_episode, start_spec)
from toycar.look import LookSpec, RenderParams
from toycar.observe import Observation, Observer
from toycar.state import Direction, Info, StartSpec, State
from toycar.physics import wrap
from toycar.track import Track, TrackSpec, relative_labels

# -- Stress conditions (Step 9 SPEC §8.1, world v2 SPEC §12.2) -------------------------------
COLOUR_CONDITIONS = ("brown_grass", "light_road", "blue_car", "no_kerb")  # v1 colour Probes
CONDITIONS = ("none", *COLOUR_CONDITIONS, "wide_fork", "offset_start", "push", "push_strong")  # `--sets v1`
V2_CONDITIONS = ("none", "heldout_look", "offset_start", "push", "push_strong", "train_tracks", "v1_track",
                 "wide_fork")  # the v2 robustness default, in report order
V2_SELECTABLE = V2_CONDITIONS + COLOUR_CONDITIONS  # the v1 colour Probes stay selectable on v2
WORLDS = ("v1", "v2")
PUSH_FIRST, PUSH_EVERY, PUSH_TICKS = 60, 60, 8
PUSH_AMP = {"push": 0.4, "push_strong": 0.5}
OFFSET_LATERAL_M = (1.0, 1.5)
OFFSET_HEADING_DEG = (10.0, 20.0)
OFFSET_SPEED = (0.0, 6.0)
OFFSET_TRIES = 50
MAX_STEPS = 900
BRANCH_ID = {None: -1, "outer": 0, "inner": 1}


def conditions(world: str) -> tuple[str, ...]:
    """The Stress conditions an Evaluation set of `world` accepts."""
    if world not in WORLDS:
        raise ValueError(f"unknown world {world!r}; known: {list(WORLDS)}")
    return CONDITIONS if world == "v1" else V2_SELECTABLE


@dataclass(frozen=True)
class PublicSpec:
    """What a Learned Driver may know about an episode (world v2 SPEC §12.1, §18 C28): its seed (noise) and the
    Instruction. No Direction, Track spec, Look or condition."""

    seed: int
    instruction: Instruction


@dataclass(frozen=True)
class EpisodeSpec:
    """One closed-loop episode: seed, Instruction, Direction, Stress condition, and the Track spec and Look it
    plays on (filled by `closedloop.episode_specs`). `world` "v2" draws Recoverable starts; "v1" keeps Step 9's
    start rule verbatim (SPEC §12.2, §13). `look` is a `LookSpec`, or a v1 `RenderParams` on the v1 sets."""

    seed: int
    instruction: Instruction
    direction: Direction
    condition: str = "none"
    track_spec: TrackSpec | None = None
    look: LookSpec | RenderParams | None = None
    world: str = "v2"

    def public(self) -> PublicSpec:
        return PublicSpec(self.seed, self.instruction)


def spec_json(spec: EpisodeSpec) -> dict:
    """An EpisodeSpec as JSON, with its Track spec and Look (`episodes.jsonl`, SPEC §12.5)."""
    look = spec.look
    if isinstance(look, LookSpec):
        lj = {"kind": "look", **look.to_json()}
    elif isinstance(look, RenderParams):
        lj = {"kind": "render_params", **{k: list(v) if isinstance(v, tuple) else v for k, v in look.__dict__.items()}}
    else:
        lj = None
    return {"seed": spec.seed, "instruction": spec.instruction, "direction": spec.direction,
            "condition": spec.condition, "world": spec.world,
            "track_spec": None if spec.track_spec is None else spec.track_spec.to_json(), "look": lj}


def spec_from_json(d: dict) -> EpisodeSpec:
    lj = d.get("look")
    look: LookSpec | RenderParams | None = None
    if lj is not None:
        lj = dict(lj)
        kind = lj.pop("kind")
        look = LookSpec.from_json(lj) if kind == "look" else RenderParams(
            **{k: tuple(v) if isinstance(v, list) else v for k, v in lj.items()})
    ts = d.get("track_spec")
    return EpisodeSpec(int(d["seed"]), d["instruction"], d["direction"], d.get("condition", "none"),
                       None if ts is None else TrackSpec.from_json(ts), look, d.get("world", "v2"))


def _check_spec(spec: EpisodeSpec) -> None:
    if spec.condition not in conditions(spec.world):
        raise ValueError(f"unknown Stress condition {spec.condition!r} for {spec.world} sets; "
                         f"known: {list(conditions(spec.world))}")
    if spec.track_spec is None or spec.look is None:
        raise ValueError(f"EpisodeSpec {spec.seed} has no Track spec / Look; build it with closedloop.episode_specs")


def reset_env(spec: EpisodeSpec, max_steps: int = MAX_STEPS) -> tuple[CarEnv, State, Info]:
    """A fresh env for `spec`, reset on its Track and Look with its start rule (Step 9 SPEC §3.2, §8.1; world v2
    SPEC §12.2): v2 starts are Recoverable, and a v2 offset start must pass `recoverable` too."""
    _check_spec(spec)
    track = Track.of(spec.track_spec)
    env = CarEnv(track=track, look=spec.look, max_steps=max_steps)
    accept = recoverable(track) if spec.world == "v2" else None
    base = start_spec(spec.instruction, spec.direction)
    if spec.condition != "offset_start":
        state, info = env.reset(spec.seed, base, accept=accept)
        return env, state, info
    rng = np.random.default_rng([spec.seed, 5])
    for _ in range(OFFSET_TRIES):
        route = base.route if base.route is not None else ("outer", "inner")[int(rng.integers(2))]
        station = float(rng.uniform(0.0, env.track.length_m))
        lateral = float(rng.choice([-1, 1]) * rng.uniform(*OFFSET_LATERAL_M))
        heading = float(rng.choice([-1, 1]) * math.radians(rng.uniform(*OFFSET_HEADING_DEG)))
        speed = float(rng.uniform(*OFFSET_SPEED))
        sp = StartSpec(direction=spec.direction, route=route, station_m=station, lateral_m=lateral,
                       heading_offset=heading, speed=speed)
        try:
            state, info = env.reset(spec.seed, sp)
        except ValueError:
            continue
        if accept is not None and not accept(state, info.direction):
            continue
        return env, state, info
    raise RuntimeError(f"no valid offset start for seed {spec.seed} after {OFFSET_TRIES} tries")


class Push:
    """Additive steer offsets on the executed Action (SPEC §8.1); a no-op for other conditions."""

    def __init__(self, spec: EpisodeSpec) -> None:
        self.amp = PUSH_AMP.get(spec.condition, 0.0)
        self._rng = np.random.default_rng([spec.seed, 4])
        self._sign = 0.0
        self.starts: list[int] = []

    def active(self, tick: int) -> bool:
        return self.amp > 0 and tick >= PUSH_FIRST and (tick - PUSH_FIRST) % PUSH_EVERY < PUSH_TICKS

    def __call__(self, tick: int, action: np.ndarray) -> np.ndarray:
        if not self.active(tick):
            return action
        if (tick - PUSH_FIRST) % PUSH_EVERY == 0:
            self._sign = float(self._rng.choice([-1, 1]))
            self.starts.append(tick)
        out = np.array(action, dtype=np.float64)
        out[0] = min(max(out[0] + self._sign * self.amp, -1.0), 1.0)
        return out


# -- Driver protocol (Step 9 SPEC §4.1, world v2 SPEC §12.1) --------------------------------
Privileged = tuple[list[State], list[Info]]


class Driver(Protocol):
    name: str
    privileged: bool  # True: receives States / Infos (Expert, Saboteurs, LegacyPolicy); False: a Learned Driver
    needs_frames: bool  # False: `run_episodes` builds no Observations (obs = None)

    def reset(self, specs: list[EpisodeSpec] | list[PublicSpec], envs: list[CarEnv] | None,
              states: list[State] | None, infos: list[Info] | None, observers: list[Observer]) -> None:
        """A privileged Driver gets the EpisodeSpecs, envs, start States and Infos; a Learned Driver gets
        `PublicSpec`s and None for the rest."""
        ...

    def act(self, rows: list[int], tick: int, obs: Observation | None, privileged: Privileged | None) -> np.ndarray:
        """rows: indices into the reset() lists of the running episodes, increasing; `obs` (B = len(rows)) and
        `privileged` = (States, Infos) aligned with rows. Returns float (len(rows), 2), one Action per row."""
        ...


# -- the expert and the Saboteurs (Step 9 SPEC §4.3, world v2 SPEC §12.3) ---------------------
CLEAN = ExpertParams(burst_peak=0.0)
SABOTEURS = ("zero-steer", "averaged-fork", "slow", "wrong-branch", "always-outer")
SLOW_V_CAP = {"v1": 5.0, "v2": 4.5}  # §18 C14: v_cap 5 misses the Pace bar by only 0.006 on generated Tracks
OPPOSITE: dict[str, Instruction] = {"outer": "inner", "inner": "outer", "any": "any"}


class ExpertDriver:
    """The scripted Expert as a Driver; the clean one (`burst_peak = 0`) is the reference row."""

    needs_frames = False
    privileged = True

    def __init__(self, params: ExpertParams = CLEAN, name: str = "expert") -> None:
        self.params = params
        self.name = name
        self.last_diag: dict[str, np.ndarray] = {}

    def _told(self, spec: EpisodeSpec) -> Instruction:
        return spec.instruction

    def _params(self, spec: EpisodeSpec) -> ExpertParams:
        return self.params

    def reset(self, specs, envs, states, infos, observers=None) -> None:
        self.specs = list(specs)
        self.experts = []
        for sp, env, s, i in zip(specs, envs, states, infos):
            ex = Expert(env.track, self._told(sp), self._params(sp))
            ex.reset(sp.seed, s, i)
            self.experts.append(ex)

    def _override(self, j: int, state: State, info: Info, a: tuple[float, float]) -> tuple[float, float]:
        return a

    def act(self, rows, tick, obs, privileged) -> np.ndarray:
        states, infos = privileged
        out = np.empty((len(rows), 2))
        for r, (j, s, i) in enumerate(zip(rows, states, infos)):
            a = self.experts[j].act(s, i).executed  # every Tick: advances the coin and plan state
            out[r] = self._override(j, s, i, a)
        return out


class SaboteurDriver(ExpertDriver):
    """The clean expert with one defect; each must fail its gate(s) (Step 9 SPEC §4.3, §6; world v2 §16 check 2)."""

    def __init__(self, kind: str) -> None:
        if kind not in SABOTEURS:
            raise ValueError(f"unknown Saboteur {kind!r}; known: {list(SABOTEURS)}")
        super().__init__(replace(CLEAN, p_outer=1.0) if kind == "always-outer" else CLEAN, name=f"saboteur:{kind}")
        self.kind = kind

    def _params(self, spec: EpisodeSpec) -> ExpertParams:
        return replace(self.params, v_cap=SLOW_V_CAP[spec.world]) if self.kind == "slow" else self.params

    def _told(self, spec: EpisodeSpec) -> Instruction:
        return OPPOSITE[spec.instruction] if self.kind == "wrong-branch" else spec.instruction

    def _override(self, j, state, info, a):
        if self.kind == "zero-steer":
            return 0.0, a[1]
        if self.kind == "averaged-fork" and self.specs[j].instruction == "any":
            ex, d = self.experts[j], info.direction
            o, n = ex.control(state, "outer", d), ex.control(state, "inner", d)
            return (o[0] + n[0]) / 2, (o[1] + n[1]) / 2
        return a


# -- the replanning Scheme and PolicyDriver (SPEC §4.2) -------------------------------------
@dataclass(frozen=True)
class Scheme:
    execute_k: int = 1  # actions executed per replan, 1 ≤ execute_k ≤ H
    n_samples: int = 4
    select: str = "coherence"  # "coherence" | "first"
    rho: float = 0.9
    n_steps: int = 4
    cfg_action: float = 1.0
    cfg_video: float = 1.0
    seed_mode: str = "per_replan"  # "per_replan" | "per_episode"

    def __post_init__(self) -> None:
        if self.execute_k < 1:
            raise ValueError(f"execute_k must be ≥ 1, got {self.execute_k}")
        if self.n_samples < 1:
            raise ValueError(f"n_samples must be ≥ 1, got {self.n_samples}")
        if self.n_steps < 1:
            raise ValueError(f"n_steps must be ≥ 1, got {self.n_steps}")
        if self.select not in ("coherence", "first"):
            raise ValueError(f"select must be 'coherence' or 'first', got {self.select!r}")
        if self.seed_mode not in ("per_replan", "per_episode"):
            raise ValueError(f"seed_mode must be 'per_replan' or 'per_episode', got {self.seed_mode!r}")


DEFAULT_SCHEME = Scheme()


NOISE_OFFSET_STRIDE = 1_000_000_000  # far past every episode seed, so an offset never lands on another episode's noise


def noise_seed(seed: int, sample: int, tick: int, mode: str) -> int:
    """The CPU generator seed of sample `sample` of an episode's replan at `tick` (SPEC §4.2 step 2)."""
    g = seed * 64 + sample
    return g * 100_003 + tick if mode == "per_replan" else g


def select_chunk(cands: np.ndarray, prev: np.ndarray | None, execute_k: int, select: str, rho: float) -> int:
    """Index of the candidate to execute (SPEC §4.2 step 4). cands (N, H, 2); prev the previously selected Chunk."""
    H = cands.shape[1]
    ov = H - execute_k
    if select == "first" or prev is None or ov <= 0 or len(cands) == 1:
        return 0
    w = rho ** np.arange(ov)
    cost = (np.linalg.norm(cands[:, :ov] - prev[None, execute_k:execute_k + ov], axis=-1) * w).sum(-1)
    return int(np.argmin(cost))  # first minimum → lowest index on ties


class PolicyDriver:
    """A Policy executing `execute_k` actions of a selected Chunk per replan; never averages Chunks.

    It reads the Observation only. Wrapping a `LegacyPolicy` (`wam-v1`) it is a privileged Driver: it also reads
    the true States' features from `privileged`, and reports label it "privileged (legacy State input)". Wrapping
    a WAM with the Pose State Token it is privileged too: it computes the Track-relative pose of the true States
    (`toycar.track.relative_labels`, as Dataset v2's labels) and reports label it "privileged (Pose State Token)"."""

    needs_frames = True

    def __init__(self, policy, scheme: Scheme = DEFAULT_SCHEME, *, batch: int = 24, name: str | None = None,
                 keep_candidates: bool = False, imagine: bool = False, noise_offset: int = 0) -> None:
        self.policy = policy
        self.noise_offset = int(noise_offset)  # 0 = the episode's own noise (eval); N ≠ 0: another repeatable draw
        self.legacy = bool(getattr(policy, "legacy", False))
        self.pose = bool(getattr(policy.config, "pose_token", False)) and not self.legacy
        self.privileged = bool(getattr(policy, "privileged", False))
        if self.pose and not self.privileged:
            raise ValueError("a WAM with the Pose State Token must be a privileged Driver")
        self.horizon = int(policy.horizon)
        if scheme.execute_k > self.horizon:
            raise ValueError(f"execute_k {scheme.execute_k} exceeds the Policy's horizon {self.horizon}")
        self.regression = policy.config.objective == "regression"
        if self.regression:
            scheme = replace(scheme, n_samples=1, cfg_action=1.0, cfg_video=1.0)
        self.scheme = scheme
        self.batch = batch
        self.name = name or policy.name or (policy.source.name if policy.source is not None else "policy")
        self.keep_candidates = keep_candidates
        self.imagine = imagine
        self.last_diag: dict[str, np.ndarray] = {}
        self.last_candidates: dict[int, np.ndarray] = {}
        self.last_latents: dict[int, object] = {}

    def reset(self, specs, envs, states, infos, observers=None) -> None:
        n = len(specs)
        self.seeds = [int(sp.seed) + NOISE_OFFSET_STRIDE * self.noise_offset for sp in specs]
        if self.pose:
            if envs is None or infos is None:
                raise ValueError(f"{self.name}: the Pose State Token needs the privileged envs and Infos in reset")
            self.tracks = [env.track for env in envs]
            self.directions = [info.direction for info in infos]
        self.queue: list[list[np.ndarray]] = [[] for _ in range(n)]
        self.prev: list[np.ndarray | None] = [None] * n

    def _noise(self, seeds: Sequence[int], tick: int):
        import torch

        from . import flow

        sc, xs_z, xs_a = self.scheme, [], []
        for s in seeds:
            for i in range(sc.n_samples):
                g = torch.Generator().manual_seed(noise_seed(int(s), i, tick, sc.seed_mode))
                z, a = flow.initial_noise(self.policy.config, 1, g)
                xs_z.append(z)
                xs_a.append(a)
        return (None if xs_z[0] is None else torch.cat(xs_z)), torch.cat(xs_a)

    def _pose(self, js: Sequence[int], states: Sequence[State]) -> np.ndarray:
        """(n, POSE_DIM) pose features of the true States of episodes js."""
        from .model import pose_features

        rows = [relative_labels(self.tracks[j], s.x, s.y, s.theta, self.directions[j]) for j, s in zip(js, states)]
        return pose_features([r.lateral_m for r in rows], [r.rel_heading for r in rows],
                             [s.v for s in states]).reshape(len(rows), -1)

    def _sample(self, obs: Observation, feats: np.ndarray | None, seeds: list[int], tick: int):
        sc = self.scheme
        kw = dict(n_samples=sc.n_samples, n_steps=sc.n_steps, cfg_action=sc.cfg_action, cfg_video=sc.cfg_video,
                  return_latents=self.imagine)
        if self.legacy:
            kw["state_features"] = feats
        elif self.pose:
            kw["pose"] = feats
        if self.regression:
            return self.policy.act(obs, seed=0, **kw)
        return self.policy.act(obs, noise=self._noise(seeds, tick), **kw)

    def act(self, rows, tick, obs, privileged) -> np.ndarray:
        if obs is None:
            raise ValueError(f"{self.name}: a PolicyDriver needs Observations")
        if self.legacy and privileged is None:
            raise ValueError(f"{self.name}: a LegacyPolicy needs the privileged States")
        if self.pose and privileged is None:
            raise ValueError(f"{self.name}: a WAM with the Pose State Token needs the privileged States")
        sc, H, n = self.scheme, self.horizon, len(rows)
        replanned = np.zeros(n, bool)
        selected = np.full(n, -1, np.int64)
        chunk_steer = np.full((n, H), np.nan)
        sample_ms = np.zeros(n)
        need = [r for r, j in enumerate(rows) if not self.queue[j]]
        self.last_candidates, self.last_latents = {}, {}
        for b0 in range(0, len(need), max(1, self.batch)):
            sub = need[b0:b0 + max(1, self.batch)]
            js = [rows[r] for r in sub]
            o = Observation(obs.frames[sub], obs.speed[sub], obs.instruction[sub])
            feats = np.stack([privileged[0][r].features() for r in sub]) if self.legacy else \
                self._pose(js, [privileged[0][r] for r in sub]) if self.pose else None
            t0 = time.perf_counter()
            res = self._sample(o, feats, [self.seeds[j] for j in js], int(tick))
            ms = 1000 * (time.perf_counter() - t0) / len(sub)
            for row, (r, j) in enumerate(zip(sub, js)):
                cands = res.actions[row]
                pick = select_chunk(cands, self.prev[j], sc.execute_k, sc.select, sc.rho)
                ch = cands[pick]
                self.prev[j] = ch
                self.queue[j] = [ch[t] for t in range(sc.execute_k)]
                replanned[r], selected[r], chunk_steer[r], sample_ms[r] = True, pick, ch[:, 0], ms
                if self.keep_candidates:
                    self.last_candidates[j] = cands
                if self.imagine and res.latents is not None:
                    self.last_latents[j] = res.latents[row, pick]
        out = np.stack([self.queue[j].pop(0) for j in rows]).astype(np.float64)
        self.last_diag = {"replanned": replanned, "selected": selected, "chunk_steer": chunk_steer,
                          "sample_ms": sample_ms}
        return out


# -- episodes (Step 9 SPEC §4.4, world v2 SPEC §12.5) ----------------------------------------
@dataclass
class EpisodeRecord:
    spec: EpisodeSpec
    score: EpisodeScore
    fractional_laps: float
    crash_tick: int | None
    crash_station_m: float | None
    crash_in_section: bool | None
    push_ticks: list[int]
    x: np.ndarray  # (steps + 1,) State after each step, start State at index 0
    y: np.ndarray
    theta: np.ndarray
    v: np.ndarray
    branch: np.ndarray  # (steps + 1,) int8: −1 / 0 outer / 1 inner
    station_m: np.ndarray  # (steps + 1,)
    lateral_m: np.ndarray  # (steps + 1,) at the nearest Route's projection, + = right of the episode's Direction
    rel_heading: np.ndarray  # (steps + 1,) rad, θ − travel tangent at the projection, wrapped
    curvature: np.ndarray  # (steps + 1,) 1/m at the projection, + = turning right of travel (0 on straights)
    action_driver: np.ndarray  # (steps, 2)
    action_exec: np.ndarray  # (steps, 2), after a Push
    dist_m: np.ndarray  # (steps,) distance to the centreline after the step (= |lateral_m[1:]|)
    expert_steer: np.ndarray  # (steps,) shadow expert's clean steer in the visited State (NaN without one)
    selected: np.ndarray  # (steps,) sample index of a replan, −1 when none
    dist0_m: float  # distance to the centreline of the start State
    progress_m: float  # the last Info.progress_m (a crashed episode: progress before the Crash)
    # (tick, selected Chunk's steer (H,), counterfactual Fork references (2, H) | None); references only for
    # replans 1 … min(MAX_ENTRY, H) Ticks before a Fork entry (world v2 SPEC §12.4)
    replans: list[tuple[int, np.ndarray, np.ndarray | None]] = field(default_factory=list)
    wall_s: float = 0.0
    ms_per_replan: float | None = None
    # (steps,) int8: the shadow expert's planned Branch after its act in the visited State (0 outer / 1 inner);
    # None without a shadow expert. DAgger labels follow it (`wam.dagger`).
    expert_branch: np.ndarray | None = None

    @property
    def steps(self) -> int:
        return len(self.dist_m)

    @property
    def track_spec(self) -> TrackSpec | None:
        return self.spec.track_spec

    @property
    def look(self) -> LookSpec | RenderParams | None:
        return self.spec.look

    @property
    def dist_state(self) -> np.ndarray:
        """(steps + 1,) distance to the centreline of the State at each Tick."""
        return np.concatenate([[self.dist0_m], self.dist_m])


def entries(branch: np.ndarray) -> list[int]:
    """Ticks te at which the State enters the fork section (branch[te] ≠ −1, branch[te−1] = −1)."""
    b = np.asarray(branch)
    return [int(t) for t in np.nonzero((b[1:] != -1) & (b[:-1] == -1))[0] + 1]


def attach_fork_references(rec: EpisodeRecord, track: Track) -> None:
    """Fill the counterfactual Fork references (`toycar.expert.fork_reference` from that Tick's true State) of
    every replan 1 ≤ e ≤ min(MAX_ENTRY, H) Ticks before a Fork entry; other replans keep None (SPEC §12.4)."""
    from .evaluate import MAX_ENTRY

    if not rec.replans:
        return
    H = len(rec.replans[0][1])
    emax = min(MAX_ENTRY, H)
    near = {t for te in entries(rec.branch) for t in range(te - emax, te)}
    out = []
    for t, steer, ref in rec.replans:
        if ref is None and t in near:
            st = State(float(rec.x[t]), float(rec.y[t]), float(rec.theta[t]), float(rec.v[t]))
            ref = fork_reference(track, st, rec.spec.direction, H)
        out.append((t, steer, ref))
    rec.replans = out


def relative_track(track: Track, x: np.ndarray, y: np.ndarray, theta: np.ndarray,
                   direction: Direction) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(lateral, relative heading, curvature) of each pose at the nearest Route's projection, in the episode's
    Direction (world v2 SPEC §6, §12.5): + = right of travel / turning right."""
    sgn = 1.0 if direction == "cw" else -1.0
    n = len(x)
    lat, head, curv = np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        name, proj = track.nearest(float(x[i]), float(y[i]))
        route = track.route(name)
        _, _, tangent = route.pose_at(proj.station_m)
        lat[i] = sgn * proj.lateral_m
        head[i] = wrap(float(theta[i]) - (tangent if sgn > 0 else tangent + math.pi))
        curv[i] = sgn * route.curvature_at(proj.station_m)
    return lat, head, curv


def run_episodes(driver: Driver, specs: Sequence[EpisodeSpec], *, batch: int = 24, shadow_expert: bool = True,
                 progress: Callable[[int, int], None] | None = None, max_steps: int = MAX_STEPS) -> list[EpisodeRecord]:
    """Play `specs` in lockstep with `driver`; one record per spec, in order (Step 9 SPEC §4.4, world v2 §12.1)."""
    specs = list(specs)
    n = len(specs)
    if n == 0:
        return []
    if hasattr(driver, "batch"):
        driver.batch = batch
    privileged = bool(getattr(driver, "privileged", False))
    frames = bool(getattr(driver, "needs_frames", True))
    envs, states, infos, pushes, shadows, observers = [], [], [], [], [], []
    for sp in specs:
        env, s, i = reset_env(sp, max_steps)
        envs.append(env), states.append(s), infos.append([i]), pushes.append(Push(sp))
        ob = Observer(env.resolution)
        if frames:
            ob.reset(env.track, env.look, s, i.direction, sp.instruction, sp.seed)
        observers.append(ob)
        if shadow_expert:
            ex = Expert(env.track, sp.instruction, CLEAN)
            ex.reset(sp.seed, s, i)
            shadows.append(ex)
    if privileged:
        driver.reset(specs, envs, list(states), [i[-1] for i in infos], observers)
    else:
        driver.reset([sp.public() for sp in specs], None, None, None, observers)
    logs = [{"st": [states[j]], "ad": [], "ae": [], "dist": [], "ex": [], "pb": [], "sel": [], "replans": [], "ms": []}
            for j in range(n)]
    walls = [0.0] * n
    alive = list(range(n))
    done = 0
    tick = 0
    while alive:
        t0 = time.perf_counter()
        obs = Observation.stack([observers[j].observation() for j in alive]) if frames else None
        priv = ([states[j] for j in alive], [infos[j][-1] for j in alive]) if privileged else None
        acts = np.asarray(driver.act(list(alive), tick, obs, priv), dtype=np.float64)
        if acts.shape != (len(alive), 2):
            raise ValueError(f"{driver.name}: act returned shape {acts.shape}, want ({len(alive)}, 2)")
        diag = getattr(driver, "last_diag", None) or {}
        finished = []
        for r, j in enumerate(alive):
            s, info = states[j], infos[j][-1]
            assert info.steps == tick, (info.steps, tick)
            lg = logs[j]
            if shadow_expert:
                lg["ex"].append(shadows[j].act(s, info).clean[0])
                lg["pb"].append(BRANCH_ID[shadows[j].planned_branch])
            else:
                lg["ex"].append(math.nan)
            a_drv = acts[r]
            a_exe = pushes[j](tick, a_drv)
            res = envs[j].step((float(a_exe[0]), float(a_exe[1])))
            states[j] = res.state
            infos[j].append(res.info)
            if frames:
                observers[j].step(res.state)
            lg["st"].append(res.state)
            lg["ad"].append(a_drv)
            lg["ae"].append(a_exe)
            lg["dist"].append(envs[j].track.distance_to_centerline(res.state.x, res.state.y))
            if "replanned" in diag and diag["replanned"][r]:
                lg["sel"].append(int(diag["selected"][r]))
                lg["replans"].append((tick, np.array(diag["chunk_steer"][r]), None))
                lg["ms"].append(float(diag["sample_ms"][r]))
            else:
                lg["sel"].append(-1)
            if res.terminated or res.truncated:
                finished.append(j)
        dt = time.perf_counter() - t0
        for j in alive:
            walls[j] += dt / len(alive)
        for j in finished:
            alive.remove(j)
            done += 1
            if progress is not None:
                progress(done, n)
        tick += 1
    return [_record(specs[j], envs[j], infos[j], logs[j], pushes[j], walls[j]) for j in range(n)]


def _record(spec: EpisodeSpec, env: CarEnv, infos: list[Info], lg: dict, push: Push, wall: float) -> EpisodeRecord:
    track = env.track
    score = score_episode(track, spec.instruction, infos)
    last = infos[-1]
    crashed = score.crashed
    st = lg["st"]
    s0 = st[0]
    x, y, th = np.array([s.x for s in st]), np.array([s.y for s in st]), np.array([s.theta for s in st])
    lat, head, curv = relative_track(track, x, y, th, spec.direction)
    rec = EpisodeRecord(
        spec=spec, score=score, fractional_laps=last.progress_m / track.length_m,
        crash_tick=last.steps if crashed else None, crash_station_m=last.station_m if crashed else None,
        crash_in_section=(last.branch is not None) if crashed else None, push_ticks=list(push.starts),
        x=x, y=y, theta=th, v=np.array([s.v for s in st]),
        branch=np.array([BRANCH_ID[i.branch] for i in infos], np.int8),
        station_m=np.array([i.station_m for i in infos]), lateral_m=lat, rel_heading=head, curvature=curv,
        action_driver=np.array(lg["ad"]).reshape(-1, 2), action_exec=np.array(lg["ae"]).reshape(-1, 2),
        dist_m=np.array(lg["dist"]), expert_steer=np.array(lg["ex"]), selected=np.array(lg["sel"], np.int64),
        dist0_m=track.distance_to_centerline(s0.x, s0.y), progress_m=float(last.progress_m),
        replans=lg["replans"], wall_s=wall, ms_per_replan=float(np.mean(lg["ms"])) if lg["ms"] else None,
        expert_branch=np.array(lg["pb"], np.int8) if len(lg["pb"]) == len(lg["ex"]) else None,
    )
    attach_fork_references(rec, track)
    return rec
