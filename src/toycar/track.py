"""Track geometry: two closed Routes made of exact line and arc primitives (SPEC §2–3), the Track
spec that defines a Track, the random Track generator `ff-1` (world v2 SPEC §2) and the
Track-relative labels (world v2 SPEC §6)."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .physics import CAR_LENGTH, CAR_WIDTH, R_MIN, wrap
from .state import Branch, Direction, State

WORLD_M = 40.0
ROAD_HALF_WIDTH_M = 2.5
KERB_M = 0.3
REACH_M = ROAD_HALF_WIDTH_M + KERB_M  # a car corner further than this from the centre line is a Crash
_TWO_PI = 2.0 * math.pi
TIE_M = 1e-9  # Route distances closer than this are a tie (→ outer)


@dataclass(frozen=True)
class TrackParams:
    center: tuple[float, float] = (20.0, 20.0)
    straight_m: float = 18.0  # length of top and bottom straights
    end_radius_m: float = 7.5  # radius of left and right end arcs
    fork_length_m: float = 18.0  # chord length of the fork (must equal straight_m)
    bulge_m: float = 6.0  # apex offset of each branch from the straight's line
    road_half_width_m: float = ROAD_HALF_WIDTH_M
    kerb_width_m: float = KERB_M

    def spec(self, name: str | None = None) -> TrackSpec:
        """Validate this stadium Track and emit its Track spec (world v2 SPEC §2.1)."""
        p = self
        if (p.road_half_width_m, p.kerb_width_m) != (ROAD_HALF_WIDTH_M, KERB_M):
            raise ValueError("road half-width and kerb width are fixed in world v2")
        if p.fork_length_m != p.straight_m:
            raise ValueError("fork_length_m must equal straight_m")
        alpha, rho = fork_geometry(p.fork_length_m, p.bulge_m)
        if not rho > R_MIN:
            raise ValueError(f"branch arc radius {rho:.3f} m must exceed R_MIN {R_MIN:.3f} m")
        reach = p.road_half_width_m + p.kerb_width_m
        if not 2.0 * p.bulge_m - 2.0 * reach > 0:
            raise ValueError("island is closed: bulge too small for the road width")
        cx, cy = p.center
        start = (cx - p.straight_m / 2.0, cy - p.end_radius_m, 0.0)
        # inner branch apex vs bottom straight: kerbs must not touch
        inner_apex_y = start[1] + p.bulge_m
        bottom_y = cy + p.end_radius_m
        if not (bottom_y - inner_apex_y) - 2.0 * reach > 0:
            raise ValueError("inner branch kerb overlaps the bottom straight's kerb")
        # whole road incl. kerb inside the frame (analytic extents)
        x_lo, x_hi = cx - p.straight_m / 2.0 - p.end_radius_m, cx + p.straight_m / 2.0 + p.end_radius_m
        y_lo, y_hi = start[1] - p.bulge_m, bottom_y
        if x_lo - reach < 0 or y_lo - reach < 0 or x_hi + reach > WORLD_M or y_hi + reach > WORLD_M:
            raise ValueError("road and kerb must lie within the 40 m × 40 m world")
        tail = (("arc", p.end_radius_m, math.pi), ("line", p.straight_m), ("arc", p.end_radius_m, math.pi))
        return TrackSpec("named", None, name, start, p.fork_length_m, p.bulge_m, tail)


def fork_geometry(chord_m: float, bulge_m: float) -> tuple[float, float]:
    """Symmetric 3-arc Fork: (α, ρ) with α = 2·atan(2b / c), ρ = c / (4·sin α)."""
    alpha = 2.0 * math.atan(2.0 * bulge_m / chord_m)
    return alpha, chord_m / (4.0 * math.sin(alpha))


@dataclass(frozen=True)
class TrackSpec:
    """Everything that defines a Track (world v2 SPEC §2.1). Hashable: the key of every per-Track cache."""

    generator: str  # "ff-1" for generated Tracks, "named" for TrackParams-built ones (V1_TRACK, WIDE_FORK)
    seed: int | None  # Track seed (provenance only); None for named specs
    name: str | None  # "v1" / "wide_fork" for named specs, else None
    start: tuple[float, float, float]  # Fork pose (x, y, θ): Station 0, start of both Routes
    chord_m: float  # Fork chord c
    bulge_m: float  # Fork bulge b
    tail: tuple[tuple, ...]  # primitives from the Merge back to the Fork: ("line", L) | ("arc", R, Δθ)

    def to_json(self) -> dict:
        return {"generator": self.generator, "seed": self.seed, "name": self.name, "start": list(self.start),
                "chord_m": self.chord_m, "bulge_m": self.bulge_m, "tail": [list(p) for p in self.tail]}

    @classmethod
    def from_json(cls, d: dict) -> TrackSpec:
        tail = tuple((p[0], *(float(v) for v in p[1:])) for p in d["tail"])
        return cls(d["generator"], d.get("seed"), d.get("name"), tuple(float(v) for v in d["start"]),
                   float(d["chord_m"]), float(d["bulge_m"]), tail)

    def routes(self) -> tuple[Route, Route]:
        alpha, rho = fork_geometry(self.chord_m, self.bulge_m)
        return (Route("outer", self.start, [("arc", rho, -alpha), ("arc", rho, 2 * alpha), ("arc", rho, -alpha), *self.tail]),
                Route("inner", self.start, [("arc", rho, alpha), ("arc", rho, -2 * alpha), ("arc", rho, alpha), *self.tail]))


@dataclass(frozen=True)
class Projection:
    station_m: float  # s of the closest centerline point on this Route
    lateral_m: float  # signed offset along the Route's right-hand normal (+ = right of the cw tangent)
    distance_m: float  # |lateral_m|


@dataclass(frozen=True)
class _Prim:
    """One primitive. Lines: sign == 0. Arcs: sign = ±1 (+ = clockwise), radius R, centre (cx, cy)."""

    s0: float
    length: float
    x0: float
    y0: float
    th0: float
    sign: int
    radius: float
    cx: float
    cy: float

    def pose(self, u: float) -> tuple[float, float, float]:
        if self.sign == 0:
            return (self.x0 + u * math.cos(self.th0), self.y0 + u * math.sin(self.th0), self.th0)
        th = self.th0 + self.sign * u / self.radius
        sr = self.sign * self.radius
        return (self.cx + sr * math.sin(th), self.cy - sr * math.cos(th), th)

    def curvature(self) -> float:
        return 0.0 if self.sign == 0 else self.sign / self.radius

    def candidates(self, x: float, y: float) -> list[float]:
        """Local arc lengths u of candidate closest points, in increasing u."""
        if self.sign == 0:
            u = (x - self.x0) * math.cos(self.th0) + (y - self.y0) * math.sin(self.th0)
            return [min(max(u, 0.0), self.length)]
        out = [0.0]
        qx, qy = x - self.cx, y - self.cy
        if qx != 0.0 or qy != 0.0:
            th = math.atan2(qy, qx) + self.sign * math.pi / 2
            u = self.radius * ((self.sign * (th - self.th0)) % _TWO_PI)
            if u <= self.length:
                out.append(u)
        out.append(self.length)
        return out

    def distance_grid(self, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        """Vectorised distance from points to this primitive (used for background rendering)."""
        if self.sign == 0:
            c, s = math.cos(self.th0), math.sin(self.th0)
            u = np.clip((px - self.x0) * c + (py - self.y0) * s, 0.0, self.length)
            return np.hypot(px - (self.x0 + u * c), py - (self.y0 + u * s))
        qx, qy = px - self.cx, py - self.cy
        r = np.hypot(qx, qy)
        th = np.arctan2(qy, qx) + self.sign * math.pi / 2
        u = self.radius * np.mod(self.sign * (th - self.th0), _TWO_PI)
        x1, y1, _ = self.pose(self.length)
        d_end = np.minimum(np.hypot(px - self.x0, py - self.y0), np.hypot(px - x1, py - y1))
        return np.where(u <= self.length, np.abs(r - self.radius), d_end)


class Route:
    """One closed centerline. Station s is arc length from the Fork, clockwise."""

    def __init__(self, name: Branch, start: tuple[float, float, float], spec: list[tuple]) -> None:
        self.name: Branch = name
        prims: list[_Prim] = []
        x, y, th = start
        s = 0.0
        for item in spec:
            if item[0] == "line":
                length = item[1]
                p = _Prim(s, length, x, y, th, 0, 0.0, 0.0, 0.0)
            else:
                _, radius, turn = item
                sign = 1 if turn > 0 else -1
                length = radius * abs(turn)
                # centre lies along the right normal r(θ) = (−sin θ, cos θ) for a cw turn
                cx = x + sign * radius * -math.sin(th)
                cy = y + sign * radius * math.cos(th)
                p = _Prim(s, length, x, y, th, sign, radius, cx, cy)
            prims.append(p)
            x, y, th = p.pose(p.length)
            s += length
        if not (math.hypot(x - start[0], y - start[1]) < 1e-9 and abs(wrap(th - start[2])) < 1e-9):
            raise AssertionError(f"route {name} does not close: end=({x}, {y}, {th})")
        self._prims = prims
        self._starts = [p.s0 for p in prims]
        self.length_m: float = s

    def _prim_at(self, s: float) -> tuple[_Prim, float]:
        s = s % self.length_m
        i = bisect.bisect_right(self._starts, s) - 1
        p = self._prims[i]
        return p, min(s - p.s0, p.length)

    def pose_at(self, s: float) -> tuple[float, float, float]:
        """(x, y, cw tangent heading in (−π, π]); s taken mod length."""
        p, u = self._prim_at(s)
        x, y, th = p.pose(u)
        return x, y, wrap(th)

    def curvature_at(self, s: float) -> float:
        p, _ = self._prim_at(s)
        return p.curvature()

    def project(self, x: float, y: float) -> Projection:
        best_d = math.inf
        best: tuple[float, float, float, float] | None = None  # (s, px, py, th)
        for p in self._prims:
            for u in p.candidates(x, y):
                px, py, th = p.pose(u)
                d = math.hypot(x - px, y - py)
                if d < best_d:  # strict: ties go to the lower Station
                    best_d = d
                    best = (p.s0 + u, px, py, th)
        assert best is not None
        s, px, py, th = best
        if s >= self.length_m:
            s -= self.length_m
        side = (x - px) * -math.sin(th) + (y - py) * math.cos(th)
        return Projection(s, math.copysign(best_d, side) if best_d > 0 else 0.0, best_d)

    def distance_grid(self, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        d = np.full(np.broadcast(px, py).shape, np.inf)
        for p in self._prims:
            np.minimum(d, p.distance_grid(px, py), out=d)
        return d


class Track:
    def __init__(self, spec: TrackSpec | TrackParams | None = None) -> None:
        if spec is None:
            spec = V1_TRACK
        elif isinstance(spec, TrackParams):
            spec = spec.spec()
        self.spec: TrackSpec = spec
        alpha, rho = fork_geometry(spec.chord_m, spec.bulge_m)
        if not rho > R_MIN:
            raise ValueError(f"branch arc radius {rho:.3f} m must exceed R_MIN {R_MIN:.3f} m")
        self.outer, self.inner = spec.routes()
        self.length_m: float = self.outer.length_m
        self.fork_station_m: float = 0.0
        self.merge_station_m: float = 4.0 * rho * alpha
        if abs(self.inner.length_m - self.outer.length_m) > 1e-9:
            raise AssertionError("routes have different lengths")

    @classmethod
    def default(cls) -> Track:
        return cls(V1_TRACK)

    @staticmethod
    def of(spec: TrackSpec) -> Track:
        """The shared, read-only Track for `spec`, from a spec-keyed cache (world v2 SPEC §4.1)."""
        return _track_of(spec)

    def route(self, name: Branch) -> Route:
        if name == "outer":
            return self.outer
        if name == "inner":
            return self.inner
        raise ValueError(f"unknown route {name!r}")

    def nearest(self, x: float, y: float) -> tuple[Branch, Projection]:
        """The nearest Route and the projection onto it. Ties (within TIE_M) go to the outer Route:
        off the Fork section both Routes are the same road, and their distances differ only by
        rounding, so without the tolerance the choice there would be a float coin flip."""
        po = self.outer.project(x, y)
        pi = self.inner.project(x, y)
        return ("outer", po) if po.distance_m <= pi.distance_m + TIE_M else ("inner", pi)

    def in_fork(self, station_m: float) -> bool:
        return self.fork_station_m <= station_m < self.merge_station_m

    def locate(self, x: float, y: float) -> tuple[float, Branch | None]:
        name, proj = self.nearest(x, y)
        s = proj.station_m
        return s, (name if self.in_fork(s) else None)

    def distance_to_centerline(self, x: float, y: float) -> float:
        return min(self.outer.project(x, y).distance_m, self.inner.project(x, y).distance_m)

    def distance_grid(self, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        """Vectorised distance_to_centerline over arrays of points."""
        return np.minimum(self.outer.distance_grid(px, py), self.inner.distance_grid(px, py))

    def car_corners(self, state: State) -> list[tuple[float, float]]:
        fx, fy = math.cos(state.theta), math.sin(state.theta)
        rx, ry = -fy, fx
        hl, hw = CAR_LENGTH / 2.0, CAR_WIDTH / 2.0
        return [
            (state.x + a * hl * fx + b * hw * rx, state.y + a * hl * fy + b * hw * ry)
            for a in (1.0, -1.0)
            for b in (1.0, -1.0)
        ]

    def is_crash(self, state: State) -> bool:
        return any(self.distance_to_centerline(cx, cy) > REACH_M for cx, cy in self.car_corners(state))


TRACK_CACHE = 64


@lru_cache(maxsize=TRACK_CACHE)
def _track_of(spec: TrackSpec) -> Track:
    return Track(spec)


# -- named Track specs (world v2 SPEC §2.1) ---------------------------------------------------
V1_TRACK = TrackParams().spec(name="v1")
WIDE_FORK = TrackParams(bulge_m=7.0).spec(name="wide_fork")


# -- Track-relative labels (world v2 SPEC §6) ------------------------------------------------
BRANCH_ID: dict[Branch | None, int] = {"outer": 0, "inner": 1, None: -1}
CURVATURE_AHEAD_M = 10.0  # curvature ahead averages the nearest Route over this distance
_AHEAD_OFFSETS = tuple(float(k) for k in range(int(CURVATURE_AHEAD_M) + 1))  # 0, 1, …, 10 m


@dataclass(frozen=True)
class RelLabels:
    """The car's pose relative to the road, from the nearest Route, in the episode's Direction."""

    lateral_m: float  # + = right of travel
    rel_heading: float  # rad, θ − travel tangent, wrapped to (−π, π]
    branch: int  # 0 outer, 1 inner, −1 shared (BRANCH_ID)
    curvature_ahead: float  # 1/m, + = turning right of travel
    station_m: float  # Station of the projection; bookkeeping, not a readout label


def _direction_sign(direction: Direction) -> float:
    if direction == "cw":
        return 1.0
    if direction == "ccw":
        return -1.0
    raise ValueError(f"unknown direction {direction!r}")


def relative_labels(track: Track, x: float, y: float, theta: float, direction: Direction) -> RelLabels:
    """Track-relative labels of the pose (x, y, θ) (world v2 SPEC §6). Pure and Privileged.

    Travel is the episode Direction, not the car's nose: a turned-round car shows ≈ ±π. Station grows
    along the cw tangent, so for ccw travel lateral and curvature flip sign and the tangent turns by π.
    """
    sgn = _direction_sign(direction)
    name, proj = track.nearest(x, y)
    route = track.route(name)
    s = proj.station_m
    _, _, tangent = route.pose_at(s)
    travel = tangent if sgn > 0 else tangent + math.pi
    curv = math.fsum(route.curvature_at(s + sgn * d) for d in _AHEAD_OFFSETS) / len(_AHEAD_OFFSETS)
    return RelLabels(
        lateral_m=sgn * proj.lateral_m,
        rel_heading=wrap(theta - travel),
        branch=BRANCH_ID[name if track.in_fork(s) else None],
        curvature_ahead=sgn * curv,
        station_m=s,
    )


def relative_labels_batch(track: Track, states: np.ndarray, direction: Direction) -> dict[str, np.ndarray]:
    """relative_labels over rows of (x, y, θ, …) (shape (n, ≥ 3), e.g. (n, 4) raw States).

    Returns float64 arrays `lateral_m`, `rel_heading`, `curvature_ahead`, `station_m` and an int8 `branch`.
    """
    states = np.asarray(states, dtype=np.float64)
    if states.ndim != 2 or states.shape[1] < 3:
        raise ValueError(f"states must have shape (n, >= 3), got {states.shape}")
    rows = [relative_labels(track, float(x), float(y), float(th), direction) for x, y, th in states[:, :3]]
    return {
        "lateral_m": np.array([r.lateral_m for r in rows], dtype=np.float64),
        "rel_heading": np.array([r.rel_heading for r in rows], dtype=np.float64),
        "branch": np.array([r.branch for r in rows], dtype=np.int8),
        "curvature_ahead": np.array([r.curvature_ahead for r in rows], dtype=np.float64),
        "station_m": np.array([r.station_m for r in rows], dtype=np.float64),
    }


# -- the random Track generator ff-1 (world v2 SPEC §2.3) --------------------------------------
GENERATOR_VERSION = "ff-1"
GEN = dict(K=(4, 8), b=(5.5, 7.0), c_extra=(0.0, 6.0), lead=(1.0, 3.0), fork_tangent=(3.0, 8.0),
           R=(4.5, 12.0), max_defl_deg=120.0, h=(10.0, 20.0), spread=(0.35, 1.0), L=(60.0, 140.0))
R_MIN_GEN = 4.5  # m, every arc (Fork arcs and fillets)
MARGIN_M = 0.7  # kerb edge to frame edge
D_SEP_M = 8.0  # clearance between road parts far apart along the Route
ISLAND_MIN_M = 5.4  # 2b − 2·REACH_M
KEEP_CONVEX = 0.2  # convex-only Tracks kept with this probability
TRACK_STRIDE = 100_000

_LO, _HI = REACH_M + MARGIN_M, WORLD_M - REACH_M - MARGIN_M  # allowed centre-line box [3.5, 36.5]


class TrackReject(Exception):
    """`generate` or `check_spec` refused a Track; the message is the reason."""


def _sample_route(route: Route, ds: float) -> tuple[np.ndarray, np.ndarray]:
    s = np.arange(0.0, route.length_m, ds)
    return s, np.array([route.pose_at(float(si))[:2] for si in s])


def check_spec(spec: TrackSpec) -> None:
    """The decided Track checks; raises TrackReject(reason). Radii ≥ R_MIN_GEN hold by construction."""
    if 2.0 * spec.bulge_m - 2.0 * REACH_M < ISLAND_MIN_M:
        raise TrackReject("island")
    outer, inner = spec.routes()
    if not (GEN["L"][0] <= outer.length_m <= GEN["L"][1]):
        raise TrackReject("length")
    s_gap = math.pi * D_SEP_M / 2.0
    for route in (outer, inner):
        s, xy = _sample_route(route, 0.25)
        if xy.min() < _LO or xy.max() > _HI:
            raise TrackReject("bounds")
        d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
        sep = np.abs(s[:, None] - s[None, :])
        sep = np.minimum(sep, route.length_m - sep)
        if np.any(d[sep >= s_gap] < D_SEP_M):
            raise TrackReject("clearance")


def _wrap_gen(a: float) -> float:
    # the prototype's wrap to [−π, π); part of the generator's definition
    return (a + math.pi) % _TWO_PI - math.pi


def _polygon(seed: int) -> tuple[TrackSpec, np.ndarray]:
    """Steps 1–4: Fork, polygon, fillets, rotate and place. Returns (spec, fillet deflections)."""
    g = GEN
    rng = np.random.default_rng(seed)
    # 1. Fork
    b = rng.uniform(*g["b"])
    cmin = next(cc for cc in np.arange(10.0, 40.0, 0.05) if fork_geometry(cc, b)[1] >= R_MIN_GEN)
    c = rng.uniform(cmin + g["c_extra"][0], cmin + g["c_extra"][1])
    alpha, rho = fork_geometry(c, b)
    if rho < R_MIN_GEN:
        raise TrackReject("fork_radius")
    lead_b, lead_a = rng.uniform(*g["lead"], 2)
    tA, tB = rng.uniform(*g["fork_tangent"], 2)
    Ef = tA + lead_b + c + lead_a + tB
    # 2. polygon: Fork edge A→B along +x at y = 0, interior +y (right of travel, y down)
    K = int(rng.integers(g["K"][0], g["K"][1] + 1))
    h = rng.uniform(*g["h"])
    C = np.array([0.0, h])
    A = np.array([-Ef / 2, 0.0])
    B = np.array([Ef / 2, 0.0])
    aB = math.atan2(B[1] - C[1], B[0] - C[0])
    aA = math.atan2(A[1] - C[1], A[0] - C[0])
    span = (aA - aB) % _TWO_PI
    m = K - 2
    u = np.sort((np.arange(m) + 0.5 + rng.uniform(-0.35, 0.35, m)) / m)
    angs = aB + span * u
    rB = np.hypot(*(B - C))
    rA = np.hypot(*(A - C))
    rad = rng.uniform(*g["spread"], m) * rng.uniform(0.8 * min(rA, rB), 1.2 * max(rA, rB))
    Q = np.stack([C[0] + rad * np.cos(angs), C[1] + rad * np.sin(angs)], axis=1)
    pts = np.vstack([A, B, Q])  # edge 0 is the Fork edge
    n = len(pts)
    E = np.roll(pts, -1, axis=0) - pts
    elen = np.hypot(E[:, 0], E[:, 1])
    head = np.arctan2(E[:, 1], E[:, 0])
    defl = np.array([_wrap_gen(head[i] - head[i - 1]) for i in range(n)])
    if abs(defl.sum() - _TWO_PI) > 1e-6:
        raise TrackReject("turning")
    if np.any(np.abs(defl) > math.radians(g["max_defl_deg"])):
        raise TrackReject("defl")
    # 3. fillets: tangent budget half of each adjacent edge; the Fork edge gives tA at A, tB at B
    budget_in = 0.5 * np.roll(elen, 1)
    budget_out = 0.5 * elen
    budget_out[0] = tA
    budget_in[1] = tB
    Rmax = np.minimum(budget_in, budget_out) / np.tan(np.abs(defl) / 2)
    R = np.minimum(rng.uniform(*g["R"], n), Rmax)
    if np.any(R < R_MIN_GEN):
        raise TrackReject("fillet")
    T = R * np.tan(np.abs(defl) / 2)
    straight = elen - T - np.roll(T, -1)
    straight[0] = Ef - T[0] - T[1]
    # 4. rotate, then place inside the allowed box
    rot = rng.uniform(0, _TWO_PI)
    cr, sr = math.cos(rot), math.sin(rot)
    fx = A[0] + tA + lead_b
    start = (cr * fx - sr * 0.0, sr * fx + cr * 0.0, _wrap_gen(head[0] + rot))
    lead_after = Ef - tA - lead_b - c - T[1]
    lead_before = tA + lead_b - T[0]
    tail: list[tuple] = []
    if lead_after > 1e-9:
        tail.append(("line", float(lead_after)))
    for j in range(1, n + 1):
        i = j % n
        tail.append(("arc", float(R[i]), float(defl[i])))
        if i == 0:
            if lead_before > 1e-9:
                tail.append(("line", float(lead_before)))
        elif straight[i] > 1e-9:
            tail.append(("line", float(straight[i])))
    spec = TrackSpec(GENERATOR_VERSION, seed, None, tuple(float(v) for v in start), float(c), float(b), tuple(tail))
    _, xy = _sample_route(spec.routes()[0], 0.5)
    ext = xy.max(0) - xy.min(0)
    if np.any(ext > _HI - _LO):
        raise TrackReject("too_big")
    off = _LO + rng.uniform(0, 1, 2) * (_HI - _LO - ext) - xy.min(0)
    start = (float(start[0] + off[0]), float(start[1] + off[1]), float(start[2]))
    return TrackSpec(GENERATOR_VERSION, seed, None, start, float(c), float(b), tuple(tail)), defl


def generate(seed: int) -> TrackSpec:
    """Track seed → Track spec, or raise TrackReject(reason)."""
    try:
        spec, _ = _polygon(seed)
        check_spec(spec)
    except AssertionError as e:  # a Route that does not close
        raise TrackReject("closure") from e
    return spec


def is_convex(spec: TrackSpec) -> bool:
    """No concave corner: every tail arc turns clockwise (Δθ > 0)."""
    return all(p[2] > 0 for p in spec.tail if p[0] == "arc")


def thinned(spec: TrackSpec) -> bool:
    """Convex thinning: a convex Track is dropped unless default_rng([seed, 99]).random() < KEEP_CONVEX."""
    return is_convex(spec) and not np.random.default_rng([spec.seed, 99]).random() < KEEP_CONVEX


def draw_track(block: int, k: int) -> TrackSpec:
    """The Track for slot k of a block: the first accepted seed of block + k·TRACK_STRIDE + attempt."""
    base = block + k * TRACK_STRIDE
    for attempt in range(TRACK_STRIDE):
        try:
            spec = generate(base + attempt)
        except TrackReject:
            continue
        if not thinned(spec):
            return spec
    raise RuntimeError(f"no Track accepted in {TRACK_STRIDE} seeds from {base}")
