"""Pure 64×64 RGB renderer: a per-(Track, Look) uint8 sub-pixel background, the car drawn over it at
sub-pixel level, a 4 × 4 block mean, then the Look's lighting (Step 1 SPEC §5, world v2 SPEC §3.4)."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .look import RGB, V1_LOOK, LookSpec, RenderParams, lift_render_params
from .physics import CAR_LENGTH, CAR_WIDTH
from .state import State
from .track import KERB_M, ROAD_HALF_WIDTH_M, WORLD_M, Track, TrackSpec

__all__ = ["RGB", "Background", "LookSpec", "RenderParams", "background", "draw", "render"]

SUPERSAMPLE = 4
NOSE_FRACTION = V1_LOOK.nose_frac  # the v1 car's nose fraction
BACKGROUND_CACHE = 64  # (Track spec, Look) backgrounds kept in memory
ROAD_CELL_M = WORLD_M / 128  # fine road noise: a 128 × 128 grid of 0.3125 m cells (2 × 2 sub-pixels at 64)

_GRASS, _KERB, _ROAD = 0, 1, 2  # background classes


def _centres(n: int) -> np.ndarray:
    """World coordinates (m) of the centres of n cells across the frame."""
    return (np.arange(n, dtype=np.float64) + 0.5) * (WORLD_M / n)


@lru_cache(maxsize=BACKGROUND_CACHE)
def _classes(track_spec: TrackSpec, n: int) -> np.ndarray:
    """Sub-pixel classes (grass / kerb / road), (n, n) int8, read-only. Look-independent."""
    c = _centres(n)
    px, py = np.meshgrid(c, c)  # px varies along columns (x), py along rows (y)
    d = Track(track_spec).distance_grid(px, py)
    classes = np.full((n, n), _GRASS, dtype=np.int8)
    classes[d < ROAD_HALF_WIDTH_M + KERB_M] = _KERB
    classes[d < ROAD_HALF_WIDTH_M] = _ROAD
    classes.flags.writeable = False
    return classes


def _value_noise(rng: np.random.Generator, scale_m: float, c: np.ndarray) -> np.ndarray:
    """Smooth value noise in [−1, 1] on a lattice of ≈ scale_m metres, sampled at the cell centres c."""
    g = max(2, int(round(WORLD_M / scale_m)) + 2)
    coarse = rng.uniform(-1, 1, (g, g))
    t = c / WORLD_M * (g - 1)
    i = np.clip(t.astype(int), 0, g - 2)
    f = t - i
    f = f * f * (3 - 2 * f)
    row = coarse[i] * (1 - f)[:, None] + coarse[i + 1] * f[:, None]  # (n, g)
    return row[:, i] * (1 - f)[None, :] + row[:, i + 1] * f[None, :]  # (n, n)


def _subpixels(track_spec: TrackSpec, look: LookSpec, n: int) -> np.ndarray:
    """The sub-pixel background, (n, n, 3) uint8. Textures and decor are in world space; at n = 256
    this is the prototype's `looks.background`, rounded once to uint8 (which is the definition)."""
    classes = _classes(track_spec, n)
    rng = np.random.default_rng([look.seed, 5])
    c = _centres(n)
    px, py = np.meshgrid(c, c)
    grass = np.broadcast_to(np.array(look.grass), (n, n, 3)).copy()
    if look.grass_tex == "noise":
        grass += look.grass_tex_amp * _value_noise(rng, look.grass_tex_scale_m, c)[..., None]
    elif look.grass_tex == "gradient":
        a = rng.uniform(0, 2 * math.pi)
        half = WORLD_M / 2
        t = ((px - half) * math.cos(a) + (py - half) * math.sin(a)) / WORLD_M + 0.5
        t = np.clip(t, 0, 1)[..., None]
        grass = (1 - t) * np.array(look.grass) + t * np.array(look.grass2)
    elif look.grass_tex == "checker":
        sq = ((px // look.grass_tex_scale_m + py // look.grass_tex_scale_m) % 2).astype(bool)
        grass[sq] = look.grass2
    elif look.grass_tex != "flat":
        raise ValueError(f"unknown grass texture {look.grass_tex!r}")
    road = np.broadcast_to(np.array(look.road), (n, n, 3)).copy()
    if look.road_tex == "fine":
        cells = rng.uniform(-1, 1, (128, 128))
        k = np.minimum((c / ROAD_CELL_M).astype(int), 127)
        road += look.road_tex_amp * cells[k][:, k][..., None]
    elif look.road_tex != "flat":
        raise ValueError(f"unknown road texture {look.road_tex!r}")
    img = grass
    img[classes == _KERB] = look.kerb
    on_road = classes == _ROAD
    img[on_road] = road[on_road]
    for x, y, r, colour in look.decor:
        img[(px - x) ** 2 + (py - y) ** 2 < r * r] = colour
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def _is_flat(look: LookSpec) -> bool:
    """Flat textures and no decor: the sub-pixel background is one uint8 colour per class."""
    return look.grass_tex == "flat" and look.road_tex == "flat" and not look.decor


@lru_cache(maxsize=BACKGROUND_CACHE)
def _class_counts(track_spec: TrackSpec, resolution: int, ss: int) -> np.ndarray:
    """Per output pixel, how many of its ss × ss sub-pixels are grass / kerb / road: (res, res, 3) float64."""
    blocks = _classes(track_spec, resolution * ss).reshape(resolution, ss, resolution, ss)
    counts = np.stack([(blocks == k).sum(axis=(1, 3)) for k in (_GRASS, _KERB, _ROAD)], axis=-1).astype(np.float64)
    counts.flags.writeable = False
    return counts


class Background:
    """Everything about a Frame but the car, for one (Track spec, Look, resolution): the uint8
    sub-pixel background `sub` (the definition) and the lit Frame without the car, `base`.

    Flat Looks without decor (every v1 Look) skip materialising `sub`: it is exactly
    `palette[classes]`, so the base Frame is `counts @ palette / ss²` (integer sums, exact) and the
    car patch indexes the palette. A new v1 colour set then costs ≈ 0.1 ms instead of a full build.
    """

    def __init__(self, track_spec: TrackSpec | None, look: LookSpec, resolution: int, ss: int,
                 sub: np.ndarray | None = None) -> None:
        """`sub`, if given, is the (n, n, 3) uint8 sub-pixel background of (Track spec, Look), e.g. a row
        of the dataset's disk cache; the Track spec is then not needed."""
        self.look, self.resolution, self.supersample = look, resolution, ss
        n = resolution * ss
        u = (np.arange(resolution) + 0.5) / resolution - 0.5  # output-pixel centres in (−0.5, 0.5)
        gu, gw = np.meshgrid(u, u)  # gu: column, gw: row
        self.grad = (look.grad_levels * 2 * (gu * math.cos(look.grad_dir) + gw * math.sin(look.grad_dir)))[..., None]
        self.wb = np.array(look.wb, dtype=np.float64)
        self._sub: np.ndarray | None = None
        self._palette: np.ndarray | None = None
        if sub is not None:
            if sub.shape != (n, n, 3) or sub.dtype != np.uint8:
                raise ValueError(f"sub must be ({n}, {n}, 3) uint8, got {sub.shape} {sub.dtype}")
            self._sub = sub
            mean = _block_mean(sub, ss)
        elif track_spec is None:
            raise ValueError("a Background needs a Track spec or a sub-pixel background")
        elif _is_flat(look):
            self._classes = _classes(track_spec, n)
            colours = np.array([look.grass, look.kerb, look.road], dtype=np.float64)
            self._palette = np.clip(np.round(colours), 0, 255)  # uint8 values, held as float64
            mean = _class_counts(track_spec, resolution, ss) @ self._palette / (ss * ss)
        else:
            self._sub = _subpixels(track_spec, look, n)
            self._sub.flags.writeable = False
            mean = _block_mean(self._sub, ss)
        self.base = self.light(mean)
        self.base.flags.writeable = False

    @property
    def sub(self) -> np.ndarray:
        """(n, n, 3) uint8 sub-pixel background, n = resolution · supersample."""
        if self._sub is None:
            self._sub = self._palette.astype(np.uint8)[self._classes]
            self._sub.flags.writeable = False
        return self._sub

    def patch(self, rows: slice, cols: slice) -> np.ndarray:
        """A float64 copy of the sub-pixel background over (rows, cols)."""
        if self._palette is not None:
            return self._palette[self._classes[rows, cols]]
        return self.sub[rows, cols].astype(np.float64)

    def light(self, mean: np.ndarray, rows: slice = slice(None), cols: slice = slice(None)) -> np.ndarray:
        """Block means → lit uint8 pixels: mean × brightness × wb + gradient, rounded half to even.
        For a v1 Look (1.0, 1.0, 0.0) this is exact, so v1 Frames stay bit-identical."""
        out = mean * self.look.brightness * self.wb + self.grad[rows, cols]
        return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _block_mean(sub: np.ndarray, ss: int) -> np.ndarray:
    h, w, _ = sub.shape
    return sub.reshape(h // ss, ss, w // ss, ss, 3).mean(axis=(1, 3), dtype=np.float64)


@lru_cache(maxsize=BACKGROUND_CACHE)
def _background(track_spec: TrackSpec, look: LookSpec, resolution: int, ss: int) -> Background:
    return Background(track_spec, look, resolution, ss)


def background(track: Track, look: LookSpec = V1_LOOK, resolution: int = 64) -> Background:
    """The cached background of (Track, Look): LRU over the last BACKGROUND_CACHE pairs."""
    return _background(track.spec, look, resolution, SUPERSAMPLE)


@lru_cache(maxsize=256)
def _lift(rp: RenderParams) -> LookSpec:
    return lift_render_params(rp)


def render(state: State, track: Track, look: LookSpec | RenderParams = V1_LOOK, resolution: int = 64) -> np.ndarray:
    """Render one Frame: uint8 array of shape (resolution, resolution, 3).

    A v1 `RenderParams` is lifted to its v1 Look (and keeps its supersample); for a v1 Look the
    Frame equals the pre-v2 renderer bit for bit (world v2 SPEC §3.4).
    """
    if isinstance(look, RenderParams):
        ss = look.supersample
        look = _lift(look)
    else:
        ss = SUPERSAMPLE
    return draw(_background(track.spec, look, resolution, ss), state)


def draw(bg: Background, state: State) -> np.ndarray:
    """One Frame: the car at `state` over a prepared background (`render` without the cache lookup)."""
    return _draw_car(bg.base.copy(), bg, state)


def _draw_car(out: np.ndarray, bg: Background, state: State) -> np.ndarray:
    """Draw the car into out (the lit background) over its sub-pixel bounding box, expanded to whole
    output pixels. Outside the car the patch path reproduces the base Frame exactly."""
    look, ss = bg.look, bg.supersample
    n = bg.resolution * ss
    length, width = CAR_LENGTH * look.car_len, CAR_WIDTH * look.car_wid  # drawn size (visual only)
    cell = WORLD_M / n
    reach = 0.5 * math.hypot(length, width)
    j0 = max(0, int(math.floor((state.x - reach) / cell)) // ss * ss)
    j1 = min(n, (int(math.ceil((state.x + reach) / cell)) // ss + 1) * ss)
    i0 = max(0, int(math.floor((state.y - reach) / cell)) // ss * ss)
    i1 = min(n, (int(math.ceil((state.y + reach) / cell)) // ss + 1) * ss)
    if j0 >= j1 or i0 >= i1:
        return out

    xs = (np.arange(j0, j1, dtype=np.float64) + 0.5) * cell - state.x
    ys = (np.arange(i0, i1, dtype=np.float64) + 0.5) * cell - state.y
    fx, fy = math.cos(state.theta), math.sin(state.theta)
    fwd = xs[None, :] * fx + ys[:, None] * fy
    lat = xs[None, :] * -fy + ys[:, None] * fx
    car = (np.abs(fwd) < length / 2) & (np.abs(lat) < width / 2)
    if not car.any():
        return out
    nose_len = look.nose_frac * length
    nose = car & (fwd > length / 2 - nose_len)
    if look.nose_shape == "wedge":
        # triangular nose: full width at its back, a point at the front; the body loses its front corners
        nose &= np.abs(lat) < (width / 2) * (length / 2 - fwd) / nose_len
        car &= (fwd < length / 2 - nose_len) | nose
    elif look.nose_shape != "rect":
        raise ValueError(f"unknown nose shape {look.nose_shape!r}")

    patch = bg.patch(slice(i0, i1), slice(j0, j1))
    patch[car] = look.body
    patch[nose] = look.nose
    rows, cols = slice(i0 // ss, i1 // ss), slice(j0 // ss, j1 // ss)
    out[rows, cols] = bg.light(_block_mean(patch, ss), rows, cols)
    return out
