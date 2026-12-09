"""Looks: everything about how a Frame looks, drawn once per episode (world v2 SPEC §3).

A Look spec stores every drawn value, so readers never resample. Ported from the world v2
prototype `.scratch/world-v2/prototypes/04-appearance/looks.py`: the draw order is part of the
contract (golden test `tests/golden/look_specs.jsonl`).
"""

from __future__ import annotations

import colorsys
import math
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .track import Track

RGB = tuple[int, int, int]
RGBf = tuple[float, float, float]

SAMPLER_VERSION = "look-1"


@dataclass(frozen=True)
class RenderParams:
    """v1 colours (Step 1). Kept for v1 data and callers; `lift_render_params` makes it a Look."""

    grass: RGB = (46, 110, 52)
    road: RGB = (70, 70, 76)
    kerb: RGB = (200, 200, 200)
    body: RGB = (220, 40, 40)
    nose: RGB = (255, 235, 60)
    supersample: int = 4


@dataclass(frozen=True)
class LookSpec:
    """One episode's Look (world v2 SPEC §3.1). Hashable: part of the background cache key."""

    grass: RGBf
    road: RGBf
    kerb: RGBf
    body: RGBf
    nose: RGBf
    grass_tex: str = "flat"  # flat | noise | gradient | checker
    grass_tex_amp: float = 0.0  # levels (noise)
    grass_tex_scale_m: float = 4.0  # noise feature size / checker square
    grass2: RGBf | None = None  # second colour (gradient, checker)
    road_tex: str = "flat"  # flat | fine
    road_tex_amp: float = 0.0
    brightness: float = 1.0
    wb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    grad_levels: float = 0.0  # ± levels at the Frame edges
    grad_dir: float = 0.0  # rad
    car_len: float = 1.0  # drawn length / physical length
    car_wid: float = 1.0
    nose_frac: float = 0.35
    nose_shape: str = "rect"  # rect | wedge
    decor: tuple = ()  # ((x, y, r, RGBf), ...)
    probe: str | None = None  # Look Probe name, None for a training Look
    seed: int = 0  # Look seed; also seeds the texture noise
    sampler: str = SAMPLER_VERSION

    def to_json(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        for k in _COLOUR_FIELDS + ("wb",):
            d[k] = list(d[k])
        if d["grass2"] is not None:
            d["grass2"] = list(d["grass2"])
        d["decor"] = [[x, y, r, list(c)] for x, y, r, c in d["decor"]]
        return d

    @classmethod
    def from_json(cls, d: dict) -> LookSpec:
        d = dict(d)
        for k in _COLOUR_FIELDS + ("wb",):
            d[k] = tuple(float(v) for v in d[k])
        if d.get("grass2") is not None:
            d["grass2"] = tuple(float(v) for v in d["grass2"])
        d["decor"] = tuple((float(x), float(y), float(r), tuple(float(v) for v in c)) for x, y, r, c in d.get("decor", ()))
        return cls(**d)


_COLOUR_FIELDS = ("grass", "road", "kerb", "body", "nose")


def lift_render_params(rp: RenderParams) -> LookSpec:
    """The v1 Look: the five colours as given, flat textures, identity lighting, default car shape."""
    return LookSpec(*(tuple(float(c) for c in getattr(rp, k)) for k in _COLOUR_FIELDS), sampler="v1")


V1_LOOK = lift_render_params(RenderParams())


# -- colour helpers ----------------------------------------------------------------------------
def hsv(h: float, s: float, v: float) -> RGBf:
    """HSV (H in degrees, S and V in [0, 1]) → float RGB in [0, 255]."""
    return tuple(255.0 * c for c in colorsys.hsv_to_rgb((h % 360) / 360, s, v))


_M_XYZ = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
_D65 = np.array([0.95047, 1.0, 1.08883])


def lab(rgb) -> np.ndarray:
    """sRGB (0–255) → CIELAB, D65."""
    c = np.asarray(rgb, float) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = _M_XYZ @ c / _D65
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def delta_e(a, b) -> float:
    """ΔE76 between two sRGB colours."""
    return float(np.linalg.norm(lab(a) - lab(b)))


# -- contrast rules (§3.3) ---------------------------------------------------------------------
GRASS_HOLD = (270.0, 330.0)  # held-out grass hue wedge (magenta_grass)
BODY_HOLD = (165.0, 205.0)  # held-out body hue wedge (cyan_car)
DE_GRASS_ROAD = 20.0
DE_CAR = 25.0  # body and nose vs road and grass; also decor vs body and nose
DE_NOSE_BODY = 30.0


def lit(c, brightness: float, wb) -> RGBf:
    """A colour after the Look's global lighting (brightness × white balance; the gradient is ignored)."""
    return tuple(float(np.clip(v * brightness * w, 0, 255)) for v, w in zip(c, wb))


def contrast_ok(grass, road, body, nose, brightness: float = 1.0, wb=(1.0, 1.0, 1.0)) -> bool:
    """The contrast rules on the lit colours. The kerb is unconstrained."""
    g, r, b, n = (lit(c, brightness, wb) for c in (grass, road, body, nose))
    return (
        delta_e(g, r) >= DE_GRASS_ROAD
        and min(delta_e(b, r), delta_e(b, g)) >= DE_CAR
        and min(delta_e(n, r), delta_e(n, g)) >= DE_CAR
        and delta_e(n, b) >= DE_NOSE_BODY
    )


def look_contrast_ok(look: LookSpec) -> bool:
    return contrast_ok(look.grass, look.road, look.body, look.nose, look.brightness, look.wb)


# -- sampler look-1 (§3.2) ---------------------------------------------------------------------
def _hue_outside(rng: np.random.Generator, wedge: tuple[float, float]) -> float:
    lo, hi = wedge
    h = rng.uniform(0, 360 - (hi - lo))
    return h if h < lo else h + (hi - lo)


def sample_look(seed: int) -> LookSpec:
    """A training Look from its Look seed (stream [seed, 4]). Colours and the two lighting gains are
    redrawn together until the contrast rules hold; textures, gradient and car shape come after."""
    rng = np.random.default_rng([seed, 4])
    while True:
        grass = hsv(_hue_outside(rng, GRASS_HOLD), rng.uniform(0.15, 0.8), rng.uniform(0.2, 0.75))
        road = hsv(rng.uniform(0, 360), rng.uniform(0, 0.25), rng.uniform(0.12, 0.75))
        kerb = road if rng.random() < 0.15 else hsv(rng.uniform(0, 360), rng.uniform(0, 1), rng.uniform(0.3, 1))
        body = hsv(_hue_outside(rng, BODY_HOLD), rng.uniform(0.5, 1), rng.uniform(0.45, 1))
        nose = hsv(rng.uniform(0, 360), rng.uniform(0.3, 1), rng.uniform(0.3, 1))
        brightness, wb = rng.uniform(0.8, 1.2), tuple(rng.uniform(0.93, 1.07, 3))
        if contrast_ok(grass, road, body, nose, brightness, wb):
            break
    u = rng.random()
    grass_tex = "flat" if u < 0.5 else ("noise" if u < 0.85 else "gradient")
    grass2 = None
    if grass_tex == "gradient":
        h, s, v = colorsys.rgb_to_hsv(*(c / 255 for c in grass))
        grass2 = hsv(
            h * 360 + rng.uniform(-30, 30),
            np.clip(s + rng.uniform(-0.2, 0.2), 0.1, 0.9),
            np.clip(v + rng.uniform(-0.15, 0.15), 0.15, 0.8),
        )
    road_tex = "flat" if rng.random() < 0.7 else "fine"
    return LookSpec(
        grass, road, kerb, body, nose,
        grass_tex=grass_tex, grass_tex_amp=rng.uniform(4, 12), grass_tex_scale_m=rng.uniform(2, 6), grass2=grass2,
        road_tex=road_tex, road_tex_amp=rng.uniform(2, 6),
        brightness=brightness, wb=wb,
        grad_levels=rng.uniform(0, 15), grad_dir=rng.uniform(0, 2 * math.pi),
        car_len=rng.uniform(0.9, 1.1), car_wid=rng.uniform(0.9, 1.1), nose_frac=rng.uniform(0.25, 0.45),
        seed=seed,
    )  # fmt: skip


# -- held-out Look Probes (§3.5) ---------------------------------------------------------------
LOOK_PROBES = ("cyan_car", "magenta_grass", "white_road", "checker_grass", "dim", "bright", "wedge_nose", "decor")
COLOUR_PROBES = ("cyan_car", "magenta_grass", "white_road")
PROBE_REDRAW_EVERY = 50  # after this many contrast failures a colour Probe redraws the rest of the Look


def _decor(rng: np.random.Generator, look: LookSpec, track: Track) -> tuple:
    from .track import KERB_M, ROAD_HALF_WIDTH_M

    out: list = []
    while len(out) < rng.integers(1, 5):  # the target count is redrawn each pass, as in the prototype
        x, y, r = rng.uniform(2, 38), rng.uniform(2, 38), rng.uniform(1.0, 2.0)
        if track.distance_grid(np.array([x]), np.array([y]))[0] < ROAD_HALF_WIDTH_M + KERB_M + r + 0.3:
            continue
        c = hsv(rng.uniform(0, 360), rng.uniform(0.3, 1), rng.uniform(0.3, 1))
        if min(delta_e(c, look.body), delta_e(c, look.nose)) < DE_CAR:
            continue
        out.append((x, y, r, c))
    return tuple(out)


def probe_look(name: str, base: LookSpec, track: Track) -> LookSpec:
    """Apply one held-out Look Probe to an episode's training Look (fresh stream [base.seed, 77])."""
    rng = np.random.default_rng([base.seed, 77])
    if name in COLOUR_PROBES:
        def redraw(b: LookSpec) -> LookSpec:
            if name == "cyan_car":
                return replace(b, body=hsv(rng.uniform(*BODY_HOLD), rng.uniform(0.5, 1), rng.uniform(0.45, 1)))
            if name == "magenta_grass":
                grass = hsv(rng.uniform(*GRASS_HOLD), rng.uniform(0.15, 0.8), rng.uniform(0.2, 0.75))
                return replace(b, grass=grass, grass_tex="flat")
            return replace(b, road=hsv(rng.uniform(0, 360), rng.uniform(0, 0.1), rng.uniform(0.82, 0.95)))

        look = base
        for k in range(10_000):
            if k and k % PROBE_REDRAW_EVERY == 0:
                look = replace(sample_look(int(rng.integers(1 << 30))), seed=base.seed)
            out = redraw(look)
            if look_contrast_ok(out):
                return replace(out, probe=name)
        raise RuntimeError(f"Look Probe {name} found no readable Look for seed {base.seed}")
    if name == "checker_grass":
        h, s, v = colorsys.rgb_to_hsv(*(c / 255 for c in base.grass))
        out = replace(base, grass_tex="checker", grass_tex_scale_m=2.0, grass2=hsv(h * 360 + 20, s, min(0.8, v + 0.2)))
    elif name == "dim":
        out = replace(base, brightness=0.6)
    elif name == "bright":
        out = replace(base, brightness=1.4)
    elif name == "wedge_nose":
        out = replace(base, nose_shape="wedge", nose_frac=0.45)
    elif name == "decor":
        out = replace(base, decor=_decor(rng, base, track))
    else:
        raise ValueError(f"unknown Look Probe {name!r}")
    return replace(out, probe=name)


def heldout_probe(look_seed: int) -> str:
    """The held-out-Look set's Probe for this Look seed: uniform over the eight (stream [seed, 78])."""
    return LOOK_PROBES[int(np.random.default_rng([look_seed, 78]).integers(len(LOOK_PROBES)))]


def look_set(look_seed: int, track: Track) -> dict:
    """{"train": training Look, each of the 8 Probes: its Look, "heldout": the held-out Probe's name}."""
    train = sample_look(look_seed)
    out: dict = {"train": train}
    for name in LOOK_PROBES:
        out[name] = probe_look(name, train, track)
    out["heldout"] = heldout_probe(look_seed)
    return out


# -- v1 colour Probes (§3.6): read-time overrides on the train Look ----------------------------
V1_COLOUR_PROBES = ("brown_grass", "light_road", "blue_car", "no_kerb")


def v1_probe(name: str, look: LookSpec) -> LookSpec:
    """A v1 colour Probe as an override on a Look. In-distribution regression checks, not held out."""
    if name == "brown_grass":
        return replace(look, grass=(120.0, 100.0, 50.0))
    if name == "light_road":
        return replace(look, road=(140.0, 140.0, 145.0))
    if name == "blue_car":
        return replace(look, body=(40.0, 80.0, 220.0))
    if name == "no_kerb":
        return replace(look, kerb=look.road)
    raise ValueError(f"unknown v1 colour Probe {name!r}")
