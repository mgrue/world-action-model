"""Looks (world v2 SPEC §3)."""

import colorsys
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from toycar import V1_LOOK, LookSpec, RenderParams, Track, TrackSpec, look_set, sample_look
from toycar.look import (
    BODY_HOLD,
    GRASS_HOLD,
    LOOK_PROBES,
    V1_COLOUR_PROBES,
    contrast_ok,
    delta_e,
    heldout_probe,
    lift_render_params,
    lit,
    look_contrast_ok,
    probe_look,
    v1_probe,
)

GOLDEN = [json.loads(line) for line in (Path(__file__).parent / "golden" / "look_specs.jsonl").open()]


def hue(rgb) -> float:
    return colorsys.rgb_to_hsv(*(c / 255 for c in rgb))[0] * 360


def in_wedge(h: float, wedge, eps: float = 1e-6) -> bool:
    return wedge[0] + eps < h < wedge[1] - eps


def test_golden_look_sets():
    """look_set reproduces the prototype's `record.look_specs`, including a colour Probe that
    redraws the rest of its Look (tests/golden/generate_look_specs.py)."""
    for g in GOLDEN:
        ours = look_set(g["look_seed"], Track(TrackSpec.from_json(g["track"])))
        assert set(ours) == set(g["looks"])
        assert ours["heldout"] == g["looks"]["heldout"]
        for name in ("train", *LOOK_PROBES):
            d = json.loads(json.dumps(ours[name].to_json()))
            assert d.pop("sampler") == "look-1"
            assert d == g["looks"][name], (g["look_seed"], name)
            assert ours[name].probe == (None if name == "train" else name)
    redrawn = [g for g in GOLDEN if g["looks"]["white_road"]["grass"] != g["looks"]["train"]["grass"]]
    assert redrawn, "the golden set must cover a colour Probe's redraw"


def test_json_round_trip():
    track = Track(TrackSpec.from_json(GOLDEN[0]["track"]))
    for look in [V1_LOOK, *(v for k, v in look_set(GOLDEN[0]["look_seed"], track).items() if k != "heldout")]:
        again = LookSpec.from_json(json.loads(json.dumps(look.to_json())))
        assert again == look and hash(again) == hash(look)


def test_contrast_rules_hold():
    for seed in range(1000):
        look = sample_look(seed)
        assert look_contrast_ok(look), seed
        g, r, b, n = (lit(c, look.brightness, look.wb) for c in (look.grass, look.road, look.body, look.nose))
        assert delta_e(g, r) >= 20 and min(delta_e(b, r), delta_e(b, g), delta_e(n, r), delta_e(n, g)) >= 25
        assert delta_e(n, b) >= 30


def test_training_ranges_avoid_held_out_wedges():
    tex = Counter()
    for seed in range(1000):
        look = sample_look(seed)
        assert not in_wedge(hue(look.grass), GRASS_HOLD) and not in_wedge(hue(look.body), BODY_HOLD), seed
        assert 0.8 <= look.brightness <= 1.2 and all(0.93 <= w <= 1.07 for w in look.wb)
        assert 0.9 <= look.car_len <= 1.1 and 0.9 <= look.car_wid <= 1.1 and 0.25 <= look.nose_frac <= 0.45
        assert look.nose_shape == "rect" and look.decor == () and look.probe is None and look.seed == seed
        tex[look.grass_tex] += 1
        tex[look.road_tex] += 1
    assert set(tex) == {"flat", "noise", "gradient", "fine"}  # no checker in training


def test_probes_change_their_knob():
    track = Track()
    for seed in range(40):
        base = sample_look(seed)
        assert in_wedge(hue(probe_look("cyan_car", base, track).body), BODY_HOLD, eps=-1e-9)
        magenta = probe_look("magenta_grass", base, track)
        assert in_wedge(hue(magenta.grass), GRASS_HOLD, eps=-1e-9) and magenta.grass_tex == "flat"
        for name in ("cyan_car", "magenta_grass", "white_road"):
            assert look_contrast_ok(probe_look(name, base, track))
        assert probe_look("dim", base, track).brightness == 0.6
        assert probe_look("bright", base, track).brightness == 1.4
        wedge = probe_look("wedge_nose", base, track)
        assert (wedge.nose_shape, wedge.nose_frac) == ("wedge", 0.45)
        checker = probe_look("checker_grass", base, track)
        assert (checker.grass_tex, checker.grass_tex_scale_m) == ("checker", 2.0)
        decor = probe_look("decor", base, track)
        assert 1 <= len(decor.decor) <= 4
        for x, y, r, c in decor.decor:
            assert track.distance_to_centerline(x, y) >= 2.8 + r + 0.3
            assert min(delta_e(c, base.body), delta_e(c, base.nose)) >= 25
    with pytest.raises(ValueError):
        probe_look("long_car", sample_look(0), track)


def test_heldout_uniform():
    counts = Counter(heldout_probe(seed) for seed in range(8000))
    assert set(counts) == set(LOOK_PROBES)
    chi2 = sum((counts[p] - 1000) ** 2 / 1000 for p in LOOK_PROBES)
    assert chi2 < 24.32  # χ²(7 dof) at p = 0.001


def test_lift_render_params():
    rp = RenderParams()
    assert lift_render_params(rp) == V1_LOOK
    assert V1_LOOK.sampler == "v1" and V1_LOOK.probe is None
    assert (V1_LOOK.grass_tex, V1_LOOK.road_tex, V1_LOOK.decor) == ("flat", "flat", ())
    assert (V1_LOOK.brightness, V1_LOOK.wb, V1_LOOK.grad_levels) == (1.0, (1.0, 1.0, 1.0), 0.0)
    assert (V1_LOOK.car_len, V1_LOOK.car_wid, V1_LOOK.nose_frac, V1_LOOK.nose_shape) == (1.0, 1.0, 0.35, "rect")
    for f in ("grass", "road", "kerb", "body", "nose"):
        assert getattr(V1_LOOK, f) == getattr(rp, f)
    assert LookSpec.from_json(V1_LOOK.to_json()) == V1_LOOK
    # v1 default colours lie inside the training rules: an in-distribution regression check
    assert contrast_ok(V1_LOOK.grass, V1_LOOK.road, V1_LOOK.body, V1_LOOK.nose)


def test_v1_colour_probes():
    base = sample_look(3)
    assert v1_probe("brown_grass", base).grass == (120, 100, 50)
    assert v1_probe("light_road", base).road == (140, 140, 145)
    assert v1_probe("blue_car", base).body == (40, 80, 220)
    assert v1_probe("no_kerb", base).kerb == base.road
    assert all(v1_probe(name, V1_LOOK).sampler == "v1" for name in V1_COLOUR_PROBES)
    with pytest.raises(ValueError):
        v1_probe("dim", base)


def test_sampler_deterministic():
    assert sample_look(123) == sample_look(123)
    assert sample_look(123) != sample_look(124)
    track = Track()
    a, b = look_set(5, track), look_set(5, track)
    assert a == b and isinstance(a["train"].grass[0], float) and np.isfinite(a["train"].grad_dir)
