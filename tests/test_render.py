import math
import time

import numpy as np

from toycar import V1_LOOK, RenderParams, State, Track, render
from toycar.track import KERB_M, ROAD_HALF_WIDTH_M


def _far_state():
    return State(-100.0, -100.0, 0.0, 0.0)  # off-frame: background only


def test_render(track):
    p = RenderParams()
    s = State(20.0, 27.5, 0.0, 0.0)
    f = render(s, track)
    assert f.shape == (64, 64, 3) and f.dtype == np.uint8 and f.flags.c_contiguous

    bg = render(_far_state(), track)
    # Island centre (20, 12.5) is grass
    assert tuple(bg[int(12.5 / 40 * 64), int(20 / 40 * 64)]) == p.grass

    # the car only changes pixels near the car
    changed = np.argwhere(np.any(f != bg, axis=2))
    assert len(changed) > 0
    cy, cx = (changed + 0.5).mean(axis=0) * 40 / 64
    assert math.hypot(cx - 20.0, cy - 27.5) < 0.7
    radius = 0.5 * math.hypot(4.4, 2.5) + 40 / 64 * 1.5
    for i, j in changed:
        assert math.hypot((j + 0.5) * 40 / 64 - 20.0, (i + 0.5) * 40 / 64 - 27.5) < radius

    # a 0.25 m move changes at least one pixel
    assert np.any(render(State(20.25, 27.5, 0.0, 0.0), track) != f)

    # nose and body readable at 64 px
    palette = np.array([p.grass, p.road, p.kerb, p.body, p.nose], dtype=float)
    nearest = np.argmin(((f[:, :, None, :].astype(float) - palette) ** 2).sum(-1), axis=2)
    assert (nearest == 4).sum() >= 6
    assert (nearest == 3).sum() >= 8
    # nose is ahead (+x) of the body
    assert np.argwhere(nearest == 4)[:, 1].mean() > np.argwhere(nearest == 3)[:, 1].mean()

    # pure and deterministic
    assert np.array_equal(render(s, track), f)


def test_render_speed(track):
    render(State(20.0, 27.5, 0.3, 0.0), track)
    n = 500
    t0 = time.perf_counter()
    for k in range(n):
        render(State(20.0 + k * 0.01, 27.5, 0.3, 0.0), track)
    assert (time.perf_counter() - t0) / n < 2e-3


def test_render_hires(track):
    f = render(State(20.0, 27.5, 0.0, 0.0), track, resolution=128)
    assert f.shape == (128, 128, 3)


def _reference_render(state, track, p, resolution):
    """Cache-free reference: colour every sub-pixel, then block-average (Step 1 SPEC §5 steps 1–4)."""
    from toycar import CAR_LENGTH, CAR_WIDTH
    from toycar.render import NOSE_FRACTION

    ss = p.supersample
    n = resolution * ss
    c = (np.arange(n, dtype=np.float64) + 0.5) * (40.0 / n)
    px, py = np.meshgrid(c, c)
    d = track.distance_grid(px, py)
    hw = ROAD_HALF_WIDTH_M
    sub = np.empty((n, n, 3), dtype=np.float64)
    sub[...] = p.grass
    sub[d < hw + KERB_M] = p.kerb
    sub[d < hw] = p.road
    fx, fy = math.cos(state.theta), math.sin(state.theta)
    fwd = (px - state.x) * fx + (py - state.y) * fy
    lat = (px - state.x) * -fy + (py - state.y) * fx
    car = (np.abs(fwd) < CAR_LENGTH / 2) & (np.abs(lat) < CAR_WIDTH / 2)
    sub[car] = p.body
    sub[car & (fwd > CAR_LENGTH / 2 - NOSE_FRACTION * CAR_LENGTH)] = p.nose
    avg = sub.reshape(resolution, ss, resolution, ss, 3).mean(axis=(1, 3), dtype=np.float64)
    return np.round(avg).astype(np.uint8)


def test_render_matches_reference_any_colours(track):
    """Recolourable background cache (Step 3 ticket 03) is bit-identical to a full redraw."""
    rng = np.random.default_rng(0)
    for k in range(60):
        cols = [tuple(int(v) for v in rng.integers(0, 256, 3)) for _ in range(5)]
        p = RenderParams(*cols, supersample=int(rng.choice([1, 2, 4])))
        res = int(rng.choice([32, 64, 96]))
        s = State(float(rng.uniform(-2, 42)), float(rng.uniform(-2, 42)), float(rng.uniform(-math.pi, math.pi)), 0.0)
        assert np.array_equal(render(s, track, p, res), _reference_render(s, track, p, res)), (k, p, res, s)


def test_render_speed_new_colours(track):
    """A frame with never-seen colours costs about as much as a cached one (no background redraw)."""
    render(State(20.0, 27.5, 0.3, 0.0), track)
    n = 300
    t0 = time.perf_counter()
    for k in range(n):
        render(State(20.0, 27.5, 0.3, 0.0), track, RenderParams(grass=(46, 110, k % 256), road=(k % 256, 70, 76)))
    assert (time.perf_counter() - t0) / n < 2e-3


def test_render_v1_golden(track):
    """World v2 SPEC §3.4: for v1 Looks the renderer stays bit-identical to the pre-v2 renderer.
    The golden file was written once with that renderer (tests/golden/generate_render_v1.py)."""
    from pathlib import Path

    from toycar.dataset import COLOUR_FIELDS

    g = np.load(Path(__file__).parent / "golden" / "render_v1.npz")
    states = [State(*row) for row in g["states"]]
    for name, colours, frames in zip(g["param_names"], g["params"], g["frames"], strict=True):
        rp = RenderParams(**{f: tuple(int(c) for c in colours[j]) for j, f in enumerate(COLOUR_FIELDS)})
        for k, s in enumerate(states):
            assert np.array_equal(render(s, track, rp), frames[k]), f"{name}, state {k}"


# -- world v2 Looks (SPEC §3.4) ---------------------------------------------------------------


def _golden_looks(k: int):
    import json
    from pathlib import Path

    from toycar import LookSpec, TrackSpec

    g = [json.loads(line) for line in (Path(__file__).parent / "golden" / "look_specs.jsonl").open()][k]
    track = Track(TrackSpec.from_json(g["track"]))
    looks = [LookSpec.from_json({**d, "sampler": "look-1"}) for name, d in g["looks"].items() if name != "heldout"]
    return track, looks


def _uncached_render(state, track, look, resolution):
    """Reference: the full uint8 sub-pixel background (general path, never the flat shortcut), the car
    over the whole grid, 4 × 4 block mean, lighting (SPEC §3.4 steps 1–5)."""
    from toycar import CAR_LENGTH, CAR_WIDTH
    from toycar.render import _subpixels

    ss, n = 4, resolution * 4
    sub = _subpixels(track.spec, look, n).astype(np.float64)
    c = (np.arange(n) + 0.5) * 40.0 / n
    px, py = np.meshgrid(c, c)
    length, width = CAR_LENGTH * look.car_len, CAR_WIDTH * look.car_wid
    fx, fy = math.cos(state.theta), math.sin(state.theta)
    fwd = (px - state.x) * fx + (py - state.y) * fy
    lat = -(px - state.x) * fy + (py - state.y) * fx
    car = (np.abs(fwd) < length / 2) & (np.abs(lat) < width / 2)
    nl = look.nose_frac * length
    nose = car & (fwd > length / 2 - nl)
    if look.nose_shape == "wedge":
        nose &= np.abs(lat) < (width / 2) * (length / 2 - fwd) / nl
        car &= (fwd < length / 2 - nl) | nose
    sub[car] = look.body
    sub[nose] = look.nose
    mean = sub.reshape(resolution, ss, resolution, ss, 3).mean(axis=(1, 3))
    u = (np.arange(resolution) + 0.5) / resolution - 0.5
    gu, gw = np.meshgrid(u, u)
    grad = look.grad_levels * 2 * (gu * math.cos(look.grad_dir) + gw * math.sin(look.grad_dir))
    out = mean * look.brightness * np.array(look.wb) + grad[..., None]
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def test_cached_equals_uncached():
    """Every Look kind (flat fast path, textures, Probes incl. wedge and decor) at 64 and 32 px."""
    rng = np.random.default_rng(7)
    for k in (0, 1, 2, 19):
        track, looks = _golden_looks(k)
        for look in looks:
            for res in (64, 32):
                for _ in range(3):
                    route = track.route(("outer", "inner")[rng.integers(2)])
                    x, y, th = route.pose_at(float(rng.uniform(0, track.length_m)))
                    s = State(x + rng.uniform(-2, 2), y + rng.uniform(-2, 2), th + rng.uniform(-3, 3), 0.0)
                    assert np.array_equal(render(s, track, look, res), _uncached_render(s, track, look, res)), (
                        k, look.probe, res, s)
        edge = State(39.5, 0.4, 0.7, 0.0)  # partly outside the frame
        assert np.array_equal(render(edge, track, looks[0]), _uncached_render(edge, track, looks[0], 64))


def test_background_uint8_definition():
    from toycar import background
    from toycar.render import _block_mean, _subpixels

    track, looks = _golden_looks(1)
    for look in looks + [V1_LOOK]:
        bg = background(track, look)
        assert bg.sub.dtype == np.uint8 and bg.sub.shape == (256, 256, 3) and not bg.sub.flags.writeable
        assert np.array_equal(bg.sub, _subpixels(track.spec, look, 256))  # flat shortcut = definition
        assert np.array_equal(bg.base, bg.light(_block_mean(bg.sub, 4)))
        assert np.array_equal(bg.base, render(_far_state(), track, look))
        assert background(track, look) is bg  # cached


def test_wedge_nose_drops_front_body_corners(track):
    from dataclasses import replace

    from toycar import CAR_LENGTH, CAR_WIDTH, background

    rect = replace(V1_LOOK, nose_frac=0.45)
    wedge = replace(rect, nose_shape="wedge")
    res, (x, y, th) = 256, track.outer.pose_at(60.0)  # 0.156 m pixels
    s = State(x, y, th, 0.0)
    bg = background(track, rect, res).base
    fx, fy, rx, ry = math.cos(th), math.sin(th), -math.sin(th), math.cos(th)

    def px(frame, fwd, lat):
        wx, wy = x + fwd * fx + lat * rx, y + fwd * fy + lat * ry
        i, j = int(wy / 40 * res), int(wx / 40 * res)
        return tuple(int(v) for v in frame[i, j]), tuple(int(v) for v in bg[i, j])

    fr, fw = render(s, track, rect, res), render(s, track, wedge, res)
    hl, hw = CAR_LENGTH / 2, CAR_WIDTH / 2
    for side in (1, -1):
        corner = (hl - 0.2, side * (hw - 0.2))
        assert px(fr, *corner)[0] == V1_LOOK.nose  # rect: the front corner is nose
        got, under = px(fw, *corner)
        assert got == under  # wedge: the corner is background
        assert px(fw, -hl + 0.3, side * (hw - 0.2))[0] == V1_LOOK.body  # rear corners stay body
    assert px(fw, hl - 0.8, 0.0)[0] == V1_LOOK.nose  # the wedge's middle is nose
    assert px(fw, 0.0, 0.0)[0] == V1_LOOK.body


def test_render_speed_cached_v2_look():
    """≥ 10,000 Frames/s on one core with a cached background (SPEC §14); best of 3."""
    track, looks = _golden_looks(3)
    look = looks[0]
    x, y, th = track.outer.pose_at(30.0)
    render(State(x, y, th, 0.0), track, look)
    best = math.inf
    for _ in range(3):
        n = 2000
        t0 = time.perf_counter()
        for k in range(n):
            render(State(x + k * 1e-4, y, th, 0.0), track, look)
        best = min(best, (time.perf_counter() - t0) / n)
    assert best < 1e-4, f"{1 / best:.0f} Frames/s"
