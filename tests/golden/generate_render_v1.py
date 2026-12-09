"""Write tests/golden/render_v1.npz: v1 Frames from the pre-world-v2 renderer (world v2 SPEC §15).

World v2 rewrites `toycar.render`. For a v1 Look it must stay bit-identical to the renderer
this file was written with, so run it once, before the renderer changes, and commit the result:

    uv run python tests/golden/generate_render_v1.py

Do not regenerate it after the world v2 renderer lands: that would make the test vacuous.

Contents: 64 seeded States (16 in the Fork, 16 over the kerb, 16 at the frame edge, 16 anywhere
on the road) × 8 v1 RenderParams (the default, the 4 v1 colour Probes, 3 `sample_render_params`
draws), on the default Track.
"""

import math
from pathlib import Path

import numpy as np

from toycar import RenderParams, State, Track, render
from toycar.dataset import COLOUR_FIELDS, PROBES, sample_render_params

SEED = 20261209
WORLD_M = 40.0
COLOUR_PROBES = ("brown_grass", "light_road", "blue_car", "no_kerb")
JITTER_SEEDS = (0, 1, 2)


def _on_route(track: Track, rng, station: float, lateral: float, heading_noise: float) -> State:
    route = track.route(("outer", "inner")[rng.integers(2)])
    x, y, th = route.pose_at(station)
    if rng.integers(2):  # ccw: drive the other way
        th += math.pi
    x += -math.sin(th) * lateral
    y += math.cos(th) * lateral
    return State(x, y, th + heading_noise, 0.0)


def states(track: Track) -> list[State]:
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(16):  # in the Fork
        s = rng.uniform(track.fork_station_m, track.merge_station_m)
        out.append(_on_route(track, rng, s, rng.uniform(-0.5, 0.5), rng.uniform(-0.2, 0.2)))
    for _ in range(16):  # over the kerb: a far corner reaches 2.75–3.85 m from the centre line
        s = rng.uniform(0.0, track.length_m)
        lat = rng.uniform(1.5, 2.6) * (1 if rng.integers(2) else -1)
        out.append(_on_route(track, rng, s, lat, rng.uniform(-0.3, 0.3)))
    for _ in range(16):  # at the frame edge, partly outside it
        along, depth = rng.uniform(2.0, 38.0), rng.uniform(-1.5, 1.5)
        edge = rng.integers(4)
        x, y = [(depth, along), (WORLD_M - depth, along), (along, depth), (along, WORLD_M - depth)][edge]
        out.append(State(x, y, rng.uniform(-math.pi, math.pi), 0.0))
    for _ in range(16):  # anywhere on the road
        s = rng.uniform(0.0, track.length_m)
        out.append(_on_route(track, rng, s, rng.uniform(-2.0, 2.0), rng.uniform(-0.5, 0.5)))
    return out


def params() -> list[tuple[str, RenderParams]]:
    out = [("default", RenderParams())]
    out += [(p, PROBES[p].apply(RenderParams())) for p in COLOUR_PROBES]
    out += [(f"jitter{s}", sample_render_params(s)) for s in JITTER_SEEDS]
    return out


if __name__ == "__main__":
    track = Track.default()
    sts, ps = states(track), params()
    frames = np.stack([np.stack([render(s, track, rp) for s in sts]) for _, rp in ps])  # (P, S, 64, 64, 3)
    out = Path(__file__).with_name("render_v1.npz")
    np.savez_compressed(
        out,
        states=np.array([[s.x, s.y, s.theta, s.v] for s in sts], dtype=np.float64),
        params=np.array([[getattr(rp, f) for f in COLOUR_FIELDS] for _, rp in ps], dtype=np.uint8),
        param_names=np.array([n for n, _ in ps]),
        frames=frames,
    )
    print(f"wrote {out}: frames {frames.shape}, {out.stat().st_size / 1024:.0f} KiB")
