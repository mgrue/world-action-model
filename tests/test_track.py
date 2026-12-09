import math

import numpy as np
import pytest

from toycar import CAR_LENGTH, State, Track, TrackParams


def test_track_geometry(track):
    assert math.isclose(track.length_m, 88.0560, abs_tol=1e-4)
    assert track.outer.length_m == pytest.approx(track.inner.length_m, abs=1e-9)
    assert track.merge_station_m == pytest.approx(22.9321, abs=1e-4)
    assert track.fork_station_m == 0.0

    for route in (track.outer, track.inner):
        x0, y0, th0 = route.pose_at(0.0)
        x1, y1, th1 = route.pose_at(route.length_m)
        assert (x0, y0, th0) == pytest.approx((11.0, 12.5, 0.0), abs=1e-12)
        assert (x1, y1) == pytest.approx((x0, y0), abs=1e-9)
        for s in np.linspace(0.0, route.length_m, 997, endpoint=False):
            x, y, _ = route.pose_at(s)
            p = route.project(x, y)
            assert p.station_m == pytest.approx(s, abs=1e-9)
            assert p.lateral_m == pytest.approx(0.0, abs=1e-9)
            assert p.distance_m == pytest.approx(0.0, abs=1e-9)

        # lateral sign: + is right of the cw tangent
        x, y, th = route.pose_at(50.0)
        p = route.project(x - 1.5 * math.sin(th), y + 1.5 * math.cos(th))
        assert p.lateral_m == pytest.approx(1.5) and p.distance_m == pytest.approx(1.5)

    rho = 4.875
    m = track.merge_station_m
    q = m / 4
    assert track.outer.curvature_at(q / 2) == pytest.approx(-1 / rho)
    assert track.outer.curvature_at(m / 2) == pytest.approx(1 / rho)
    assert track.outer.curvature_at(m - q / 2) == pytest.approx(-1 / rho)
    assert track.inner.curvature_at(q / 2) == pytest.approx(1 / rho)
    assert track.inner.curvature_at(m / 2) == pytest.approx(-1 / rho)
    end = 7.5 * math.pi
    for route in (track.outer, track.inner):
        assert route.curvature_at(m + end / 2) == pytest.approx(1 / 7.5)
        assert route.curvature_at(m + end + 9.0) == 0.0
        assert route.curvature_at(m + end + 18.0 + end / 2) == pytest.approx(1 / 7.5)
        assert route.pose_at(m + end + 9.0)[1] == pytest.approx(27.5)

    assert track.outer.pose_at(m / 2)[:2] == pytest.approx((20.0, 6.5))
    assert track.inner.pose_at(m / 2)[:2] == pytest.approx((20.0, 18.5))

    with pytest.raises(ValueError):
        Track(TrackParams(bulge_m=12.0))
    with pytest.raises(ValueError):
        Track(TrackParams(fork_length_m=16.0))


def test_locate(track):
    s, b = track.locate(20.0, 6.5)
    assert b == "outer" and s == pytest.approx(track.merge_station_m / 2)
    s, b = track.locate(20.0, 18.5)
    assert b == "inner" and s == pytest.approx(track.merge_station_m / 2)
    s, b = track.locate(20.0, 27.5)
    assert b is None
    assert track.distance_to_centerline(20.0, 6.5) == pytest.approx(0.0, abs=1e-12)


def test_crash_predicate(track):
    for route in (track.outer, track.inner):
        for s in np.linspace(0, track.length_m, 400, endpoint=False):
            x, y, th = route.pose_at(s)
            assert not track.is_crash(State(x, y, th, 0.0)), (route.name, s)
    # bottom straight, heading π (cw); right normal points to −y... use explicit offsets both ways
    assert track.is_crash(State(20.0, 27.5 + 1.6, math.pi, 0.0))
    assert track.is_crash(State(20.0, 27.5 - 1.6, math.pi, 0.0))
    assert not track.is_crash(State(20.0, 27.5 + 1.5, math.pi, 0.0))
    assert track.is_crash(State(20.0, 12.5, 0.0, 0.0))  # Island centre
    assert CAR_LENGTH == 4.4


# -- world v2: Track specs and the generator ff-1 (world v2 SPEC §2) ---------------------------
import json  # noqa: E402
from pathlib import Path  # noqa: E402

from toycar import track as T  # noqa: E402
from toycar.track import (  # noqa: E402
    KEEP_CONVEX,
    V1_TRACK,
    WIDE_FORK,
    TrackReject,
    TrackSpec,
    check_spec,
    draw_track,
    generate,
    is_convex,
    thinned,
)

GOLDEN_FF = [TrackSpec.from_json(json.loads(line))
             for line in (Path(__file__).parent / "golden" / "track_specs_ff.jsonl").read_text().splitlines()]


def _geometry(spec: TrackSpec) -> list[float]:
    return [*spec.start, spec.chord_m, spec.bulge_m, *(v for p in spec.tail for v in p[1:])]


def test_v1_track_spec():
    """Track(V1_TRACK) is today's Track; the literals were captured from the pre-world-v2 Track."""
    t = Track(V1_TRACK)
    assert Track.default().spec == V1_TRACK and Track(TrackParams()).spec == TrackParams().spec()
    assert V1_TRACK.name == "v1" and V1_TRACK.generator == "named" and V1_TRACK.seed is None
    assert t.length_m == 88.05599134220202 and t.merge_station_m == 22.932101538355134
    assert t.outer.pose_at(5.0) == (15.168353001512568, 10.152935571722736, -1.0256410256410255)
    assert t.inner.pose_at(17.3) == (24.53977837613754, 15.407247966325606, -1.155302879662591)
    assert t.outer.pose_at(40.0) == (34.71245858598199, 24.859816550389596, 2.275719794885982)
    assert t.inner.pose_at(77.7) == (3.6349646688650665, 18.58357683895874, -1.3807988456269378)
    assert WIDE_FORK.name == "wide_fork" and WIDE_FORK.bulge_m == 7.0 and Track(WIDE_FORK).length_m > t.length_m
    with pytest.raises(ValueError):
        TrackParams(road_half_width_m=3.0).spec()


def test_spec_json_roundtrip():
    for spec in [V1_TRACK, WIDE_FORK, *GOLDEN_FF[:10]]:
        back = TrackSpec.from_json(json.loads(json.dumps(spec.to_json())))
        assert back == spec and hash(back) == hash(spec)
        a, b = Track(spec), Track(back)
        for s in np.linspace(0.0, a.length_m, 37):
            for r in ("outer", "inner"):
                assert a.route(r).pose_at(s) == pytest.approx(b.route(r).pose_at(s), abs=1e-9)


def test_ff1_golden():
    """generate reproduces the prototype's specs (ff-0.1 → ff-1), and none of them is thinned."""
    for g in GOLDEN_FF:
        s = generate(g.seed)
        assert s.generator == "ff-1" and s.name is None and s.seed == g.seed
        assert [p[0] for p in s.tail] == [p[0] for p in g.tail]
        assert _geometry(s) == pytest.approx(_geometry(g), abs=1e-9)
        assert not thinned(s)
        if is_convex(s):
            assert np.random.default_rng([s.seed, 99]).random() < KEEP_CONVEX


def test_draw_track_thinning():
    """draw_track walks seeds in order and thins convex Tracks: it lands on the prototype's next seed,
    skipping the convex Tracks the prototype thinned (21 of them before the 10th golden seed)."""
    prev, skipped = -1, 0
    for g in GOLDEN_FF[:10]:
        assert draw_track(prev + 1, 0).seed == g.seed
        for s in range(prev + 1, g.seed):
            try:
                skipped += thinned(generate(s))
            except TrackReject:
                pass
        prev = g.seed
    assert skipped == 21
    assert draw_track(0, 1).seed >= T.TRACK_STRIDE  # slot k starts at block + k·TRACK_STRIDE


def test_draw_track_stride(monkeypatch):
    def reject(seed):
        raise TrackReject("defl")

    monkeypatch.setattr(T, "TRACK_STRIDE", 5)
    monkeypatch.setattr(T, "generate", reject)
    with pytest.raises(RuntimeError):
        draw_track(0, 0)


def _stadium(chord=18.0, bulge=6.0, radius=7.5, center=(20.0, 20.0)) -> TrackSpec:
    cx, cy = center
    tail = (("arc", radius, math.pi), ("line", chord), ("arc", radius, math.pi))
    return TrackSpec("named", None, None, (cx - chord / 2, cy - radius, 0.0), chord, bulge, tail)


def test_checks_reject_bad_specs():
    check_spec(_stadium())  # the v1 stadium passes every check
    for spec, reason in [
        (_stadium(bulge=5.0), "island"),  # 2·5 − 5.6 = 4.4 < 5.4
        (_stadium(radius=16.0), "length"),  # ≈ 141.5 m
        (_stadium(center=(18.0, 20.0)), "bounds"),  # left end reaches x = 1.5
        (_stadium(radius=5.0), "clearance"),  # inner apex 4 m from the bottom straight
    ]:
        with pytest.raises(TrackReject, match=f"^{reason}$"):
            check_spec(spec)
    reasons = set()
    for seed in range(600):
        try:
            generate(seed)
        except TrackReject as e:
            reasons.add(str(e))
    assert {"defl", "fillet", "too_big"} <= reasons


def test_generated_track():
    """The Track API carries over to generated Tracks: Fork at Station 0, Branches, Crash rule."""
    for spec in GOLDEN_FF[:5]:
        t = Track(spec)
        alpha, rho = T.fork_geometry(spec.chord_m, spec.bulge_m)
        assert t.merge_station_m == 4.0 * rho * alpha and t.fork_station_m == 0.0
        assert t.outer.length_m == pytest.approx(t.inner.length_m, abs=1e-9)
        mid = t.merge_station_m / 2
        for branch in ("outer", "inner"):
            x, y, th = t.route(branch).pose_at(mid)
            assert t.locate(x, y) == (pytest.approx(mid, abs=1e-9), branch)
            assert not t.is_crash(State(x, y, th, 0.0))
        x, y, th = t.outer.pose_at(mid)  # 3 m outside the outer apex: off the road
        assert t.is_crash(State(x + 3.0 * math.sin(th), y - 3.0 * math.cos(th), th, 0.0))
        # the outer Branch bulges outward: left of cw travel, so the Island is right of it
        x, y, th = t.outer.pose_at(mid)
        xi, yi, _ = t.inner.pose_at(mid)
        assert (xi - x) * -math.sin(th) + (yi - y) * math.cos(th) > 0


def test_generator_speed():
    import time

    t0 = time.perf_counter()
    prev = -1
    for _ in range(5):
        prev = draw_track(prev + 1, 0).seed
    assert (time.perf_counter() - t0) / 5 < 0.15
