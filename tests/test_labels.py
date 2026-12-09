"""Track-relative labels (world v2 SPEC §6)."""

import math
import time

import numpy as np
import pytest

from toycar import Track, draw_track, relative_labels, relative_labels_batch, wrap

DIRECTIONS = ("cw", "ccw")


def travel_pose(route, s: float, direction: str) -> tuple[float, float, float]:
    """Centre-line point at Station s and the heading of travel there."""
    x, y, th = route.pose_at(s)
    return x, y, th if direction == "cw" else wrap(th + math.pi)


def right_of(phi: float) -> tuple[float, float]:
    """Right-hand normal of the heading φ (the screen convention of Route.project)."""
    return -math.sin(phi), math.cos(phi)


@pytest.fixture(scope="module")
def tracks():
    return [Track()] + [Track(draw_track(0, k)) for k in range(4)]


def test_signs_on_straight_and_arc(track):
    # v1 tail: [arc R 7.5 +π, line 18, arc R 7.5 +π] after the Fork section
    line0 = track.merge_station_m + 7.5 * math.pi
    arc_mid = track.merge_station_m + 7.5 * math.pi / 2
    for direction in DIRECTIONS:
        sgn = 1.0 if direction == "cw" else -1.0
        # straight: all 11 samples ahead stay on the 18 m line
        s = line0 + 2.0 if direction == "cw" else line0 + 16.0
        x, y, phi = travel_pose(track.outer, s, direction)
        rx, ry = right_of(phi)
        lab = relative_labels(track, x + 1.5 * rx, y + 1.5 * ry, phi + 0.2, direction)
        assert lab.lateral_m == pytest.approx(1.5, abs=1e-9)
        assert lab.rel_heading == pytest.approx(0.2, abs=1e-12)
        assert lab.curvature_ahead == 0.0
        assert lab.branch == -1
        # arc: a +π (clockwise) arc turns right travelling cw, left travelling ccw
        x, y, phi = travel_pose(track.outer, arc_mid, direction)
        rx, ry = right_of(phi)
        lab = relative_labels(track, x - 0.8 * rx, y - 0.8 * ry, phi - 0.3, direction)
        assert lab.lateral_m == pytest.approx(-0.8, abs=1e-9)
        assert lab.rel_heading == pytest.approx(-0.3, abs=1e-12)
        assert lab.curvature_ahead == pytest.approx(sgn / 7.5, abs=1e-12)


def test_signs_on_generated_tracks(tracks):
    """Lateral + right of travel; curvature + where the travel heading turns clockwise (right)."""
    rng = np.random.default_rng(1)
    for track in tracks:
        for direction in DIRECTIONS:
            m = track.merge_station_m
            # stay off the ends of the Fork section, where a 2 m offset can be nearer the other Branch
            stations = np.r_[rng.uniform(0.3 * m, 0.7 * m, 15), rng.uniform(m, track.length_m, 25)]
            for s in stations:
                route = track.route("outer" if rng.random() < 0.5 else "inner")
                x, y, phi = travel_pose(route, s, direction)
                d = rng.uniform(-2.0, 2.0)
                rx, ry = right_of(phi)
                lab = relative_labels(track, x + d * rx, y + d * ry, phi, direction)
                assert lab.lateral_m == pytest.approx(d, abs=1e-6)
                assert lab.rel_heading == pytest.approx(0.0, abs=1e-6)
                # the curvature at the projection is the turn rate of the travel heading
                sgn = 1.0 if direction == "cw" else -1.0
                nearest = track.route(track.nearest(x + d * rx, y + d * ry)[0])
                ds = 1e-4
                _, _, phi1 = travel_pose(nearest, lab.station_m + sgn * ds, direction)
                _, _, phi0 = travel_pose(nearest, lab.station_m, direction)
                k_travel = wrap(phi1 - phi0) / ds
                assert sgn * nearest.curvature_at(lab.station_m) == pytest.approx(k_travel, abs=1e-6)


def test_lateral_is_centerline_distance(tracks):
    rng = np.random.default_rng(2)
    for track in tracks:
        for x, y in rng.uniform(0.0, 40.0, (200, 2)):
            dist = track.distance_to_centerline(x, y)
            for direction in DIRECTIONS:
                assert abs(relative_labels(track, x, y, 0.0, direction).lateral_m) == pytest.approx(dist, abs=1e-12)


def test_heading_wraps_and_turned_round(track):
    x, y, th = track.outer.pose_at(60.0)
    assert relative_labels(track, x, y, th, "cw").rel_heading == pytest.approx(0.0, abs=1e-12)
    # travel is the Direction, not the nose: a turned-round car shows ±π, wrapped into (−π, π]
    assert abs(relative_labels(track, x, y, th, "ccw").rel_heading) == pytest.approx(math.pi, abs=1e-12)
    rng = np.random.default_rng(3)
    for theta in rng.uniform(-10.0, 10.0, 100):
        r = relative_labels(track, x, y, theta, "ccw").rel_heading
        assert -math.pi < r <= math.pi
        assert wrap(r - (theta - th - math.pi)) == pytest.approx(0.0, abs=1e-9)


def test_branch_in_and_out_of_fork(tracks):
    for track in tracks:
        m, length = track.merge_station_m, track.length_m
        for name, bid in (("outer", 0), ("inner", 1)):
            route = track.route(name)
            for s, want in ((0.3, bid), (m / 2, bid), (m - 0.3, bid), (m + 0.3, -1), ((m + length) / 2, -1),
                            (length - 0.3, -1)):
                x, y, th = route.pose_at(s)
                for direction in DIRECTIONS:
                    lab = relative_labels(track, x, y, th, direction)
                    assert lab.branch == want, (name, s, direction)
                    assert lab.station_m == pytest.approx(s, abs=1e-9)


def test_shared_tail_ties_go_to_outer(tracks):
    """Off the Fork section the two Routes are one road: the choice must not be a float coin flip."""
    rng = np.random.default_rng(4)
    for track in tracks:
        m, length = track.merge_station_m, track.length_m
        for s in rng.uniform(m + 0.5, length - 0.5, 50):
            x, y, th = track.inner.pose_at(s)
            d = rng.uniform(-2.0, 2.0)
            px, py = x - d * math.sin(th), y + d * math.cos(th)
            assert track.nearest(px, py)[0] == "outer"
        # within 10 m before the Fork (cw) curvature ahead reads the outer Branch
        x, y, th = track.outer.pose_at(length - 5.0)
        lab = relative_labels(track, x, y, th, "cw")
        ks = [track.outer.curvature_at(length - 5.0 + d) for d in range(11)]
        assert lab.curvature_ahead == pytest.approx(math.fsum(ks) / 11, abs=1e-12)


def test_batch_matches_scalar(tracks):
    rng = np.random.default_rng(5)
    track = tracks[1]
    states = np.c_[rng.uniform(5.0, 35.0, (64, 2)), rng.uniform(-math.pi, math.pi, 64), rng.uniform(0, 10, 64)]
    for direction in DIRECTIONS:
        out = relative_labels_batch(track, states, direction)
        assert set(out) == {"lateral_m", "rel_heading", "branch", "curvature_ahead", "station_m"}
        assert out["branch"].dtype == np.int8 and out["lateral_m"].dtype == np.float64
        for i, (x, y, th, _) in enumerate(states):
            lab = relative_labels(track, x, y, th, direction)
            assert (out["lateral_m"][i], out["rel_heading"][i], out["branch"][i], out["curvature_ahead"][i],
                    out["station_m"][i]) == (lab.lateral_m, lab.rel_heading, lab.branch, lab.curvature_ahead,
                                              lab.station_m)
    assert relative_labels_batch(track, np.zeros((0, 4)), "cw")["lateral_m"].shape == (0,)
    with pytest.raises(ValueError):
        relative_labels_batch(track, np.zeros(4), "cw")
    with pytest.raises(ValueError):
        relative_labels(track, 20.0, 20.0, 0.0, "left")


def test_labels_speed(tracks):
    rng = np.random.default_rng(6)
    track = tracks[2]
    states = np.c_[rng.uniform(5.0, 35.0, (2000, 2)), rng.uniform(-math.pi, math.pi, 2000)]
    t0 = time.perf_counter()
    relative_labels_batch(track, states, "cw")
    assert (time.perf_counter() - t0) / len(states) < 1e-4  # ≤ 0.1 ms per pose (SPEC §14)
