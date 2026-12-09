import dataclasses
import hashlib
import math

import numpy as np
import pytest
from conftest import pursuit_action

from toycar import V1_LOOK, CarEnv, StartSpec, State, Track, draw_track, recoverable, render, sample_look
from toycar.env import MAX_RESET_ATTEMPTS
from toycar.expert import Expert, ExpertParams, start_spec


def test_env_determinism():
    actions = np.random.default_rng(7).uniform(-1, 1, (500, 2))
    runs = []
    for _ in range(2):
        env = CarEnv(max_steps=10**6)
        s, _ = env.reset(123)
        seq = [(s, hashlib.sha256(env.render().tobytes()).hexdigest())]
        for a in actions:
            r = env.step(a)
            seq.append((r.state, hashlib.sha256(env.render().tobytes()).hexdigest()))
            if r.terminated:
                break
        runs.append(seq)
    assert runs[0] == runs[1]


def test_start_pose_validity():
    env = CarEnv()
    track = env.track
    for seed in range(10000):
        s, info = env.reset(seed)
        assert not track.is_crash(s)
        assert 0.0 <= s.v <= 6.0
        assert info.steps == 0 and info.progress_m == 0.0 and info.termination is None
    spec = StartSpec(direction="ccw", route="inner", station_m=10.0, lateral_m=0.0, heading_offset=0.0, speed=3.0)
    s, info = env.reset(5, spec)
    x, y, th = track.inner.pose_at(10.0)
    assert (s.x, s.y, s.v) == pytest.approx((x, y, 3.0))
    assert math.cos(s.theta - th) == pytest.approx(-1.0)
    assert info.direction == "ccw" and info.branch == "inner"
    # overriding speed doesn't change the sampled station
    s1, i1 = env.reset(42)
    s2, i2 = env.reset(42, StartSpec(speed=0.0))
    if not track.is_crash(State(s1.x, s1.y, s1.theta, 0.0)):
        assert (s1.x, s1.y, s1.theta) == (s2.x, s2.y, s2.theta) and s2.v == 0.0


def _drive(env, route, direction, distance):
    L = env.track.length_m
    info = None
    while True:
        r = env.step(pursuit_action(env, route, direction))
        assert not r.terminated, r.info
        info = r.info
        assert not info.wrong_way
        if info.progress_m >= distance * L:
            return info


@pytest.mark.parametrize("route,direction", [("outer", "cw"), ("inner", "ccw"), ("inner", "cw"), ("outer", "ccw")])
def test_progress_and_laps(route, direction):
    env = CarEnv(max_steps=10**6)
    env.reset(0, StartSpec(direction=direction, route=route, station_m=50.0, lateral_m=0.0,
                           heading_offset=0.0, speed=5.0))
    info = _drive(env, route, direction, 2.5)
    assert info.laps == 2
    assert info.last_branch == route
    assert info.direction == direction


def test_wrong_way():
    env = CarEnv(max_steps=10**6)
    env.reset(0, StartSpec(direction="cw", route="outer", station_m=50.0, lateral_m=0.0,
                           heading_offset=math.pi, speed=3.0))
    seen = False
    for _ in range(200):
        r = env.step(pursuit_action(env, "outer", "ccw", speed=3.0))
        assert not r.terminated
        if r.info.progress_m < -5.0:
            seen = r.info.wrong_way
            break
    assert seen


def test_wrong_way_fork_passage_sets_last_branch():
    # cw episode, car pointed ccw just past the Merge: it passes the inner branch the wrong way
    env = CarEnv(max_steps=10**6)
    _, info = env.reset(0, StartSpec(direction="cw", route="inner", station_m=30.0, lateral_m=0.0,
                                     heading_offset=math.pi, speed=5.0))
    assert info.branch is None and info.last_branch is None
    branches = set()
    for _ in range(150):
        r = env.step(pursuit_action(env, "inner", "ccw"))
        assert not r.terminated
        branches.add(r.info.branch)
        if r.info.station_m > 60.0:  # wrapped past the Fork
            break
    assert "inner" in branches and r.info.branch is None
    assert r.info.last_branch == "inner" and r.info.wrong_way


@pytest.mark.parametrize("route,direction", [("outer", "cw"), ("inner", "cw"), ("outer", "ccw"), ("inner", "ccw")])
def test_last_branch_robust_to_noise(route, direction):
    # steer noise makes the nearest-branch label flicker near the Fork/Merge; last_branch must not
    rng = np.random.default_rng(1)
    for seed in range(5):
        env = CarEnv(max_steps=10**6)
        _, info = env.reset(seed, StartSpec(direction=direction, route=route, station_m=50.0, lateral_m=0.0,
                                            heading_offset=0.0, speed=5.0))
        passages, phase = 0, rng.uniform(0, 6.3)
        for t in range(1400):
            steer, thr = pursuit_action(env, route, direction)
            prev = info.branch
            r = env.step((steer + 0.25 * math.sin(0.35 * t + phase), thr))
            assert not r.terminated
            info = r.info
            if prev is not None and info.branch is None:
                passages += 1
                assert info.last_branch == route, (seed, t)
                assert info.passages == passages, (seed, t)
        assert passages >= 5


def test_partial_passage_leaves_last_branch_unset(track):
    # start inside the fork section past its midpoint: the first exit is a partial passage
    env = CarEnv(max_steps=10**6)
    _, info = env.reset(0, StartSpec(direction="cw", route="outer", station_m=track.merge_station_m * 0.75,
                                     lateral_m=0.0, heading_offset=0.0, speed=4.0))
    assert info.branch == "outer"
    while info.branch is not None:
        info = env.step(pursuit_action(env, "outer", "cw")).info
    assert info.last_branch is None and info.passages == 0


def test_episode_end():
    env = CarEnv(max_steps=5)
    env.reset(0, StartSpec(speed=0.0))
    for k in range(1, 6):
        r = env.step((0.0, 0.0))
        assert r.truncated == (k == 5) and not r.terminated
    assert r.info.termination == "max_steps" and r.info.steps == 5
    with pytest.raises(RuntimeError):
        env.step((0.0, 0.0))

    env = CarEnv()
    env.reset(0, StartSpec(direction="cw", route="outer", station_m=60.0, lateral_m=0.0,
                           heading_offset=0.0, speed=10.0))
    for _ in range(200):
        r = env.step((1.0, 1.0))
        if r.terminated:
            break
    assert r.terminated and not r.truncated and r.info.termination == "crash"
    assert env.track.is_crash(r.state)
    with pytest.raises(RuntimeError):
        env.step((0.0, 0.0))


# -- Recoverable starts (world v2 SPEC §4.1) -------------------------------------------------------
def _draws(env, seed, spec, n):
    """The first n start draws of `seed`'s stream, each with its Crash flag."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        st, d = env._sample_start(rng, spec)
        out.append((st, d, env.track.is_crash(st)))
    return out


def _seed_with_crash_first(env, spec):
    for seed in range(10_000):
        if _draws(env, seed, spec, 1)[0][2]:
            return seed
    raise AssertionError("no seed whose first draw is a Crash")


@pytest.mark.parametrize("k", [0, 1, 3])
def test_accept_redraws_from_same_stream(k):
    env = CarEnv()
    spec = StartSpec()
    seed = _seed_with_crash_first(env, spec)  # Crash redraws and accept redraws mix in one stream
    seen = []

    def accept(state, direction):
        seen.append((state, direction))
        return len(seen) > k

    state, info = env.reset(seed, spec, accept=accept)
    kept = [(st, d) for st, d, crash in _draws(env, seed, spec, 50) if not crash]
    assert seen == kept[: k + 1]  # accept sees exactly the non-Crash draws, in stream order
    assert (state, info.direction) == kept[k]
    assert env.start_redraws == k  # Crash redraws not counted
    env.reset(seed, spec)
    assert env.start_redraws == 0


def test_accept_exhausted_raises():
    env = CarEnv()
    with pytest.raises(ValueError):
        env.reset(0, accept=lambda s, d: False)
    non_crash = sum(not crash for _, _, crash in _draws(env, 0, StartSpec(), MAX_RESET_ATTEMPTS))
    assert env.start_redraws == non_crash > 0  # MAX_RESET_ATTEMPTS bounds all draws, Crashes included


def test_v1_seeds_no_redraws():
    env = CarEnv()
    accept = recoverable(env.track)
    for seed in range(100):
        for instruction in ("outer", "inner", "any"):
            for direction in ("cw", "ccw"):
                spec = start_spec(instruction, direction)
                want = env.reset(seed, spec)
                got = env.reset(seed, spec, accept=accept)
                assert got == want and env.start_redraws == 0, (seed, instruction, direction)


# 1 m outside the outer Fork arc (R 4.875 m), heading out at 6 m/s: a hole in the v1 start box (prototype 05 §2)
UNRECOVERABLE = StartSpec(direction="cw", route="outer", station_m=2.75, lateral_m=1.0,
                          heading_offset=math.radians(10.0), speed=6.0)


def test_recoverable_rejects_a_start_the_expert_crashes_from(track):
    env = CarEnv(track, max_steps=45)
    accept = recoverable(track)
    state, info = env.reset(0, UNRECOVERABLE)
    assert not track.is_crash(state) and not accept(state, "cw") and not accept(state, "ccw")
    for branch in ("outer", "inner"):
        state, info = env.reset(0, UNRECOVERABLE)
        expert = Expert(track, branch, ExpertParams(burst_peak=0.0))
        expert.reset(0, state, info)
        for _ in range(45):
            r = env.step(expert.act(state, info).executed)
            state, info = r.state, r.info
            if r.terminated:
                break
        assert info.termination == "crash", branch
    with pytest.raises(ValueError):  # a fully fixed start redraws to itself
        env.reset(0, UNRECOVERABLE, accept=accept)
    on_line = dataclasses.replace(UNRECOVERABLE, lateral_m=0.0, heading_offset=0.0)
    env.reset(0, on_line, accept=accept)
    assert env.start_redraws == 0


def test_track_spec_and_look_switch():
    env = CarEnv()
    v1 = env.track
    spec = draw_track(0, 0)
    look = sample_look(3)
    state, _ = env.reset(5, track_spec=spec, look=look, accept=recoverable(Track.of(spec)))
    assert env.track is Track.of(spec) and env.track.spec == spec and env.look == look
    assert not env.track.is_crash(state)
    np.testing.assert_array_equal(env.render(), render(state, Track.of(spec), look))
    env.reset(6)  # None keeps the Track and the Look
    assert env.track is Track.of(spec) and env.look == look
    env.reset(6, track_spec=v1.spec, look=V1_LOOK)
    assert env.track.spec == v1.spec and env.look == V1_LOOK
    # a v1 RenderParams is accepted as the Look and renders as its lifted Look
    rp = CarEnv().render_params
    s, _ = env.reset(7, look=rp)
    np.testing.assert_array_equal(env.render(), render(s, env.track, V1_LOOK))
