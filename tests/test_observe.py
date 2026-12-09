import math

import numpy as np
import pytest

from toycar import (
    DT,
    OBS_OFFSETS,
    CarEnv,
    Observation,
    Observer,
    RenderParams,
    State,
    Track,
    draw_track,
    pre_history,
    recoverable,
    render,
    sample_look,
    speed_reading,
    step_state,
)
from toycar.expert import INSTRUCTIONS, Expert
from toycar.observe import HISTORY


# -- Pre-history (SPEC §5.2) ---------------------------------------------------------------

def test_pre_history_geometry():
    s0 = State(20.0, 12.0, math.radians(35.0), 6.0)
    for k in range(1, 7):
        p = pre_history(s0, k)
        assert (p.theta, p.v) == (s0.theta, s0.v)
        back = s0.v * DT * k
        assert math.hypot(s0.x - p.x, s0.y - p.y) == pytest.approx(back, abs=1e-12)
        # moved straight back along the heading
        assert math.atan2(s0.y - p.y, s0.x - p.x) == pytest.approx(s0.theta, abs=1e-12)
        # coasting forward (steer 0, throttle 0) from it reaches s0 again
        s = p
        for _ in range(k):
            s = step_state(s, (0.0, 0.0))
        assert (s.x, s.y, s.v) == pytest.approx((s0.x, s0.y, s0.v), abs=1e-12)
        assert s.theta == pytest.approx(s0.theta, abs=1e-12)


def test_pre_history_at_rest_and_bad_k():
    s0 = State(5.0, 7.0, -2.0, 0.0)
    assert pre_history(s0, 6) == s0
    with pytest.raises(ValueError):
        pre_history(s0, 0)


# -- Speed reading (SPEC §5.3) -------------------------------------------------------------

def test_speed_reading_bias_statistics():
    # the bias b: one per episode, U(0.97, 1.03); with ε removed by averaging over many Ticks
    ticks = np.arange(400)
    seeds = range(300)
    b = np.array([speed_reading(1.0, s, ticks).astype(np.float64).mean() for s in seeds])
    assert b.min() > 0.97 - 0.006 and b.max() < 1.03 + 0.006  # ± 3 σ of the 400-Tick mean of ε
    assert b.mean() == pytest.approx(1.0, abs=0.004)
    assert b.std() == pytest.approx(0.06 / math.sqrt(12), rel=0.15)
    # exact: the bias is the [seed, 7] stream, the same at every Tick
    for s in range(20):
        want = np.random.default_rng([s, 7]).uniform(0.97, 1.03)
        got = speed_reading(1.0, s, ticks).astype(np.float64)
        eps = np.array([np.random.default_rng([s, int(t), 8]).normal(0.0, 0.02) for t in ticks])
        np.testing.assert_allclose(got, want * (1 + eps), rtol=1e-7)


def test_speed_reading_noise_statistics():
    v = 7.0
    eps = []
    for s in range(50):
        r = speed_reading(v, s, np.arange(400)).astype(np.float64)
        b = np.random.default_rng([s, 7]).uniform(0.97, 1.03)
        eps.append(r / (v * b) - 1.0)
    eps = np.concatenate(eps)  # 20,000 draws
    assert eps.mean() == pytest.approx(0.0, abs=0.0005)
    assert eps.std() == pytest.approx(0.02, rel=0.03)
    # fresh every Tick: neighbouring Ticks are uncorrelated
    e = eps.reshape(50, 400)
    assert abs(np.corrcoef(e[:, :-1].ravel(), e[:, 1:].ravel())[0, 1]) < 0.03


def test_speed_reading_pure_and_shapes():
    r = speed_reading(5.0, 11, 3)
    assert isinstance(r, np.float32)
    assert r == speed_reading(5.0, 11, 3)  # pure: no hidden state
    assert r != speed_reading(5.0, 11, 4) and r != speed_reading(5.0, 12, 3)
    ticks = np.array([0, 3, 17, 299])
    vs = np.array([0.0, 2.5, 6.0, 10.0])
    arr = speed_reading(vs, 11, ticks)
    assert arr.dtype == np.float32 and arr.shape == (4,)
    np.testing.assert_array_equal(arr, [speed_reading(v, 11, int(t)) for v, t in zip(vs, ticks)])
    assert arr[0] == 0.0 and (arr >= 0).all()
    with pytest.raises(ValueError):
        speed_reading(5.0, 11, -1)


# -- Observer (SPEC §5.1) ------------------------------------------------------------------

def _episode(seed: int, n: int):
    """A v2 Track + Look and n + 1 States driven by the noisy Expert."""
    spec = draw_track(0, seed)
    track = Track.of(spec)
    look = sample_look(10_000_000 + seed)
    env = CarEnv(track, look)
    s, info = env.reset(seed, accept=recoverable(track))
    expert = Expert(track, "inner")
    expert.reset(seed, s, info)
    states = [s]
    for _ in range(n):
        r = env.step(expert.act(s, info).executed)
        s, info = r.state, r.info
        states.append(s)
    return track, look, info.direction, states


def test_observer_frames_speed_instruction():
    seed, n = 3, 20
    track, look, direction, states = _episode(seed, n)
    obs = Observer()
    obs.reset(track, look, states[0], direction, "inner", seed)

    def frame(t):
        s = states[t] if t >= 0 else pre_history(states[0], -t)
        return render(s, track, look)

    for t in range(n + 1):
        if t:
            obs.step(states[t])
        o = obs.observation()
        assert obs.tick == t and len(o) == 1
        assert o.frames.shape == (1, 3, 64, 64, 3) and o.frames.dtype == np.uint8
        for j, off in enumerate(OBS_OFFSETS):
            np.testing.assert_array_equal(o.frames[0, j], frame(t + off))
        assert o.speed.dtype == np.float32 and o.speed[0] == speed_reading(states[t].v, seed, t)
        assert o.instruction.dtype == np.int64 and o.instruction[0] == INSTRUCTIONS.index("inner")
    # the Pre-history Frames really differ when the car moves at Tick 0
    assert states[0].v > 0
    obs.reset(track, look, states[0], direction, "any", seed)
    f = obs.observation().frames[0]
    assert not np.array_equal(f[0], f[2]) and not np.array_equal(f[1], f[2])


def test_observer_reset_restarts_and_batches():
    track, look, direction, states = _episode(4, 8)
    a = Observer()
    a.reset(track, look, states[0], direction, "outer", 4)
    for s in states[1:]:
        a.step(s)
    a.reset(track, look, states[0], direction, "outer", 4)  # a second reset forgets the episode
    b = Observer()
    b.reset(track, look, states[0], direction, "outer", 4)
    oa, ob = a.observation(), b.observation()
    np.testing.assert_array_equal(oa.frames, ob.frames)
    assert a.tick == 0 and oa.speed == ob.speed
    batch = Observation.stack([oa, ob])
    assert batch.frames.shape == (2, 3, 64, 64, 3) and batch.speed.shape == (2,) and batch.instruction.shape == (2,)
    assert len(a._frames) == HISTORY


def test_observer_v1_render_params_and_errors(track):
    s0 = State(20.0, 5.0, 0.0, 5.0)
    rp = RenderParams()
    o = Observer()
    with pytest.raises(RuntimeError):
        o.observation()
    with pytest.raises(RuntimeError):
        o.step(s0)
    with pytest.raises(ValueError):
        o.reset(track, rp, s0, "cw", "left", 0)
    o.reset(track, rp, s0, "cw", "any", 0)
    np.testing.assert_array_equal(o.observation().frames[0, 2], render(s0, track, rp))
    np.testing.assert_array_equal(o.observation().frames[0, 0], render(pre_history(s0, 6), track, rp))


# -- parity with the dataset (SPEC §15, §16 check 3) ----------------------------------------

@pytest.mark.parametrize("look", ["train", "heldout"])
def test_observer_parity_with_windows(tiny_v2, look):
    """Replaying recorded episodes through an Observer reproduces `windows()` Observations bit for bit,
    including the Pre-history and the speed reading."""
    from toycar.dataset import DIRECTIONS, open_dataset

    es = open_dataset(tiny_v2, check=False).split("val")
    w = es.windows(horizon=1, future_frames=(), clean_future=False, look=look)  # every t in [0, T − 1]
    by_t = {(int(e), int(t)): i for i, (e, t) in enumerate(w.index)}
    checked = 0
    for e in range(len(es)):
        ep = es.episode(e)
        obs = Observer()
        states = [State(*map(float, r)) for r in ep.states]
        obs.reset(es.track(e), es.look(e, look), states[0], ep.direction, ep.instruction, ep.seed)
        for t in range(ep.length):
            if t:
                obs.step(states[t])
            o = obs.observation()
            item = w[by_t[(e, t)]]
            assert np.array_equal(o.frames[0], item["obs_frames"]), (e, t)
            assert o.speed[0] == item["speed_reading"] and o.speed.dtype == item["speed_reading"].dtype
            assert o.instruction[0] == item["instruction"]
            assert obs.direction == DIRECTIONS[int(item["direction"])]
            checked += 1
    assert checked == len(w) == len(es) * es.episode(0).length
