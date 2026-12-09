"""World v2 training samplers (SPEC §9, §15 `test_wam_data.py`)."""

import math

import numpy as np
import pytest

from toycar.dataset import open_dataset
from wam import carcheck as cc
from wam import data as D

OFFSETS = (-6, -3, 0)


@pytest.fixture(scope="module")
def train(tiny_v2):
    return open_dataset(tiny_v2, check=False).split("train")


def _samplers(es, look="train"):
    return {
        "frame": lambda: D.FrameSampler(es, seed=0, stream=0, look=look),
        "frame_displaced": lambda: D.FrameSampler(es, seed=0, stream=13, displace=True, look=look),
        "clip": lambda: D.ClipSampler(es, seed=0, stream=2, offsets=OFFSETS, look=look),
        "window": lambda: D.WindowSampler(es, seed=0, stream=1, look=look, horizon=8),
    }


@pytest.mark.parametrize("look", ["heldout", "dim", "brown_grass", "TRAIN"])
def test_every_sampler_asserts_train_look(train, look):
    for name, make in _samplers(train, look).items():
        with pytest.raises(ValueError, match="train Look only"):
            make()


def _equal(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    return np.array_equal(a, b)


@pytest.mark.parametrize("name", ["frame", "frame_displaced", "clip", "window"])
def test_state_reproduces_draws(train, name):
    make = _samplers(train)[name]
    s = make()
    first = s.sample(5)
    state = s.get_state()
    a = s.sample(7)
    s.set_state(state)
    assert _equal(s.sample(7), a)
    t = make()  # a fresh sampler with the same (seed, stream) draws the same
    assert _equal(t.sample(5), first)
    t.set_state(state)
    assert _equal(t.sample(7), a)


def test_streams_differ(train):
    a = D.FrameSampler(train, seed=0, stream=0).sample(16)
    b = D.FrameSampler(train, seed=0, stream=1).sample(16)
    c = D.FrameSampler(train, seed=1, stream=0).sample(16)
    key = lambda s: list(zip(s["episode"], s["tick"]))  # noqa: E731
    assert key(a) != key(b) and key(a) != key(c)


def test_renders_through_disk_cache(train, tiny_v2):
    D.FrameSampler(train, seed=0, stream=0)
    assert (tiny_v2 / "cache" / "bg_train_train.npy").exists()
    assert "train" in train._disk


def test_frame_sampler(train):
    s = D.FrameSampler(train, seed=3, stream=0).sample(600)
    assert s["frames"].shape == (600, 64, 64, 3) and s["frames"].dtype == np.uint8
    assert s["car_mask"].shape == (600, 64, 64) and s["car_mask"].dtype == bool
    assert s["episode"].dtype == np.int64 and s["tick"].dtype == np.int64
    T = int(train.arrays["length"][0])
    assert s["tick"].min() >= 0 and s["tick"].max() <= T
    assert set(s["episode"]) == set(range(len(train)))
    assert s["tick"].min() == 0 and s["tick"].max() == T  # 600 draws over 3 × 41 (episode, t)
    for j in (0, 1, 599):
        e, t = int(s["episode"][j]), int(s["tick"][j])
        assert np.array_equal(s["frames"][j], train.frames(e, [t])[0])
    assert "labels" not in s


def test_frame_sampler_displaced(train):
    s = D.FrameSampler(train, seed=0, stream=13, displace=True).sample(6)
    lab = s["labels"]
    assert set(lab) >= {"lateral_m", "rel_heading", "branch", "curvature_ahead", "x", "y", "theta"}
    for j in range(6):
        e, t = int(s["episode"][j]), int(s["tick"][j])
        assert np.array_equal(s["frames"][j], train.frames(e, [t], displace=True)[0])
        want = train.labels(e, [t], displace=True)
        assert all(lab[k][j] == want[k][0] for k in want)
        assert lab["x"][j] != train.arrays["states"][e, t, 0]  # the displaced pose, not the recorded one


def test_clip_sampler_shapes_and_alignment(train):
    s = D.ClipSampler(train, seed=0, stream=2, offsets=OFFSETS).sample(300)
    n, K = 300, len(OFFSETS)
    assert s["frames"].shape == (n, K, 64, 64, 3) and s["car_mask"].shape == (n, K, 64, 64)
    assert s["executed"].shape == (n, 6, 2) and s["speed_reading"].shape == (n, K)
    T = int(train.arrays["length"][0])
    assert s["tick"].min() >= 6 and s["tick"].max() <= T  # every t + offset in [0, T]
    assert s["tick"].min() == 6 and s["tick"].max() == T
    for j in (0, 7, 299):
        e, t = int(s["episode"][j]), int(s["tick"][j])
        ticks = [t + o for o in OFFSETS]
        assert np.array_equal(s["frames"][j], train.frames(e, ticks))
        assert np.array_equal(s["speed_reading"][j], train.speed_reading(e, ticks))
        assert np.array_equal(s["executed"][j], train.arrays["executed"][e, t - 6 : t])
        assert np.array_equal(s["car_mask"][j], cc.car_region(s["frames"][j], train.background(e).base[None]))


def test_idm_pair(train):
    stats = D.idm_stats(train, 6)
    steer = train.arrays["executed"][..., 0].astype(np.float64)
    T = steer.shape[1]
    brute = np.array([steer[e, t : t + 6].mean() for e in range(len(train)) for t in range(T - 5)])
    assert stats == pytest.approx((brute.mean(), brute.std()), abs=1e-12)

    s = D.ClipSampler(train, seed=0, stream=2, offsets=(0, 6)).sample(50)
    T = int(train.arrays["length"][0])
    assert s["tick"].min() >= 0 and s["tick"].max() <= T - 6
    y = D.idm_target(s["executed"], stats)
    assert y.shape == (50,) and y.dtype == np.float32
    for j in (0, 49):
        e, t = int(s["episode"][j]), int(s["tick"][j])
        want = (train.arrays["executed"][e, t : t + 6, 0].astype(np.float64).mean() - stats[0]) / stats[1]
        assert y[j] == pytest.approx(want, rel=1e-5)
    assert "executed" not in D.ClipSampler(train, seed=0, stream=2, offsets=(0, 6), actions=False).sample(2)
    with pytest.raises(ValueError):
        D.ClipSampler(train, seed=0, stream=2, offsets=())


def test_car_mask_on_lit_look(train):
    e = 0
    look = train.look(e)
    assert look.brightness != 1.0 and look.wb != (1.0, 1.0, 1.0)  # a lit Look, not v1's identity lighting
    base = train.background(e).base
    s = D.FrameSampler(train, seed=5, stream=0).sample(40)
    reach_px = 0.5 * math.hypot(4.4 * look.car_len, 2.5 * look.car_wid) * cc.PX + 1.5
    for j in np.nonzero(s["episode"] == e)[0]:
        t = int(s["tick"][j])
        frame, mask = s["frames"][j], s["car_mask"][j]
        assert np.array_equal(mask, cc.car_region(frame, base))
        x, y = train.arrays["states"][e, t, :2]
        cx, cy = x * cc.PX, y * cc.PX
        assert mask[int(cy), int(cx)]  # the car centre
        rows, cols = np.nonzero(mask)
        assert np.hypot(cols + 0.5 - cx, rows + 0.5 - cy).max() <= reach_px + 1.5  # nothing but the car (+1 px growth)
        assert 15 <= mask.sum() <= 150
        assert np.array_equal(frame[~mask], base[~mask])


def test_window_sampler(train):
    s = D.WindowSampler(train, seed=0, stream=1, horizon=8)
    N = len(s.windows)
    assert np.array_equal(s.indices(N), np.random.default_rng([0, 1]).permutation(N))  # Step 5–8 behaviour
    assert s.passes == 0
    s.indices(1)
    assert s.passes == 1
    b = s.sample(3)
    assert b["obs_frames"].shape == (3, 3, 64, 64, 3) and b["future_frames"].shape == (3, 8, 64, 64, 3)
    assert b["actions"].shape == (3, 8, 2) and b["labels"]["lateral_m"].shape == (3,)
    assert "state" not in b and b["state_raw"].shape == (3, 4)


def test_v1_data_needs_no_disk_cache(tiny_data):
    es = open_dataset(tiny_data, check=False).split("train")
    s = D.FrameSampler(es, seed=0, stream=0).sample(4)
    assert s["frames"].shape == (4, 64, 64, 3) and s["car_mask"].any(axis=(1, 2)).all()
    assert not (tiny_data / "cache").exists()
