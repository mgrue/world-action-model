import json

import numpy as np

from toycar import CarEnv, StartSpec, Track, draw_track, sample_look
from toycar import replay
from toycar.look import V1_LOOK, LookSpec
from toycar.observe import OBS_OFFSETS, Observer
from toycar.replay import Recording


def _record(tmp_path, n=120, track=None, look=None):
    start = StartSpec(direction="cw", route="outer", speed=0.0)
    env = CarEnv(track=track, look=look, max_steps=10**9)
    s, _ = env.reset(11, start)
    rec = Recording(11, start, env.look, env.track.spec)
    rec.add(s, env.render())
    rng = np.random.default_rng(3)
    for _ in range(n):
        a = (float(rng.uniform(-0.3, 0.3)), float(rng.uniform(0.0, 1.0)))
        r = env.step(a)
        rec.add(r.state, env.render(), a)
        if r.terminated:
            break
    return rec.save(tmp_path, "crash" if r.terminated else "quit")


def test_replay_roundtrip(tmp_path):
    path = _record(tmp_path)
    assert path.name == "drive_11.npz"
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        assert z["actions"].dtype == np.float64 and z["actions"].shape[1] == 2
        assert z["states"].shape == (len(z["actions"]) + 1, 4)
        assert z["frame_sha256"].shape == (len(z["states"]),)
    assert set(meta) == {"format_version", "seed", "start", "look", "track_spec", "toycar_version", "termination"}
    assert meta["format_version"] == 2 and LookSpec.from_json(meta["look"]) == V1_LOOK  # v1 RenderParams, lifted
    assert replay.main([str(path)]) == 0


def test_replay_random_track_and_look(tmp_path):
    spec, look = draw_track(9_900_000_000, 3), sample_look(5)
    path = _record(tmp_path, n=60, track=Track.of(spec), look=look)
    meta, *_ = replay.load(path)
    assert LookSpec.from_json(meta["look"]) == look and meta["track_spec"] == spec.to_json()
    assert replay.verify(path) == (True, "PASS")


def test_replay_observations(tmp_path):
    look = sample_look(9)
    path = _record(tmp_path, n=12, look=look)
    meta, actions, states, _ = replay.load(path)
    env, start, _ = replay.env_from_meta(meta)
    s, info = env.reset(meta["seed"], start)
    ref = Observer()
    ref.reset(env.track, look, s, info.direction, "any", meta["seed"])
    seen = 0
    for k, (frame, obs) in enumerate(replay.observations(path)):
        if k:
            r = env.step(actions[k - 1])
            ref.step(r.state)
        assert np.array_equal(frame, env.render())
        o = ref.observation()
        assert obs.frames.shape == (1, len(OBS_OFFSETS), 64, 64, 3)
        assert np.array_equal(obs.frames, o.frames) and obs.speed[0] == o.speed[0]
        seen += 1
    assert seen == len(states)


def test_replay_detects_tampering(tmp_path):
    path = _record(tmp_path)
    with np.load(path) as z:
        data = {k: z[k] for k in z.files}
    data["actions"] = data["actions"].copy()
    data["actions"][10, 0] += 1e-6
    np.savez_compressed(path, **data)
    ok, msg = replay.verify(path)
    assert not ok and msg.startswith("FAIL at tick 11")


def test_export_png(tmp_path):
    path = _record(tmp_path, n=5)
    n = replay.export_png(path, tmp_path / "png")
    assert n == 6 and (tmp_path / "png" / "frame_00005.png").exists()


def test_replay_pre_v2_recording(tmp_path):
    """Format-1 recordings store `render_params` (and, before world v2, `track_params`); they still replay."""
    import dataclasses

    from toycar import RenderParams, TrackParams

    path = _record(tmp_path)
    with np.load(path) as z:
        data = {k: z[k] for k in z.files}
    meta = json.loads(str(data["meta"]))
    del meta["format_version"], meta["look"]
    meta["render_params"] = dataclasses.asdict(RenderParams())
    data["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **data)
    assert replay.verify(path)[0]
    del meta["track_spec"]
    meta["track_params"] = dataclasses.asdict(TrackParams())
    data["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **data)
    assert replay.verify(path)[0]


def test_keyboard_driver_track_and_look_seed(tmp_path):
    import os

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from toycar import dataset as D
    from toycar import drive

    assert drive.KEYBOARD_TRACK_BLOCK == D.KEYBOARD_TRACK_BLOCK
    spec, look = draw_track(drive.KEYBOARD_TRACK_BLOCK, 2), sample_look(2)
    d = drive.Driver(5, StartSpec(speed=0.0), str(tmp_path), spec, look)
    assert d.env.track.spec == spec and d.env.look == look
    import collections

    keys = collections.defaultdict(bool)  # no key held
    for _ in range(10):
        if d.tick(keys):
            break
    d.end_episode("quit")
    path = tmp_path / "drive_5.npz"
    meta, *_ = replay.load(path)
    assert meta["track_spec"] == spec.to_json() and LookSpec.from_json(meta["look"]) == look
    assert replay.verify(path) == (True, "PASS")
