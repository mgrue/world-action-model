"""DAgger (`wam.dagger`): labels are the clean Expert law, DAgger Windows show exactly what the driving WAM saw,
and training mixes them in at the set share, fine-tuning from a Run's weights."""

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from toycar.dataset import DIRECTIONS, open_dataset  # noqa: E402
from toycar.expert import recoverable  # noqa: E402
from toycar.observe import Observation  # noqa: E402
from toycar.render import render  # noqa: E402
from toycar.state import State  # noqa: E402
from toycar.track import Track  # noqa: E402
from wam import dagger as D  # noqa: E402
from wam import train as T  # noqa: E402
from wam.closedloop import episode_spec  # noqa: E402
from wam.drive import run_episodes  # noqa: E402

TINY = {"d": 64, "depth": 2}
SMOKE = {"batch": 4, "log_every": 5, "val_every": 10, "resume_every": 10, "val_windows": 16, "eval_windows": 16,
         "periodic_every": 10**9}


class Weaver:
    """A Learned test Driver that weaves (so it drifts off the line and crashes), logging each Observation."""

    name = "weaver"
    privileged = False
    needs_frames = True

    def reset(self, specs, envs, states, infos, observers=None):
        self.seen = {}

    def act(self, rows, tick, obs, privileged):
        for r, j in enumerate(rows):
            self.seen[(j, tick)] = (obs.frames[r].copy(), float(obs.speed[r]), int(obs.instruction[r]))
        steer = 0.6 * math.sin(tick / 7.0)
        return np.array([[steer + 0.1 * j, 0.6] for j in rows])


class PoseWeaver(Weaver):
    """A privileged test Driver: steers against the true lateral offset it gets from the States (like a WAM with
    the Pose State Token), plus a weave."""

    name = "pose-weaver"
    privileged = True

    def reset(self, specs, envs, states, infos, observers=None):
        super().reset(specs, envs, states, infos, observers)
        self.tracks = [e.track for e in envs]
        self.dirs = [i.direction for i in infos]

    def act(self, rows, tick, obs, privileged):
        from toycar.track import relative_labels

        super().act(rows, tick, obs, privileged)
        out = []
        for r, j in enumerate(rows):
            s = privileged[0][r]
            lat = relative_labels(self.tracks[j], s.x, s.y, s.theta, self.dirs[j]).lateral_m
            self.seen[(j, tick, "lat")] = lat
            out.append([-0.8 * lat + 0.5 * math.sin(tick / 5.0), 0.6])
        return np.array(out)


@pytest.fixture(scope="module")
def round1(tmp_path_factory):
    specs = [D.rollout_spec(1, k) for k in range(6)]
    drv = Weaver()
    recs = run_episodes(drv, specs, max_steps=60)
    labels = D.label(recs, workers=2)
    out = tmp_path_factory.mktemp("dagger") / "round-1"
    m = D.write_round(out, 1, recs, labels, {"policy": "weaver"})
    return out, recs, labels, drv.seen, m


def test_clean_chunk_reproduces_recorded_labels(tiny_v2):
    es = open_dataset(tiny_v2, check=False).split("train")
    a = es.arrays
    n = 0
    for e in range(len(es)):
        for t in range(0, int(a["length"][e]) - 16, 5):
            pb = int(a["planned_branch"][e, t])
            if a["perturbed"][e, t:t + 16].any() or (a["planned_branch"][e, t:t + 16] != pb).any():
                continue
            acts, sts, crashed = D.clean_chunk(es.track(e), State(*map(float, a["states"][e, t])), D.BRANCHES[pb],
                                               DIRECTIONS[a["direction"][e]], 16)
            assert not crashed
            assert np.array_equal(acts.astype(np.float32), a["clean"][e, t:t + 16])
            assert np.array_equal(sts, a["states"][e, t + 1:t + 17])
            n += 1
    assert n > 3


def test_rollout_specs_are_fresh():
    s = D.rollout_spec(1, 7)
    assert s == D.rollout_spec(1, 7) and s.world == "v2" and s.condition == "none"
    assert (s.instruction, s.direction) == ("outer", "ccw")  # COMBINATIONS[7 % 6]
    seeds = {D.rollout_spec(r, k).seed for r in (1, 2) for k in (0, 999)}
    assert len(seeds) == 4 and all(5_000_000 < x < 6_000_000 for x in seeds)
    gate = episode_spec("gate", 0)
    assert s.track_spec != gate.track_spec and s.seed != gate.seed
    with pytest.raises(ValueError):
        D.rollout_spec(D.MAX_ROUND + 1, 0)


def test_labels_keep_only_recoverable(round1):
    out, recs, labels, _, m = round1
    assert m["windows"] == sum(len(lb["t"]) for lb in labels) > 0
    assert m["crashes"] > 0 and m["kept_ticks"] < m["visited_ticks"]  # the weaving crashes: its tail is dropped
    for r, lb in zip(recs, labels):
        track = Track.of(r.spec.track_spec)
        ok = recoverable(track)
        for i, t in enumerate(lb["t"]):
            s = State(float(r.x[t]), float(r.y[t]), float(r.theta[t]), float(r.v[t]))
            assert ok(s, r.spec.direction)
            acts, sts, crashed = D.clean_chunk(track, s, D.BRANCHES[lb["branch"][i]], r.spec.direction)
            assert not crashed and np.array_equal(acts.astype(np.float32), lb["actions"][i])
            assert lb["branch"][i] == r.expert_branch[t]
        # a State just before a Crash may stay: the driver's action crashed, the Expert would have recovered


def test_windows_show_what_the_driver_saw(round1):
    out, recs, labels, seen, _ = round1
    w = D.DaggerWindows([out], workers=2)
    assert len(w) == sum(len(lb["t"]) for lb in labels)
    for i in np.linspace(0, len(w) - 1, 25).astype(int):
        it = w[i]
        e, t = int(it["episode"]), int(it["t"])
        frames, speed, instr = seen[(e, t)]
        assert np.array_equal(it["obs_frames"], frames)  # Pre-history and the WAM's own trajectory
        assert it["speed_reading"] == np.float32(speed) and it["instruction"] == instr
        sp = recs[e].spec
        track = Track.of(sp.track_spec)
        k = int(np.searchsorted(labels[e]["t"], t))
        fut = labels[e]["future"][k]
        for j in (0, 7, 15):
            assert np.array_equal(it["future_frames"][j], render(State(*map(float, fut[j])), track, sp.look, 64))
        assert np.array_equal(it["actions"], labels[e]["actions"][k])


def test_store_and_sampler(round1):
    out, recs, labels, _, m = round1
    assert json.loads((out / "manifest.json").read_text())["round"] == 1
    lines = [json.loads(x) for x in open(out / "episodes.jsonl")]
    assert [x["kept"] for x in lines] == [len(lb["t"]) for lb in labels]
    s = D.DaggerSampler(10, seed=3)
    a = s.indices(7)
    st = s.get_state()
    b = s.indices(9)
    s2 = D.DaggerSampler(10, seed=3)
    s2.set_state(st)
    assert np.array_equal(s2.indices(9), b) and sorted(np.concatenate([a, b[:3]]).tolist()) == list(range(10))


def test_fine_tune_with_dagger(round1, tiny_v2, tiny_root, tmp_path):
    out = round1[0]
    base = T.train({**SMOKE, "steps": 4, "seed": 0, "data": str(tiny_v2), "model": TINY}, tmp_path / "base",
                   device="cpu", root=tiny_root)
    cfg = {**SMOKE, "steps": 6, "seed": 1, "data": str(tiny_v2), "init": str(base), "dagger": [str(out)],
           "dagger_frac": 0.25, "warmup": 2}
    run = T.train(cfg, tmp_path / "ft", device="cpu", root=tiny_root, _stop_at=4)
    txt = (run / "stdout.txt").read_text()
    assert "fine-tuning from" in txt and "1 of 4 per batch" in txt
    c = json.loads((run / "config.json").read_text())
    assert c["model"] == json.loads((base / "config.json").read_text())["model"] and c["dagger_frac"] == 0.25
    assert "init_checkpoint_sha256" in c["provenance"] and len(c["provenance"]["dagger_manifest_sha256"]) == 1
    assert "dagger_sampler" in torch.load(run / "resume.pt", weights_only=True)
    assert T.train({}, run, resume=True, device="cpu", root=tiny_root) == run  # resume keeps the DAgger sampler
    with pytest.raises(ValueError, match="disagree"):
        T.train({**cfg, "model": {"d": 32}}, tmp_path / "bad", device="cpu", root=tiny_root)


def test_observation_stack_shapes():  # the test Driver's log has the Observer's layout
    o = Observation(np.zeros((1, 3, 64, 64, 3), np.uint8), np.zeros(1, np.float32), np.zeros(1, np.int64))
    assert len(Observation.stack([o, o])) == 2


def test_parallel_rollouts_match_run_episodes():
    specs = [D.rollout_spec(2, k) for k in range(7)]  # 7 over 3 workers: uneven shards
    a = run_episodes(Weaver(), specs, max_steps=50)
    drv = Weaver()
    b = D.parallel_rollouts(drv, specs, workers=3, max_steps=50)
    assert len(a) == len(b) == 7
    for ra, rb in zip(a, b):
        assert ra.spec == rb.spec and ra.steps == rb.steps and ra.crash_tick == rb.crash_tick
        for k in ("x", "y", "theta", "v", "action_exec", "expert_steer", "expert_branch", "lateral_m"):
            assert np.array_equal(getattr(ra, k), getattr(rb, k)), k
    ref = Weaver()  # the parallel driver saw the same Observations as an in-process one
    run_episodes(ref, specs, max_steps=50)
    assert ref.seen.keys() == drv.seen.keys()
    assert all(np.array_equal(ref.seen[k][0], drv.seen[k][0]) and ref.seen[k][1:] == drv.seen[k][1:] for k in ref.seen)


def test_parallel_rollouts_privileged_driver():
    """A privileged driver gets the true States in the workers' run as in run_episodes (the Pose State Token)."""
    specs = [D.rollout_spec(3, k) for k in range(5)]
    ref = PoseWeaver()
    a = run_episodes(ref, specs, max_steps=40)
    drv = PoseWeaver()
    b = D.parallel_rollouts(drv, specs, workers=2, max_steps=40)
    for ra, rb in zip(a, b):
        assert ra.steps == rb.steps and ra.crash_tick == rb.crash_tick
        for k in ("x", "y", "theta", "v", "action_exec", "expert_branch"):
            assert np.array_equal(getattr(ra, k), getattr(rb, k)), k
    lat = {k: v for k, v in ref.seen.items() if len(k) == 3}
    assert lat and all(drv.seen[k] == v for k, v in lat.items())


def test_pose_token_from_scratch_with_dagger_then_collect(round1, tiny_v2, tiny_root, tmp_path):
    """The planned Pose State Token path: train from scratch on the data plus DAgger Windows, then a DAgger round
    driven by that privileged WAM in rollout workers."""
    run = T.train({**SMOKE, "steps": 4, "seed": 0, "data": str(tiny_v2), "model": {**TINY, "pose_token": True},
                   "dagger": [str(round1[0])], "dagger_frac": 0.25}, tmp_path / "pose", device="cpu", root=tiny_root)
    assert json.loads((run / "config.json").read_text())["model"]["pose_token"] is True
    m = D.collect(run, 4, 6, tmp_path / "round-4", device="cpu", workers=2, root=tiny_root, max_steps=30,
                  rollout_workers=2)
    assert m["pose_token"] is True and m["episodes"] == 6
