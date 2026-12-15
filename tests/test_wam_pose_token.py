"""The Pose State Token switch (`ModelConfig.pose_token`, CONTEXT.md): a privileged diagnostic Token holding the
car's Track-relative pose. Off it changes nothing; on it adds one Token, trains, runs only as a privileged
Driver, and is never promoted."""

import json
import math
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from toycar import State  # noqa: E402
from toycar.observe import Observation  # noqa: E402
from toycar.track import relative_labels  # noqa: E402
from wam import closedloop as CL  # noqa: E402
from wam import drive as D  # noqa: E402
from wam import encoder as Enc  # noqa: E402
from wam import flow as Fl  # noqa: E402
from wam import legacy as L  # noqa: E402
from wam import model as M  # noqa: E402
from wam import policy as P  # noqa: E402
from wam import train as T  # noqa: E402

TINY = {"d": 64, "depth": 2}
SMOKE = {"batch": 4, "log_every": 5, "val_every": 10, "resume_every": 10, "val_windows": 16, "eval_windows": 16,
         "periodic_every": 10**9}
OLD_KEYS = {"d", "depth", "mlp_ratio", "latent_channels", "objective", "video_stream", "video_loss_weight",
            "action_loss_weight", "t_shift", "horizon", "future_stride", "p_uncond", "action_mean", "action_std"}


def randomised(cfg, seed=0):
    torch.manual_seed(seed)
    m = M.WAM(cfg)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.1)
    return m.eval()


def model_inputs(cfg, B=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    fut = torch.randn(B, cfg.n_future, 16, 8, 8, generator=g) if cfg.video_stream else None
    speed = 10 * torch.rand(B, generator=g)
    cond = torch.cat([speed[:, None], torch.randn(B, M.POSE_DIM, generator=g)], 1) if cfg.pose_token else speed
    return (torch.randn(B, 3, 16, 8, 8, generator=g), cond, torch.tensor([0, 3])[:B], fut,
            torch.randn(B, cfg.horizon, 2, generator=g), torch.rand(B, generator=g))


def observation(B=2, seed=0):
    rng = np.random.default_rng(seed)
    return Observation(rng.integers(0, 256, (B, 3, 64, 64, 3), dtype=np.uint8),
                       rng.uniform(0, 10, B).astype(np.float32), np.array([0, 2][:B] + [1] * max(0, B - 2)))


def pose_policy(tiny_root, **kw):
    torch.manual_seed(0)
    return P.Policy(randomised(M.ModelConfig(**TINY, pose_token=True, **kw)),
                    Enc.load("vae-v1", device="cpu", root=tiny_root))


# -- the network ------------------------------------------------------------------------------
def test_switch_off_unchanged():
    """Off: the config dict, layout and parameters are those of the network before the switch existed."""
    cfg = M.ModelConfig()
    assert not cfg.pose_token and cfg.cond_shape == ()
    assert set(cfg.to_dict()) == OLD_KEYS  # config.json and cards are unchanged
    assert M.ModelConfig.from_dict(cfg.to_dict()) == cfg
    assert cfg.n_tokens == 194 and "pose" not in cfg.stream_lengths
    m = M.WAM(M.ModelConfig(**TINY))
    assert not hasattr(m, "pose_in") and "pose" not in m.mods
    a, b = M.build(M.ModelConfig(**TINY), seed=4), M.build(M.ModelConfig(**TINY, pose_token=False), seed=4)
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    with pytest.raises(ValueError, match="speed"):  # the pose is refused without the switch
        a(*model_inputs(M.ModelConfig(**TINY, pose_token=True))[:2], *model_inputs(a.cfg)[2:])


def test_layout():
    cfg = M.ModelConfig(pose_token=True)
    assert cfg.n_tokens == 195 and cfg.cond_shape == (1 + M.POSE_DIM,)
    assert list(cfg.stream_lengths.items()) == [("obs", 48), ("sensor", 1), ("pose", 1), ("instr", 1), ("fut", 128),
                                                ("act", 16)]
    ids = M.position_ids(cfg)
    assert ids.shape == (195, 3)
    assert ids[48:51].tolist() == [[0, 0, 0]] * 3  # sensor, pose, Instruction
    assert torch.equal(ids[51:], M.position_ids(M.ModelConfig())[50:])  # the noised tail is unchanged
    assert cfg.to_dict()["pose_token"] is True and M.ModelConfig.from_dict(cfg.to_dict()) == cfg
    assert M.ModelConfig(video_stream=False, pose_token=True).n_tokens == 67
    with pytest.raises(ValueError, match="pose_token"):
        M.ModelConfig(pose_token="yes")
    with pytest.raises(ValueError, match="legacy"):
        L.LegacyWAM(M.ModelConfig(**TINY, pose_token=True))


def test_pose_features():
    f = M.pose_features([2.5, -1.25], [0.0, math.pi / 2], [10.0, 0.0])
    assert f.dtype == np.float32 and f.shape == (2, 4)
    np.testing.assert_allclose(f, [[1, 1, 0, 1], [-0.5, 0, 1, 0]], atol=1e-7)


def test_forward():
    cfg = M.ModelConfig(**TINY, pose_token=True)
    m = randomised(cfg)
    x = model_inputs(cfg)
    v_z, v_a = m(*x)
    assert v_z.shape == (2, 8, 16, 8, 8) and v_a.shape == (2, 16, 2)
    for col in (0, 1, 3, 4):  # the Speed reading and every pose feature reach the actions
        cond = x[1].clone()
        cond[:, col] += 0.5
        assert not torch.allclose(m(x[0], cond, *x[2:])[1], v_a), col
    with pytest.raises(ValueError, match="pose"):
        m(x[0], x[1][:, 0], *x[2:])  # the Speed reading alone
    with pytest.raises(ValueError, match="pose"):
        m(x[0], x[1][:, :4], *x[2:])
    noff = sum(p.numel() for p in M.WAM(M.ModelConfig(**TINY)).parameters())
    non = sum(p.numel() for p in M.WAM(cfg).parameters())
    assert non - noff == (M.POSE_DIM + 1) * 64 + 64 * 3 * 64  # pose_in and its adaLN modulation
    # flow samples through it unchanged (guidance doubles the batch along dim 0)
    _, a = Fl.sample(m, cfg, x[0], x[1], x[2], n_steps=2, cfg_action=2.0, generator=torch.Generator().manual_seed(0))
    assert a.shape == (2, 16, 2)


# -- the Policy and the Driver ----------------------------------------------------------------
def test_policy_act(tiny_root):
    pol = pose_policy(tiny_root)
    assert pol.privileged and not pol.legacy and pol.label == P.POSE_LABEL == "privileged (Pose State Token)"
    obs = observation()
    pose = M.pose_features([0.3, -1.0], [0.1, -0.2], [4.0, 6.0])
    r = pol.act(obs, pose=pose, n_samples=3, seed=7)
    assert r.actions.shape == (2, 3, 16, 2)
    assert np.array_equal(r.actions, pol.act(obs, pose=pose, n_samples=3, seed=7).actions)
    assert not np.array_equal(r.actions, pol.act(obs, pose=pose + 0.5, n_samples=3, seed=7).actions)
    with pytest.raises(ValueError, match="Learned Driver"):
        pol.act(obs, seed=7)  # never without the pose
    with pytest.raises(ValueError, match="pose"):
        pol.act(obs, pose=pose[:, :3], seed=7)
    plain = P.Policy(randomised(M.ModelConfig(**TINY)), pol.encoder)
    assert not plain.privileged and plain.label == "learned"
    with pytest.raises(ValueError, match="without the Pose State Token"):
        plain.act(obs, pose=pose, seed=7)


def test_driver_privileged(tiny_root):
    """The Driver is privileged, computes the pose of the true States like Dataset v2's labels, and refuses to
    run as a Learned Driver."""
    pol = pose_policy(tiny_root)
    drv = D.PolicyDriver(pol, D.Scheme(n_samples=2, n_steps=2))
    assert drv.privileged and drv.pose
    specs = [CL.episode_spec("dev", k) for k in (0, 3)]
    envs, states, infos, obs = [], [], [], []
    from toycar.observe import Observer

    for sp in specs:
        env, s, i = D.reset_env(sp)
        ob = Observer(env.resolution)
        ob.reset(env.track, env.look, s, i.direction, sp.instruction, sp.seed)
        envs.append(env), states.append(s), infos.append(i), obs.append(ob.observation())
    stacked = Observation.stack(obs)
    with pytest.raises(ValueError, match="privileged"):
        drv.reset([sp.public() for sp in specs], None, None, None)
    drv.reset(specs, envs, states, infos)
    with pytest.raises(ValueError, match="privileged"):
        drv.act([0, 1], 0, stacked, None)
    got = drv._pose([0, 1], states)
    for j, (env, s, i) in enumerate(zip(envs, states, infos)):
        lab = relative_labels(env.track, s.x, s.y, s.theta, i.direction)
        np.testing.assert_allclose(got[j], M.pose_features(lab.lateral_m, lab.rel_heading, s.v), atol=1e-6)
    a = drv.act([0, 1], 0, stacked, (states, infos))
    assert a.shape == (2, 2)
    moved = [State(s.x, s.y, s.theta + 0.3, s.v) for s in states]
    assert not np.allclose(drv._pose([0, 1], moved), got)


# -- a Run, its closed loop and promotion -----------------------------------------------------
@pytest.fixture(scope="module")
def pose_run(tiny_data, tiny_root, tmp_path_factory):
    cfg = {**SMOKE, "steps": 4, "seed": 0, "data": str(tiny_data), "model": {**TINY, "pose_token": True},
           "name": "pose"}
    return T.train(cfg, tmp_path_factory.mktemp("runs"), device="cpu", root=tiny_root)


def test_batch_pose(tiny_data, tiny_root):
    """Training reads the pose from the Window's Track-relative labels and true speed; off, the batch is the
    Speed reading alone."""
    from toycar.dataset import open_dataset

    es = open_dataset(tiny_data, check=False).split("train")
    w = es.windows(horizon=16, future_frames=())
    assert "pose" not in T.render_batch(w, [0, 5])  # off: no State in a batch
    raw = T.render_batch(w, [0, 5], pose=True)
    for j, i in enumerate((0, 5)):
        it = w[i]
        want = M.pose_features(it["labels"]["lateral_m"], it["labels"]["rel_heading"], it["state_raw"][3])
        np.testing.assert_array_equal(raw["pose"][j], want)
    enc, cpu = Enc.load("vae-v1", device="cpu", root=tiny_root), torch.device("cpu")
    off = T.to_batch(raw, enc, M.ModelConfig(**TINY, video_stream=False), cpu)
    on = T.to_batch(raw, enc, M.ModelConfig(**TINY, video_stream=False, pose_token=True), cpu)
    assert off["speed"].shape == (2,) and on["speed"].shape == (2, 1 + M.POSE_DIM)
    assert torch.equal(on["speed"][:, 0], off["speed"]) and torch.equal(on["speed"][:, 1:], torch.from_numpy(raw["pose"]))


def test_train_and_promote(pose_run, tiny_root, tmp_path):
    m = json.loads((pose_run / "metrics.json").read_text())
    assert m["tokens"] == 195
    cfg = json.loads((pose_run / "config.json").read_text())
    assert cfg["model"]["pose_token"] is True
    pol = P.load(pose_run, "cpu", root=tiny_root)
    assert pol.privileged and pol.label == P.POSE_LABEL and hasattr(pol.model, "pose_in")
    root = tmp_path / "ck"
    root.mkdir()
    shutil.copytree(tiny_root / "vae-v1", root / "vae-v1")
    with pytest.raises(ValueError, match="never promoted"):
        P.promote(pose_run, "pose", force=True, root=root)
    assert not (root / "pose").exists()


def test_closed_loop_label(pose_run, tiny_root, tiny_data, tmp_path):
    seen = []
    orig = D.PolicyDriver.act

    def spy(self, rows, tick, obs, privileged):
        seen.append(privileged is not None)
        return orig(self, rows, tick, obs, privileged)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(D.PolicyDriver, "act", spy)
        code = CL.main(["eval", str(pose_run), "--episodes", "6", "--device", "cpu", "--root", str(tiny_root),
                        "--runs", str(tmp_path), "--data", str(tiny_data), "--max-steps", "10"])
    assert code == 0 and seen and all(seen)
    run = next(tmp_path.iterdir())
    m = json.loads((run / "metrics.json").read_text())
    assert m["label"] == "privileged (Pose State Token)"
    assert "privileged (Pose State Token)" in (run / "report.md").read_text()
