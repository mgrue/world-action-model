"""Steps 5–8 Policy API and Checkpoints (SPEC §12 tests 13–14, 23) on the Observation, and the
LegacyPolicy for v1 Checkpoints (world v2 SPEC §10.3–§10.4, §13)."""

import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from toycar import State  # noqa: E402
from toycar.dataset import open_dataset  # noqa: E402
from toycar.observe import Observation  # noqa: E402
from wam import compressor as C  # noqa: E402
from wam import encoder as Enc  # noqa: E402
from wam import flow as Fl  # noqa: E402
from wam import legacy as L  # noqa: E402
from wam import model as M  # noqa: E402
from wam import policy as P  # noqa: E402
from wam import train as T  # noqa: E402

TINY = {"d": 64, "depth": 2}
SMOKE = {"batch": 4, "log_every": 5, "val_every": 10, "resume_every": 10, "val_windows": 16, "eval_windows": 16,
         "periodic_every": 10**9}
REPO = Path(__file__).resolve().parents[1]


def _randomise(m, zero):
    if not zero:
        with torch.no_grad():
            for p in m.parameters():
                p.normal_(0, 0.1)
    return m


def policy(tiny_root, zero=False, **kw):
    cfg = M.ModelConfig(**TINY, **kw)
    torch.manual_seed(0)
    return P.Policy(_randomise(M.WAM(cfg), zero), Enc.load("vae-v1", device="cpu", root=tiny_root))


def legacy_policy(tiny_root, zero=False, **kw):
    cfg = M.ModelConfig(**TINY, **kw)
    torch.manual_seed(0)
    return P.LegacyPolicy(_randomise(L.LegacyWAM(cfg), zero), C.load("vae-v1", "cpu", root=tiny_root))


def observation(B=1, instruction=2, seed=0):
    rng = np.random.default_rng(seed)
    ins = np.broadcast_to(np.asarray(instruction, np.int64), (B,)).copy()
    return Observation(rng.integers(0, 256, (B, 3, 64, 64, 3), dtype=np.uint8),
                       rng.uniform(0, 10, B).astype(np.float32), ins)


def test_act(tiny_root):  # 13
    pol = policy(tiny_root)
    assert not pol.legacy and not pol.privileged
    obs = observation(1, 0)
    r = pol.act(obs, n_samples=3, seed=7)
    assert r.actions.shape == (1, 3, 16, 2) and r.actions.dtype == np.float32
    assert r.actions.min() >= -1 and r.actions.max() <= 1 and r.latents is None
    assert list(r.future_k) == list(range(2, 17, 2))
    assert np.array_equal(r.actions, pol.act(obs, n_samples=3, seed=7).actions)
    assert not np.array_equal(r.actions, pol.act(obs, n_samples=3, seed=8).actions)
    # every part of the Observation matters: past Frames, Speed reading, Instruction
    past = Observation(obs.frames.copy(), obs.speed, obs.instruction)
    past.frames[:, 0] = 0
    for other in (past, Observation(obs.frames, obs.speed + 1, obs.instruction),
                  Observation(obs.frames, obs.speed, np.array([1]))):
        assert not np.array_equal(r.actions, pol.act(other, n_samples=3, seed=7).actions)

    ob = observation(4, [0, 1, 2, 2], seed=1)
    rb = pol.act(ob, n_samples=2, seed=3, return_latents=True)
    assert rb.actions.shape == (4, 2, 16, 2) and rb.latents.shape == (4, 2, 8, 16, 8, 8)
    assert pol.encoder.decode(rb.latents[0]).shape == (2, 8, 64, 64, 3)
    z = pol.encoder.encode(torch.from_numpy(ob.frames))
    assert z.shape == (4, 3, 16, 8, 8)
    with pytest.raises(ValueError, match="frames"):
        pol.act(Observation(ob.frames[:, -1], ob.speed, ob.instruction))  # one Frame is not an Observation
    with pytest.raises(ValueError, match="Instruction"):
        pol.act(observation(1, 3))  # the Null Instruction stays inside the model
    with pytest.raises(ValueError, match="speed"):
        pol.act(Observation(ob.frames, ob.speed[:3], ob.instruction))
    with pytest.raises(TypeError):
        pol.act(ob.frames)

    zero = policy(tiny_root, zero=True)
    r = zero.act(observation(2), n_samples=3, seed=5, n_steps=4)
    _, x_a = Fl.initial_noise(zero.config, 6, torch.Generator().manual_seed(5))
    want = Fl.denormalise(x_a, zero.config).clamp(-1, 1).reshape(2, 3, 16, 2).numpy()
    assert np.array_equal(r.actions, want)

    reg = policy(tiny_root, video_stream=False, objective="regression")
    r = reg.act(obs, n_samples=4, seed=0, return_latents=True)
    assert r.actions.shape == (1, 4, 16, 2) and r.latents is None and len(r.future_k) == 0
    assert all(np.array_equal(r.actions[0, 0], r.actions[0, i]) for i in range(4))
    with pytest.raises(ValueError):
        reg.act(obs, cfg_action=2.0)

    with pytest.raises(ValueError, match="channel"):
        P.Policy(M.WAM(M.ModelConfig(**TINY, latent_channels=8)), pol.encoder)


def test_noise_entry(tiny_root):
    pol = policy(tiny_root)
    obs = observation(2, [0, 2], seed=4)
    noise = Fl.initial_noise(pol.config, 6, torch.Generator().manual_seed(11))
    a = pol.act(obs, n_samples=3, n_steps=3, seed=11).actions
    assert np.array_equal(a, pol.act(obs, n_samples=3, n_steps=3, noise=noise).actions)
    with pytest.raises(ValueError):
        pol.act(obs, n_samples=3, seed=11, noise=noise)
    with pytest.raises(ValueError):
        pol.act(obs, n_samples=2, noise=noise)  # 4 rows, noise for 6
    z = pol.encoder.encode(torch.from_numpy(obs.frames))
    sp, ins = torch.from_numpy(obs.speed), torch.tensor([0, 2])
    nz = Fl.initial_noise(pol.config, 2, torch.Generator().manual_seed(3))
    z1, a1 = pol.sample(z, sp, ins, n_steps=2, generator=torch.Generator().manual_seed(3))
    z2, a2 = pol.sample(z, sp, ins, n_steps=2, noise=nz)
    assert torch.equal(a1, a2) and torch.equal(z1, z2)


def test_legacy_act(tiny_root):  # LegacyPolicy: the current Frame and the true State's features
    pol = legacy_policy(tiny_root)
    assert pol.legacy and pol.privileged and pol.label == "privileged (legacy State input)"
    obs = observation(2, [0, 2], seed=2)
    st = np.random.default_rng(0).standard_normal((2, 5)).astype(np.float32)
    r = pol.act(obs, state_features=st, n_samples=3, seed=7, return_latents=True)
    assert r.actions.shape == (2, 3, 16, 2) and r.latents.shape == (2, 3, 8, 16, 8, 8)
    # it reads obs.frames[:, -1] only, and ignores the Speed reading
    other = Observation(obs.frames.copy(), obs.speed * 0 + 3, obs.instruction)
    other.frames[:, :2] = 0
    assert np.array_equal(r.actions, pol.act(other, state_features=st, n_samples=3, seed=7).actions)
    # the same as the v1 call path: encode the Frame, sample with the State features
    z = pol.encoder.encode(torch.from_numpy(np.ascontiguousarray(obs.frames[:, -1])))
    g = torch.Generator().manual_seed(7)
    rep = lambda x: x.repeat_interleave(3, 0)  # noqa: E731
    _, a_n = Fl.sample(pol.model, pol.config, rep(z), rep(torch.from_numpy(st)), rep(torch.tensor([0, 2])),
                       generator=g)
    want = Fl.denormalise(a_n, pol.config).clamp(-1, 1).reshape(2, 3, 16, 2).numpy()
    assert np.array_equal(r.actions, want)
    assert not np.array_equal(r.actions, pol.act(obs, state_features=st + 1, n_samples=3, seed=7).actions)
    with pytest.raises(TypeError):
        pol.act(obs, seed=1)  # state_features is required
    with pytest.raises(ValueError, match="state_features"):
        pol.act(obs, state_features=st[:, :4])
    with pytest.raises(TypeError):
        P.LegacyPolicy(M.WAM(M.ModelConfig(**TINY)), pol.encoder)


@pytest.fixture(scope="module")
def run(tiny_data, tiny_root, tmp_path_factory):
    cfg = {**SMOKE, "steps": 4, "seed": 0, "data": str(tiny_data), "model": TINY, "name": "smoke"}
    return T.train(cfg, tmp_path_factory.mktemp("runs"), device="cpu", root=tiny_root)


def _abs_paths(obj):
    if isinstance(obj, dict):
        return [p for v in obj.values() for p in _abs_paths(v)]
    if isinstance(obj, list):
        return [p for v in obj for p in _abs_paths(v)]
    return [obj] if isinstance(obj, str) and (obj.startswith("/") or ":\\" in obj) else []


def test_run_directory(run, tiny_root):
    assert run.name.endswith("-smoke")
    for f in ("config.json", "log.csv", "metrics.json", "checkpoint.pt", "stdout.txt"):
        assert (run / f).exists(), f
    assert not (run / "resume.pt").exists()
    m = json.loads((run / "metrics.json").read_text())
    assert m["verdict"] == "FAIL" and m["step7"]["verdict"] == "FAIL"
    assert set(m["gates"]) == {"rmse_steer", "rmse_throttle", "commit", "follow", "any_balance", "any_two_sided"}
    assert m["tokens"] == 194
    header = (run / "log.csv").read_text().splitlines()[0].split(",")
    assert {"loss_video", "loss_action", "val_loss_video", "ema_val_loss_action"} <= set(header)
    cfg = json.loads((run / "config.json").read_text())
    assert _abs_paths(cfg) == []
    sha = Enc.card_sha256(Enc.card_of("vae-v1", tiny_root))
    assert cfg["observation"] == "v2" and cfg["encoder"] == "vae-v1" and "compressor" not in cfg
    assert cfg["provenance"]["encoder_card_sha256"] == sha and cfg["model"]["latent_channels"] == 16
    ck = torch.load(run / "checkpoint.pt", weights_only=True)
    assert ck["observation"] == "v2" and ck["encoder"] == "vae-v1" and ck["encoder_card_sha256"] == sha
    assert not any(k.startswith("state_in") for k in ck["state_dict"])


def test_promote_and_load(run, tiny_root, tmp_path):  # 14
    root = tmp_path / "ck"
    root.mkdir()
    shutil.copytree(tiny_root / "vae-v1", root / "vae-v1")
    with pytest.raises(ValueError, match="not PASS"):
        P.promote(run, "t1", root=root)
    unfinished = tmp_path / "unfinished"
    unfinished.mkdir()
    (unfinished / "config.json").write_text("{}")
    with pytest.raises(FileNotFoundError):
        P.promote(unfinished, "t1", force=True, root=root)
    dest = P.promote(run, "t1", force=True, root=root)
    assert sorted(p.name for p in dest.iterdir()) == ["card.json", "model.pt"]
    card = json.loads((dest / "card.json").read_text())
    for k in ("name", "created", "observation", "config", "encoder", "encoder_card_sha256", "manifest_sha256",
              "git_commit", "git_dirty", "code_sha256", "metrics", "thresholds", "verdict", "eval_data_sha256",
              "resumes"):
        assert k in card, k
    assert card["observation"] == "v2" and "observation" not in card["recipe"]
    assert card["forced"] and card["encoder"] == "vae-v1" and "model.py" in card["code_sha256"]
    assert _abs_paths(card) == []
    with pytest.raises(FileExistsError):
        P.promote(run, "t1", force=True, root=root)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pol = P.load("t1", "cpu", root=root)
    assert type(pol) is P.Policy and pol.name == "t1" and pol.card["name"] == "t1"
    assert pol.config == M.ModelConfig(**TINY)
    ref = P.load(run, "cpu", root=root)
    assert type(ref) is P.Policy and ref.card is None and ref.run_config is not None
    obs = observation(1, 2)
    assert np.array_equal(pol.act(obs, seed=2).actions, ref.act(obs, seed=2).actions)

    card["code_sha256"]["model.py"] = "0" * 64
    (dest / "card.json").write_text(json.dumps(card))
    with pytest.warns(UserWarning, match="model.py"):
        P.load("t1", "cpu", root=root)
    card["code_sha256"]["model.py"] = T.code_sha256()["model.py"]
    card["code_sha256"]["evaluate.py"] = "0" * 64  # not a watched file: no warning
    (dest / "card.json").write_text(json.dumps(card))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        P.load("t1", "cpu", root=root)

    marker = dict(card)
    del marker["observation"]  # weights say v2, card says legacy
    (dest / "card.json").write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="marker"):
        P.load("t1", "cpu", root=root)
    (dest / "card.json").write_text(json.dumps(card))

    (root / "vae-v1" / "card.json").write_text(json.dumps({"name": "vae-v1", "code_sha256": C.code_sha256(),
                                                           "changed": True}))
    with pytest.raises(ValueError, match="Encoder"):
        P.load("t1", "cpu", root=root)
    with pytest.raises(FileNotFoundError):
        P.load("nope", "cpu", root=root)


def test_legacy_load(tiny_root, tmp_path):  # a Run / Checkpoint without the marker is a LegacyPolicy
    run = tmp_path / "20260101-0000-legacy"
    run.mkdir()
    cfg = M.ModelConfig(**TINY)
    torch.manual_seed(0)
    m = L.LegacyWAM(cfg)
    torch.save({"state_dict": m.state_dict(), "config": cfg.to_dict(), "compressor": "vae-v1",
                "compressor_card_sha256": L.compressor_card_sha256("vae-v1", tiny_root)}, run / "checkpoint.pt")
    (run / "config.json").write_text("{}")
    pol = P.load(run, "cpu", root=tiny_root)
    assert type(pol) is P.LegacyPolicy and pol.privileged
    st = np.zeros((1, 5), np.float32)
    assert pol.act(observation(1, 1), state_features=st, seed=0).actions.shape == (1, 1, 16, 2)
    (run / "config.json").write_text(json.dumps({"observation": "v2"}))
    with pytest.raises(ValueError, match="marker"):
        P.load(run, "cpu", root=tiny_root)
    (run / "config.json").write_text("{}")
    (run / "metrics.json").write_text(json.dumps({"verdict": "PASS"}))
    with pytest.raises(ValueError, match="legacy"):
        P.promote(run, "old", root=tmp_path / "ck")
    with pytest.raises(ValueError, match="legacy"):
        T.train({}, run, resume=True, device="cpu", root=tiny_root)


@pytest.mark.skipif(not (REPO / "checkpoints/wam-v1").exists() or not (REPO / "data/step3-v1").exists(),
                    reason="needs checkpoints/wam-v1 and data/step3-v1")
def test_real_checkpoint():  # 23
    pol = P.load("wam-v1", root=REPO / "checkpoints")
    assert type(pol) is P.LegacyPolicy and pol.label == "privileged (legacy State input)"
    es = open_dataset(REPO / "data/step3-v1", check=False).split("val")
    w = es.eval_subset(8, future_frames=())
    items = [w[i] for i in range(len(w))]
    obs = Observation(np.stack([it["obs_frames"] for it in items]),
                      np.stack([it["speed_reading"] for it in items]),
                      np.array([int(it["instruction"]) for it in items]))
    r = pol.act(obs, state_features=np.stack([State(*map(float, it["state_raw"])).features() for it in items]),
                n_samples=2, seed=0, return_latents=True)
    assert r.actions.shape == (8, 2, 16, 2) and r.actions.min() >= -1 and r.actions.max() <= 1
    assert r.latents.shape == (8, 2, 8, 16, 8, 8)
