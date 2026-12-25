"""Steps 5–8 training loop (SPEC §12 tests 15–18) on the Observation (world v2 SPEC §10.2)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from toycar.dataset import open_dataset  # noqa: E402
from wam import encoder as Enc  # noqa: E402
from wam import model as M  # noqa: E402
from wam import train as T  # noqa: E402

TINY = {"d": 64, "depth": 2}
SMOKE = {"batch": 4, "log_every": 5, "val_every": 10, "resume_every": 10, "val_windows": 16, "eval_windows": 16,
         "periodic_every": 10**9}


def _state(run):
    return torch.load(run / "resume.pt", weights_only=True)


def _equal_dicts(a, b):
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], dict):
            _equal_dicts(a[k], b[k])
        elif isinstance(a[k], torch.Tensor):
            assert torch.equal(a[k], b[k]), k
        else:
            assert a[k] == b[k], k


def test_seed_determinism(tiny_data, tiny_root, tmp_path):  # 15
    def weights(name, seed):
        cfg = {**SMOKE, "steps": 3, "seed": seed, "data": str(tiny_data), "model": TINY}
        return _state(T.train(cfg, tmp_path / name, device="cpu", root=tiny_root, _stop_at=3))["model"]

    a, b, c = weights("a", 0), weights("b", 0), weights("c", 1)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not all(torch.equal(a[k], c[k]) for k in a)


def test_resume_bit_identical(tiny_data, tiny_root, tmp_path):  # 16
    cfg = {**SMOKE, "steps": 20, "seed": 0, "data": str(tiny_data), "model": TINY}
    straight = T.train(cfg, tmp_path / "s", device="cpu", root=tiny_root, _stop_at=20)
    part = T.train(cfg, tmp_path / "r", device="cpu", root=tiny_root, _stop_at=10)
    assert (part / "resume.pt").exists() and not (part / "checkpoint.pt").exists()
    assert T.train({}, part, resume=True, device="cpu", root=tiny_root, _stop_at=20) == part
    a, b = _state(straight), _state(part)
    for k in ("model", "ema", "opt", "sched"):
        _equal_dicts(a[k], b[k])
    assert a["sampler"] == b["sampler"] and torch.equal(a["gen"], b["gen"]) and torch.equal(a["acc"], b["acc"])
    strip = lambda p: [r.split(",")[:8] + r.split(",")[10:] for r in (p / "log.csv").read_text().splitlines()]  # noqa: E731
    assert strip(straight) == strip(part)
    assert [int(r.split(",")[0]) for r in (part / "log.csv").read_text().splitlines()[1:]] == [0, 5, 10, 15, 20]

    done = T.train({}, part, resume=True, device="cpu", root=tiny_root)  # finishes: checkpoint, metrics, no resume.pt
    assert not (done / "resume.pt").exists() and (done / "checkpoint.pt").exists() and (done / "metrics.json").exists()
    ck = torch.load(done / "checkpoint.pt", weights_only=True)
    assert all(torch.equal(ck["state_dict"][k], a["ema"][k]) for k in ck["state_dict"])
    assert [r["step"] for r in json.loads((done / "config.json").read_text())["resumes"]] == [10, 20]


def test_ema_and_weight_decay():  # 17
    assert T.ema_decay(0) == pytest.approx(0.1) and T.ema_decay(5) == pytest.approx(6 / 15)
    assert T.ema_decay(10**6) == 0.999
    lin, ema = torch.nn.Linear(3, 2), torch.nn.Linear(3, 2)
    e0 = [p.detach().clone() for p in ema.parameters()]
    T.ema_update(ema, lin, 0.25)
    for e, p, x in zip(ema.parameters(), lin.parameters(), e0):
        assert torch.allclose(e, 0.25 * x + 0.75 * p)

    m = M.WAM(M.ModelConfig(**TINY))
    dec, nodec = T.param_groups(m, 0.01)
    assert dec["weight_decay"] == 0.01 and nodec["weight_decay"] == 0.0
    lin_w = {id(x.weight) for x in m.modules() if isinstance(x, torch.nn.Linear)}
    assert {id(p) for p in dec["params"]} == lin_w
    ids = {id(p) for p in nodec["params"]}
    assert id(m.instr.weight) in ids and id(m.frame_in.bias) in ids and id(m.blocks[0].qn.weight) in ids
    assert len(dec["params"]) + len(nodec["params"]) == len(list(m.parameters()))


def test_val_deterministic(tiny_data, tiny_root):  # 18
    comp = Enc.load("vae-v1", device="cpu", root=tiny_root)
    ds = open_dataset(tiny_data, check=False)
    cfg = M.ModelConfig(**TINY)
    torch.manual_seed(0)
    m = M.WAM(cfg)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.05)
    v1 = T.ValSet(ds, cfg, comp, 24, torch.device("cpu"))
    v2 = T.ValSet(ds, cfg, comp, 24, torch.device("cpu"))
    a, b, c = v1.losses(m), v1.losses(m), v2.losses(m)
    assert a == b == c
    assert all(v == v for v in a.values())  # no NaN


def test_observation_batch(tiny_data, tiny_root):  # 3 + K Frames per Window through the Encoder, no State
    enc = Enc.load("vae-v1", device="cpu", root=tiny_root)
    cfg = M.ModelConfig(**TINY)
    w = open_dataset(tiny_data, check=False).split("train").windows(horizon=16, future_frames=cfg.future_frames)
    idx = [0, 7, len(w) - 1]
    raw = T.render_batch(w, idx)
    assert set(raw) == {"obs_frames", "speed_reading", "future_frames", "instruction", "actions"}
    assert raw["obs_frames"].shape == (3, 3, 64, 64, 3) and raw["speed_reading"].shape == (3,)
    assert raw["future_frames"].shape == (3, 8, 64, 64, 3)
    for j, i in enumerate(idx):
        it = w[i]
        assert np.array_equal(raw["obs_frames"][j], it["obs_frames"])
        assert raw["speed_reading"][j] == it["speed_reading"]
    b = T.to_batch(raw, enc, cfg, torch.device("cpu"))
    assert set(b) == {"obs", "fut", "speed", "instr", "actions"}
    assert b["obs"].shape == (3, 3, 16, 8, 8) and b["fut"].shape == (3, 8, 16, 8, 8)
    assert torch.allclose(b["obs"], enc.encode(raw["obs_frames"]), atol=1e-5)
    assert torch.allclose(b["fut"], enc.encode(raw["future_frames"]), atol=1e-5)
    assert torch.equal(b["speed"], torch.from_numpy(raw["speed_reading"]))
    nv = M.ModelConfig(**TINY, video_stream=False)
    wn = open_dataset(tiny_data, check=False).split("train").windows(horizon=16, future_frames=())
    bn = T.to_batch(T.render_batch(wn, [0, 1]), enc, nv, torch.device("cpu"))
    assert bn["fut"] is None and bn["obs"].shape == (2, 3, 16, 8, 8)


def test_config_from_encoder(tiny_data, tiny_root, tmp_path):
    cfg = T.make_config({"model": TINY}, latent_channels=8)
    assert cfg["model"]["latent_channels"] == 8 and cfg["observation"] == "v2" and cfg["encoder"] == "vae-v1"
    assert T.make_config({"model": {**TINY, "latent_channels": 32}}, latent_channels=8)["model"]["latent_channels"] == 32
    with pytest.raises(ValueError, match="encoder"):
        T.make_config({"compressor": "vae-v1"})
    bad = {**SMOKE, "steps": 2, "data": str(tiny_data), "model": {**TINY, "latent_channels": 8}}
    with pytest.raises(ValueError, match="latent_channels"):
        T.train(bad, tmp_path, device="cpu", root=tiny_root)


def test_action_normalisation_from_the_data(tiny_data, tiny_v2, tiny_root, tmp_path):
    def model(name, data, init=None, **kw):
        cfg = {**SMOKE, "steps": 2, "data": str(data), "model": {} if init else {**TINY, **kw},
               **({"init": str(init)} if init else {})}
        run = T.train(cfg, tmp_path / name, device="cpu", root=tiny_root, _stop_at=None if name == "v2" else 1)
        return run, json.loads((run / "config.json").read_text())["model"]

    es = open_dataset(tiny_v2, check=False).split("train")
    clean = np.concatenate([es.arrays["clean"][e, :n] for e, n in enumerate(es.arrays["length"])]).astype(float)
    run, m = model("v2", tiny_v2)
    assert m["action_mean"][0] == 0.0 and np.isclose(m["action_mean"][1], clean[:, 1].mean(), atol=6e-4)
    assert np.allclose(m["action_std"], clean.std(0), atol=6e-4)
    assert torch.load(run / "checkpoint.pt", weights_only=True)["config"]["action_std"] == m["action_std"]
    d = M.ModelConfig()
    assert m["action_std"] != list(d.action_std)
    v1 = model("v1", tiny_data)[1]  # v1 data keeps its constants
    assert v1["action_mean"] == list(d.action_mean) and v1["action_std"] == list(d.action_std)
    old, o = model("old", tiny_v2, action_mean=[0.0, 0.077], action_std=[0.618, 0.373])  # an explicit switch wins
    assert o["action_std"] == [0.618, 0.373]
    torch.save({**T.checkpoint_dict(M.build(M.ModelConfig.from_dict(o)), json.loads((old / "config.json").read_text()))},
               old / "checkpoint.pt")
    assert model("ft", tiny_v2, init=old)[1] == o  # a fine-tune keeps the init Run's


def test_cli_encoder(tiny_data, tiny_root, tmp_path):  # `policy train --encoder` picks the frozen Encoder
    import shutil

    from wam import policy as P

    root = tmp_path / "ck"
    shutil.copytree(tiny_root, root)
    shutil.copytree(root / "vae-v1", root / "vae-x")
    card = json.loads((root / "vae-x" / "card.json").read_text())
    (root / "vae-x" / "card.json").write_text(json.dumps({**card, "name": "vae-x"}))
    P.main(["train", "--steps", "2", "--data", str(tiny_data), "--cpu", "--runs", str(tmp_path / "runs"),
            "--root", str(root), "--arch", json.dumps(TINY), "--batch", "4", "--eval-windows", "16",
            "--encoder", "vae-x"])
    (run,) = (tmp_path / "runs").iterdir()
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["encoder"] == "vae-x" and cfg["provenance"]["encoder"] == "vae-x"
    assert cfg["provenance"]["encoder_card_sha256"] == T.encoder_card_sha256("vae-x", root)
