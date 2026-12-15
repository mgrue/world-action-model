"""The Latent cache (`wam.latents`): built once per Encoder, read by training. On CPU the Encoder moves a
Frame's Latent by float noise with the rest of its batch, so cached batches match rendered ones within
SPOT_ATOL; on MPS (batches of ≥ 8 Frames are exact) they are bit-identical."""

import json
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from toycar.dataset import open_dataset  # noqa: E402
from wam import encoder as Enc  # noqa: E402
from wam import latents as L  # noqa: E402
from wam import model as M  # noqa: E402
from wam import train as T  # noqa: E402

TINY = {"d": 64, "depth": 2}
SMOKE = {"batch": 4, "log_every": 5, "val_every": 10, "resume_every": 10, "val_windows": 16, "eval_windows": 16,
         "periodic_every": 10**9}
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def cached(tiny_v2, tiny_root, tmp_path_factory):
    """A private copy of the tiny Dataset v2 with a Latent cache for the tiny `vae-v1`."""
    data = tmp_path_factory.mktemp("lat") / "data"
    shutil.copytree(tiny_v2, data)
    npy = L.build(data, "vae-v1", device="cpu", root=tiny_root, workers=2)
    return data, npy


def _open(data, tiny_root):
    es = open_dataset(data, check=False).split("train")
    enc = Enc.load("vae-v1", device="cpu", root=tiny_root)
    return es, enc, L.open_cache(es, data, "vae-v1", enc, root=tiny_root)


def test_layout(cached, tiny_root):
    data, npy = cached
    es, enc, c = _open(data, tiny_root)
    n = int((es.arrays["length"] + 1 + L.PRE).sum())
    assert c.arr.shape == (n, 16, 8, 8) and c.arr.dtype == np.float32
    meta = json.loads(npy.with_suffix(".json").read_text())
    assert meta["encoder_card_sha256"] == Enc.card_sha256(Enc.card_of("vae-v1", tiny_root)) and meta["device"] == "cpu"
    for e in (0, len(es) - 1):  # every Frame, Pre-history included, in tick order
        ticks = np.arange(-L.PRE, int(es.arrays["length"][e]) + 1)
        fresh = enc.encode(torch.from_numpy(es.frames(e, ticks, "train"))).numpy()
        assert np.allclose(c.arr[c.rows(np.full(len(ticks), e), ticks)], fresh, rtol=0, atol=L.SPOT_ATOL)
    assert c.spot_max <= L.SPOT_ATOL


def _batches(c, enc, model, dev):
    cfg = M.ModelConfig(**TINY, **model)
    w = c.es.windows(horizon=cfg.horizon, future_frames=cfg.future_frames)
    idx = np.random.default_rng(0).integers(0, len(w), 9)
    return T.to_batch(T.render_batch(w, idx, cfg.pose_token), enc, cfg, dev), \
        T.to_batch(c.batch(w, idx, cfg.pose_token), enc, cfg, dev)


@pytest.mark.parametrize("model", [{}, {"horizon": 8}, {"video_stream": False}, {"pose_token": True}])
def test_batch_matches_rendering(cached, tiny_root, model):
    data, _ = cached
    es, enc, c = _open(data, tiny_root)
    a, b = _batches(c, enc, model, CPU)
    assert a.keys() == b.keys()
    for k in a:
        if a[k] is None:
            assert b[k] is None, k
        elif k in ("obs", "fut"):  # Latents: float noise on CPU
            assert a[k].dtype == b[k].dtype and torch.allclose(a[k], b[k], rtol=0, atol=L.SPOT_ATOL), k
        else:  # Speed reading (and pose), Instruction, actions: exact
            assert a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]), k


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_batch_bit_identical_on_mps(tiny_v2, tiny_root, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(tiny_v2, data)
    L.build(data, "vae-v1", device="mps", root=tiny_root, workers=2)
    es = open_dataset(data, check=False).split("train")
    enc = Enc.load("vae-v1", device="mps", root=tiny_root)
    c = L.open_cache(es, data, "vae-v1", enc, root=tiny_root)
    assert c.spot_max == 0.0
    a, b = _batches(c, enc, {}, torch.device("mps"))
    for k in a:
        assert torch.equal(a[k].cpu(), b[k].cpu()), k


def test_training_matches(cached, tiny_root, tmp_path):
    data, _ = cached
    cfg = {**SMOKE, "steps": 6, "seed": 0, "data": str(data), "model": TINY}
    plain = T.train(cfg, tmp_path / "plain", device="cpu", root=tiny_root, _stop_at=6)
    fast = T.train({**cfg, "latent_cache": True}, tmp_path / "fast", device="cpu", root=tiny_root, _stop_at=6)
    a, b = (torch.load(r / "resume.pt", weights_only=True) for r in (plain, fast))
    for k in ("model", "ema"):  # CPU: float noise in the Latents only
        assert all(torch.allclose(a[k][n], b[k][n], rtol=0, atol=1e-4) for n in a[k]), k
    assert "reading train Latents" in (fast / "stdout.txt").read_text()
    assert json.loads((fast / "config.json").read_text())["latent_cache"] is True
    assert T.train({}, fast, resume=True, device="cpu", root=tiny_root, _stop_at=8) == fast  # resume keeps the cache


def test_refuses_stale_or_wrong(cached, tiny_root, tmp_path):
    data, npy = cached
    es, enc, _ = _open(data, tiny_root)
    other = tmp_path / "data"
    shutil.copytree(data, other)
    npy2, meta2 = L.paths(other, "train", Enc.card_sha256(Enc.card_of("vae-v1", tiny_root)))
    m = json.loads(meta2.read_text())
    meta2.write_text(json.dumps({**m, "manifest_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="stale"):
        L.open_cache(es, other, "vae-v1", enc, root=tiny_root)
    meta2.write_text(json.dumps(m))
    arr = np.load(npy2, mmap_mode="r+")
    arr += 1e-3  # e.g. built by another Encoder or on another device
    arr.flush()
    del arr
    with pytest.raises(ValueError, match="remove it and rebuild"):
        L.open_cache(es, other, "vae-v1", enc, root=tiny_root)
    assert L.main(["remove", "--encoder", "vae-v1", "--data", str(other), "--root", str(tiny_root)]) == 0
    with pytest.raises(FileNotFoundError, match="wam.latents build"):
        L.open_cache(es, other, "vae-v1", enc, root=tiny_root)


def test_builds_when_missing(tiny_v2, tiny_root, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(tiny_v2, data)
    cfg = {**SMOKE, "steps": 2, "seed": 0, "data": str(data), "model": TINY, "latent_cache": True}
    run = T.train(cfg, tmp_path / "r", device="cpu", root=tiny_root, _stop_at=2)
    out = (run / "stdout.txt").read_text()
    assert "building it now" in out and "reading train Latents" in out
