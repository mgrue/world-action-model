"""The Encoder protocol (world v2 SPEC §8, §13): `vae-v1` loads as Encoder(kind="vae")."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from toycar.dataset import open_dataset  # noqa: E402
from wam import compressor as C  # noqa: E402
from wam import encoder as E  # noqa: E402
from wam.data import FrameSampler  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def test_vae_checkpoint_is_an_encoder(tiny_root):
    enc = E.load("vae-v1", device="cpu", root=tiny_root)
    assert isinstance(enc, E.Encoder) and isinstance(enc, C.Compressor)
    assert enc.kind == "vae" and enc.grid == (16, 8, 8) and enc.can_decode
    assert enc.name == "vae-v1" and enc.card["name"] == "vae-v1" and "kind" not in enc.card  # no kind → vae
    x = np.zeros((2, 3, 64, 64, 3), np.uint8)
    z = enc.encode(x)
    assert z.shape == (2, 3, 16, 8, 8) and z.dtype == torch.float32
    assert torch.equal(z, C.load("vae-v1", "cpu", root=tiny_root).encode(x))
    assert enc.decode(z).shape == (2, 3, 64, 64, 3)


@pytest.mark.parametrize("pilot, ok", [({"sup": 1.0, "jepa": 0.0}, False), ({"sup": 0.0, "jepa": 1.0}, False),
                                       ({"sup": 0.0, "jepa": 0.0, "idm": 0.05}, True), (None, True)])
def test_run_without_reconstruction_cannot_decode(tiny_root, tmp_path, pilot, ok):
    shutil.copy(tiny_root / "vae-v1" / "model.pt", tmp_path / "checkpoint.pt")
    (tmp_path / "config.json").write_text(json.dumps({} if pilot is None else {"pilot": pilot}))
    enc = E.load(tmp_path, device="cpu")
    z = enc.encode(np.zeros((1, 64, 64, 3), np.uint8))
    assert enc.can_decode is ok
    if ok:
        assert enc.decode(z).shape == (1, 64, 64, 3)
    else:
        with pytest.raises(NotImplementedError, match="can_decode"):
            enc.decode(z)


def test_kind_dispatch(tiny_root, tmp_path):
    root = tmp_path / "ck"
    shutil.copytree(tiny_root / "vae-v1", root / "v")
    card = json.loads((root / "v" / "card.json").read_text())
    (root / "v" / "card.json").write_text(json.dumps({**card, "kind": "vae"}))
    assert E.load("v", device="cpu", root=root).kind == "vae"
    (root / "v" / "card.json").write_text(json.dumps({**card, "kind": "jepa"}))
    with pytest.raises(ValueError, match="unknown kind 'jepa'"):
        E.load("v", device="cpu", root=root)
    with pytest.raises(FileNotFoundError):
        E.load("nope", device="cpu", root=root)


def test_normalisation(tiny_v2):
    es = open_dataset(tiny_v2, check=False).split("train")
    w = torch.Generator().manual_seed(0)
    proj = torch.randn(5, 3, generator=w)

    def encode_raw(frames):  # a stub Encoder: 8 × 8 average pool, then a fixed random 3 → 5 projection
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255
        return torch.einsum("cd,bdhw->bchw", proj, torch.nn.functional.avg_pool2d(x, 8))

    mean, std = E.normalisation(encode_raw, es, 600)
    assert mean.shape == std.shape == (5,) and (std > 0).all()
    frames = FrameSampler(es, seed=0, stream=14).sample(600)["frames"]
    z = encode_raw(frames).double()
    assert torch.allclose(mean, z.mean(dim=(0, 2, 3)).float(), atol=1e-6)
    assert torch.allclose(std, z.transpose(0, 1).reshape(5, -1).std(dim=1, unbiased=False).float(), atol=1e-5)
    m2, s2 = E.normalisation(encode_raw, es, 600)
    assert torch.equal(mean, m2) and torch.equal(std, s2)


@pytest.mark.skipif(not (REPO / "checkpoints/vae-v1").exists(), reason="needs checkpoints/vae-v1")
def test_real_vae_v1():
    with pytest.warns(UserWarning, match="code_sha256"):  # compressor.py changed since Step 4; the weights load
        enc = E.load("vae-v1", device="cpu", root=REPO / "checkpoints")
    assert enc.kind == "vae" and enc.grid == (16, 8, 8) and enc.can_decode
    assert enc.encode(np.zeros((64, 64, 3), np.uint8)).shape == (16, 8, 8)
