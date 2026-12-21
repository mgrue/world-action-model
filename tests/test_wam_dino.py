"""The `dino` Encoder kind (world v2 WAM gap, ticket 08), on a tiny random ViT: no download."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from toycar.dataset import open_dataset  # noqa: E402
from wam import dino as D  # noqa: E402
from wam import encoder as E  # noqa: E402

TINY = {"timm_name": "vit_small_patch16_dinov3", "input_size": 64, "pretrained": False,
        "model_kwargs": {"patch_size": 4, "depth": 2, "embed_dim": 32, "num_heads": 2}}
FIT = {"n_frames": 64, "n_clips": 12, "offsets": (0, 10, 20, 30), "norm_frames": 128, "log": False}


@pytest.fixture(scope="module")
def train(tiny_v2):
    return open_dataset(tiny_v2, check=False).split("train")


@pytest.fixture(scope="module")
def built(train, tmp_path_factory):
    runs = tmp_path_factory.mktemp("dino")
    return {mode: D.build(train, name=f"tiny-{mode}", C=8, pca=mode, runs=runs, device="cpu", **TINY, **FIT)
            for mode in ("split", "plain")}


def test_build_writes_a_label_free_card(built):
    cfg = json.loads((built["split"] / "config.json").read_text())
    assert cfg["kind"] == "dino" and cfg["C"] == 8 and cfg["pca"] == "split" and cfg["labels_used"] is False
    assert cfg["feature_dim"] == 32 * 4 and cfg["pca_info"]["frame_stream"] == 20
    assert cfg["pca_info"]["clip_stream"] == 21 and cfg["pca_info"]["ortho_err"] < 1e-6
    assert (built["split"] / "pca.pt").exists() and (built["split"] / "norm.pt").exists()


def test_load_through_the_encoder_protocol(built, train):
    enc = E.load(built["split"], device="cpu")
    assert isinstance(enc, E.Encoder) and enc.kind == "dino" and enc.grid == (8, 8, 8) and not enc.can_decode
    frames = train.frames(0, [0, 5, 9], "train")
    z = enc.encode(frames)
    assert z.shape == (3, 8, 8, 8) and z.dtype == torch.float32 and torch.isfinite(z).all()
    assert enc.encode(frames[None]).shape == (1, 3, 8, 8, 8)  # leading dims kept
    with pytest.raises(NotImplementedError):
        enc.decode(z)
    with pytest.raises(ValueError):
        enc.encode(frames.astype(np.float32))


def test_encode_is_deterministic_and_normalised(built, train):
    a, b = E.load(built["split"], device="cpu"), E.load(built["split"], device="cpu")
    frames = train.frames(1, list(range(0, 40, 2)), "train")
    za, zb = a.encode(frames), b.encode(frames)
    assert torch.equal(za, zb)
    # the normalisation statistics come from 128 train Frames, so 20 of them are only roughly standardised
    assert za.mean(dim=(0, 2, 3)).abs().max() < 1.5 and za.std(dim=(0, 2, 3)).min() > 0.05


def test_split_basis_is_orthonormal_and_differs_from_plain(built):
    s = torch.load(built["split"] / "pca.pt", weights_only=True)["basis"].double()
    p = torch.load(built["plain"] / "pca.pt", weights_only=True)["basis"].double()
    eye = torch.eye(8, dtype=torch.float64)
    assert torch.allclose(s.T @ s, eye, atol=1e-5) and torch.allclose(p.T @ p, eye, atol=1e-5)
    assert torch.allclose((s[:, :4].T @ p[:, :4]).abs().diagonal(), torch.ones(4, dtype=torch.float64), atol=1e-4)
    assert (s[:, 4:].T @ p[:, 4:]).abs().max() < 0.999  # the residual half is not just more ordinary PCA


def test_changed_weights_are_refused(built, tmp_path):
    d = tmp_path / "x"
    d.mkdir()
    cfg = json.loads((built["split"] / "config.json").read_text())
    cfg["weights_sha256"] = "0" * 64
    (d / "config.json").write_text(json.dumps(cfg))
    for f in ("pca.pt", "norm.pt"):
        (d / f).write_bytes((built["split"] / f).read_bytes())
    with pytest.raises(ValueError, match="differ"):
        E.load(d, device="cpu")


def test_split_needs_even_C(train):
    enc = D.DinoEncoder(D.create_backbone(TINY["timm_name"], 64, pretrained=False, model_kwargs=TINY["model_kwargs"]),
                        {"input_size": 64, "block": -1, "C": 3}, device="cpu")
    with pytest.raises(ValueError, match="even"):
        D.fit_pca(enc, train, C=3, mode="split", n_frames=8, n_clips=2, offsets=(0, 10), log=False)


def test_interp_is_on_the_card_and_used(train):
    kw = {**TINY["model_kwargs"], "patch_size": 8}  # 128 px → 16 × 16 tokens, so the 64-px Frame is upscaled
    bb = D.create_backbone(TINY["timm_name"], 128, pretrained=False, model_kwargs=kw)
    frames = train.frames(0, [0, 5], "train")
    f = {m: D.DinoEncoder(bb, {"input_size": 128, "block": -1, "C": 8, "interp": m}, device="cpu").features(frames)
         for m in D.INTERPS}
    assert f["nearest"].shape == f["bilinear"].shape and not torch.allclose(f["nearest"], f["bilinear"])
    assert D.DinoEncoder(bb, {"input_size": 128, "block": -1, "C": 8}, device="cpu").interp == "bilinear"  # old cards
    with pytest.raises(ValueError, match="interp"):
        D.DinoEncoder(bb, {"input_size": 128, "block": -1, "C": 8, "interp": "bicubic"}, device="cpu")
