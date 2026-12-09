"""Steps 5–8 network (SPEC §12 tests 1–7) on the world v2 Observation (world v2 SPEC §10.1, §15)."""

import pytest

torch = pytest.importorskip("torch")

from wam import legacy as L  # noqa: E402
from wam import model as M  # noqa: E402

TINY = {"d": 64, "depth": 2}


def tiny(**kw):
    return M.ModelConfig(**TINY, **kw)


def randomised(cfg, seed=0, cls=M.WAM):
    torch.manual_seed(seed)
    m = cls(cfg)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.1)
    return m.eval()


def inputs(cfg, B=2, seed=1):
    """obs_z (B, 3, C, 8, 8), speed (B,), instr, x_fut, x_act, t."""
    g = torch.Generator().manual_seed(seed)
    C = cfg.latent_channels
    fut = torch.randn(B, cfg.n_future, C, 8, 8, generator=g) if cfg.video_stream else None
    return (torch.randn(B, 3, C, 8, 8, generator=g), 10 * torch.rand(B, generator=g), torch.tensor([0, 3])[:B],
            fut, torch.randn(B, cfg.horizon, 2, generator=g), torch.rand(B, generator=g))


def legacy_inputs(cfg, B=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    fut = torch.randn(B, cfg.n_future, 16, 8, 8, generator=g) if cfg.video_stream else None
    return (torch.randn(B, 16, 8, 8, generator=g), torch.randn(B, 5, generator=g), torch.tensor([0, 3])[:B],
            fut, torch.randn(B, cfg.horizon, 2, generator=g), torch.rand(B, generator=g))


def test_position_ids():  # 1: 194 Tokens and their RoPE times
    ids = M.position_ids(M.ModelConfig())
    assert ids.shape == (194, 3) and ids.dtype == torch.long
    rows = [(tau, i // 4, i % 4) for tau in (-6, -3, 0) for i in range(16)] + [(0, 0, 0), (0, 0, 0)]
    rows += [(k, i // 4, i % 4) for k in range(2, 17, 2) for i in range(16)]
    rows += [(k, 0, 0) for k in range(1, 17)]
    assert ids.tolist() == [list(r) for r in rows]
    assert M.ModelConfig().stream_lengths == {"obs": 48, "sensor": 1, "instr": 1, "fut": 128, "act": 16}
    counts = {"stride1": M.ModelConfig(future_stride=1), "h8": M.ModelConfig(horizon=8),
              "h4": M.ModelConfig(horizon=4), "novideo": M.ModelConfig(video_stream=False)}
    assert {k: len(M.position_ids(c)) for k, c in counts.items()} == {"stride1": 322, "h8": 122, "h4": 86, "novideo": 66}
    assert {k: c.n_tokens for k, c in counts.items()} == {"stride1": 322, "h8": 122, "h4": 86, "novideo": 66}
    assert M.ModelConfig().future_frames == (1, 3, 5, 7, 9, 11, 13, 15)
    assert M.ModelConfig(video_stream=False).future_frames == ()
    assert M.WAM(tiny()).pe.shape[0] == 194


def test_patchify():  # 2
    for C in (16, 8, 32):
        z = torch.randn(3, C, 8, 8)
        tok = M.patchify(z)
        assert tok.shape == (3, 16, 4 * C)
        assert torch.equal(M.unpatchify(tok), z)
        for i in (0, 5, 15):
            h, w = i // 4, i % 4
            cell = z[:, :, 2 * h : 2 * h + 2, 2 * w : 2 * w + 2]  # (B, c, ph, pw) → channels (c ph pw)
            assert torch.equal(tok[:, i], cell.reshape(3, 4 * C))


def test_param_count():  # 3: the sensor Token's Linear(1, d) replaces the State Token's Linear(5, d)
    assert M.n_params(M.WAM(M.ModelConfig())) == 8_228_864
    assert M.n_params(L.LegacyWAM(M.ModelConfig())) == 8_229_888  # wam-v1's count


@pytest.mark.parametrize("kw", [{}, {"video_stream": False}, {"horizon": 8}, {"future_stride": 1},
                                {"latent_channels": 8}])
def test_zero_init_heads(kw):  # 4
    cfg = tiny(**kw)
    m = M.WAM(cfg)
    v_z, v_a = m(*inputs(cfg))
    assert v_a.shape == (2, cfg.horizon, 2) and torch.equal(v_a, torch.zeros_like(v_a))
    if cfg.video_stream:
        assert v_z.shape == (2, cfg.n_future, cfg.latent_channels, 8, 8) and torch.equal(v_z, torch.zeros_like(v_z))
    else:
        assert v_z is None


def test_config_validation():  # 5
    bad = [{"objective": "regression"}, {"video_loss_weight": 0.0}, {"horizon": 12}, {"future_stride": 3},
           {"d": 96}, {"objective": "diffusion"}, {"p_uncond": 1.0}, {"latent_channels": 0}]
    for kw in bad:
        with pytest.raises(ValueError):
            M.ModelConfig(**kw)
    M.ModelConfig(objective="regression", video_stream=False)
    M.ModelConfig(video_stream=False, video_loss_weight=0.0)
    with pytest.raises(ValueError, match="unknown"):
        M.ModelConfig.from_dict({"nope": 1})
    cfg = M.ModelConfig(horizon=8, latent_channels=32)
    assert M.ModelConfig.from_dict(cfg.to_dict()) == cfg
    v1 = {k: v for k, v in M.ModelConfig().to_dict().items() if k != "latent_channels"}  # a v1 card's config
    assert M.ModelConfig.from_dict(v1).latent_channels == 16


def test_latent_channels():
    cfg = tiny(latent_channels=8)
    assert cfg.patch_dim == 32 and cfg.latent_shape == (8, 8, 8)
    m = randomised(cfg)
    assert m.frame_in.in_features == 32 and m.fut_out.lin.out_features == 32
    with torch.no_grad():
        v_z, v_a = m(*inputs(cfg))
    assert v_z.shape == (2, 8, 8, 8, 8) and v_a.shape == (2, 16, 2)
    with pytest.raises(ValueError, match="obs_z"):
        m(*inputs(tiny()))  # 16-channel Latents into an 8-channel WAM


def test_observation_inputs():
    cfg = tiny()
    m = randomised(cfg)
    obs, speed, instr, fut, act, t = inputs(cfg)
    with torch.no_grad():
        base = m(obs, speed, instr, fut, act, t)[1]
        for i in range(3):  # every observed Frame and the Speed reading reach the actions
            o = obs.clone()
            o[:, i] += 1.0
            assert not torch.allclose(m(o, speed, instr, fut, act, t)[1], base)
        assert not torch.allclose(m(obs, speed + 1.0, instr, fut, act, t)[1], base)
    assert "sensor_in" in dict(m.named_children()) and "state_in" not in dict(m.named_children())
    assert set(m.mods) == {"obs", "sensor", "instr", "fut", "act"}
    with pytest.raises(ValueError, match="obs_z"):
        m(obs[:, -1], speed, instr, fut, act, t)  # a single Frame is the legacy input
    with pytest.raises(ValueError, match="speed"):
        m(obs, speed[:, None].expand(2, 5), instr, fut, act, t)


def test_rope_relative():  # 6
    cfg = tiny()
    m = randomised(cfg)
    with torch.no_grad():
        x, vec, mod = m.embed(*inputs(cfg))
        a = m.trunk(x, mod)
        ids = M.position_ids(cfg)
        ids[:, 0] += 7
        b = m.trunk(x, mod, M.rope_freqs(ids))
        ids[:, 1] += 3  # a common shift on any axis
        c = m.trunk(x, mod, M.rope_freqs(ids))
    assert not torch.equal(a, torch.zeros_like(a))
    assert torch.allclose(a, b, atol=1e-4) and torch.allclose(a, c, atol=1e-4)


def test_token_permutation():  # 7
    cfg = tiny()
    m = randomised(cfg)
    perm = torch.randperm(cfg.n_tokens, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        x, vec, mod = m.embed(*inputs(cfg))
        out = m.trunk(x, mod)
        out_p = m.trunk(x[:, perm], tuple(t[:, perm] for t in mod), m.pe[perm])
    assert torch.allclose(out[:, perm], out_p, atol=1e-5)


def test_legacy_network():  # the v1 layout lives on in wam.legacy (world v2 SPEC §10.4)
    cfg = tiny()
    m = randomised(cfg, cls=L.LegacyWAM)
    ids = m.position_ids()
    assert ids.shape == (162, 3) and m.n_tokens == 162
    rows = [(0, i // 4, i % 4) for i in range(16)] + [(0, 0, 0), (0, 0, 0)]
    rows += [(k, i // 4, i % 4) for k in range(2, 17, 2) for i in range(16)]
    rows += [(k, 0, 0) for k in range(1, 17)]
    assert ids.tolist() == [list(r) for r in rows]
    assert set(m.mods) == set(L.STREAMS) and "state_in" in dict(m.named_children())
    assert "sensor_in" not in dict(m.named_children())
    with torch.no_grad():
        v_z, v_a = m(*legacy_inputs(cfg))
    assert v_z.shape == (2, 8, 16, 8, 8) and v_a.shape == (2, 16, 2)
    with pytest.raises(ValueError, match="obs must be"):
        m(*inputs(cfg))  # three observed Frames are the v2 input
    with pytest.raises(ValueError, match="16-channel"):
        L.LegacyWAM(tiny(latent_channels=8))
