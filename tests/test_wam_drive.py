"""Closed loop: Drivers and privilege, Scheme, noise entry, Stress conditions, v2 sets and the Pace ratio
(Step 9 SPEC §12; world v2 SPEC §12, §15)."""

import math
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from toycar.dataset import (CLOSED_LOOP_TRACK_BLOCK, LOOK_BLOCKS, LOOK_SEED_OFFSET, PROBES,  # noqa: E402
                            TRACK_BLOCKS, sample_render_params)
from toycar.env import CarEnv  # noqa: E402
from toycar.expert import ExpertParams, recoverable, run_episode  # noqa: E402
from toycar.look import LookSpec, heldout_probe, probe_look, sample_look  # noqa: E402
from toycar.observe import OBS_OFFSETS, Observation, pre_history, speed_reading  # noqa: E402
from toycar.render import render  # noqa: E402
from toycar.track import V1_TRACK, WIDE_FORK, Track, draw_track  # noqa: E402
from wam import compressor as C  # noqa: E402
from wam import drive as D  # noqa: E402
from wam import flow as Fl  # noqa: E402
from wam import legacy as L  # noqa: E402
from wam import model as M  # noqa: E402
from wam import policy as P  # noqa: E402
from wam import closedloop as CL  # noqa: E402
from wam.closedloop import episode_specs  # noqa: E402
from wam.policy import ActResult  # noqa: E402

TINY = {"d": 64, "depth": 2}


def _randomise(m):
    torch.manual_seed(0)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.1)
    return m


def tiny_policy(root, **kw):
    """A tiny Policy on the Observation (a Learned Driver once wrapped)."""
    return P.Policy(_randomise(M.WAM(M.ModelConfig(**TINY, **kw))), C.load("vae-v1", "cpu", root=root))


def tiny_legacy(root, **kw):
    """A tiny LegacyPolicy (the wam-v1 shape): a privileged Driver once wrapped."""
    return P.LegacyPolicy(_randomise(L.LegacyWAM(M.ModelConfig(**TINY, **kw))), C.load("vae-v1", "cpu", root=root))


def same_records(a, b) -> bool:
    for ra, rb in zip(a, b, strict=True):
        if ra.score != rb.score or ra.push_ticks != rb.push_ticks or ra.crash_tick != rb.crash_tick:
            return False
        for f in ("x", "y", "theta", "v", "action_driver", "action_exec", "dist_m", "selected", "branch"):
            if not np.array_equal(getattr(ra, f), getattr(rb, f)):
                return False
        if [t for t, *_ in ra.replans] != [t for t, *_ in rb.replans]:
            return False
        if not all(np.array_equal(x[1], y[1]) for x, y in zip(ra.replans, rb.replans)):
            return False
    return True


def test_expert_parity():
    specs = episode_specs("gate", 12, world="v1")  # v1 sets: the Step 2 recording rule on the v1 Track
    for params in (ExpertParams(), D.CLEAN):
        recs = D.run_episodes(D.ExpertDriver(params), specs, shadow_expert=False, max_steps=300)
        for sp, r in zip(specs, recs):
            want, _ = run_episode(sp.seed, sp.instruction, sp.direction, params, env=CarEnv(max_steps=300))
            assert r.score == want


@pytest.mark.parametrize("make", [tiny_policy, tiny_legacy])
def test_batch_independence(tiny_root, make):
    pol = make(tiny_root)
    specs = episode_specs("dev", 6)
    a = D.run_episodes(D.PolicyDriver(pol), specs, batch=6, max_steps=24)
    b = D.run_episodes(D.PolicyDriver(pol), specs, batch=1, max_steps=24)
    c = D.run_episodes(D.PolicyDriver(pol), specs, batch=6, max_steps=24)
    assert same_records(a, c)  # deterministic
    # Noise is per row, so batching changes nothing but float rounding in batched matmuls (≈ 1e-7)
    for ra, rb in zip(a, b):
        assert replace(ra.score, progress_m=0.0) == replace(rb.score, progress_m=0.0)
        assert math.isclose(ra.score.progress_m, rb.score.progress_m, abs_tol=1e-5)
        assert [t for t, *_ in ra.replans] == [t for t, *_ in rb.replans]
        assert (ra.selected == rb.selected).all()
        assert np.allclose(ra.action_driver, rb.action_driver, atol=1e-5)
        assert np.allclose(ra.x, rb.x, atol=1e-5) and np.allclose(ra.y, rb.y, atol=1e-5)
    assert all(len(r.replans) == r.steps for r in a)  # default execute_k = 1


def test_noise_offset_redraws_repeatably(tiny_root):
    pol = tiny_policy(tiny_root)
    specs = episode_specs("dev", 6)[:3]
    a = D.run_episodes(D.PolicyDriver(pol), specs, max_steps=24)
    b = D.run_episodes(D.PolicyDriver(pol, noise_offset=1), specs, max_steps=24)
    c = D.run_episodes(D.PolicyDriver(pol, noise_offset=1), specs, max_steps=24)
    assert same_records(b, c)  # another draw, still repeatable
    assert not all(ra.action_driver.shape == rb.action_driver.shape and np.allclose(ra.action_driver, rb.action_driver)
                   for ra, rb in zip(a, b))
    assert all(r.ms_per_replan is not None and np.isfinite(r.expert_steer).all() for r in a)


class StubPolicy:
    """Counts `act` calls; returns zero Chunks of shape (B, N, H, 2)."""

    legacy = privileged = False

    def __init__(self, cfg):
        self.config = cfg
        self.horizon = cfg.horizon
        self.name, self.source = "stub", None
        self.calls = []

    def act(self, obs, *, n_samples=1, noise=None, seed=None, return_latents=False, **kw):
        B = len(obs)
        assert obs.frames.shape == (B, 3, 64, 64, 3) and obs.speed.shape == (B,) and "state_features" not in kw
        assert noise is not None and noise[1].shape == (B * n_samples, self.horizon, 2)
        self.calls.append(B)
        a = np.zeros((B, n_samples, self.horizon, 2), np.float32)
        a[..., 1] = 0.3  # some throttle, so the car moves
        return ActResult(a, None, np.zeros(0))


@pytest.mark.parametrize("k", [1, 4])
def test_scheme_replan_ticks(k):
    stub = StubPolicy(M.ModelConfig(**TINY, video_stream=False))
    specs = episode_specs("dev", 6)
    recs = D.run_episodes(D.PolicyDriver(stub, D.Scheme(execute_k=k)), specs, max_steps=20)
    for r in recs:
        assert [t for t, *_ in r.replans] == list(range(0, r.steps, k))
        assert ((r.selected >= 0) == np.isin(np.arange(r.steps), np.arange(0, r.steps, k))).all()
    assert sum(stub.calls) == sum(len(r.replans) for r in recs)
    with pytest.raises(ValueError):
        D.PolicyDriver(stub, D.Scheme(execute_k=17))
    with pytest.raises(ValueError):
        D.Scheme(execute_k=0)
    with pytest.raises(ValueError):
        D.Scheme(select="mean")


def test_coherence_select():
    H, k, rho = 16, 4, 0.9
    prev = np.zeros((H, 2))
    prev[k:, 0] = 1.0  # the overlap the next Chunk should continue
    c = np.zeros((3, H, 2))
    c[1, :, 0] = 1.0  # perfect continuation
    c[2, :, 0] = 1.0
    c[2, 0, 0] = 0.0  # off at τ = 0 (weight 1)
    assert D.select_chunk(c, prev, k, "coherence", rho) == 1
    # ρ weighting: an error at τ = 0 costs more than the same error at τ = 5
    c2 = np.ones((2, H, 2))
    c2[..., 1] = 0
    c2[0, 0, 0] = 0.0
    c2[1, 5, 0] = 0.0
    assert D.select_chunk(c2, prev, k, "coherence", rho) == 1
    # only the overlap H − k counts: differences after it are ignored
    c3 = np.ones((2, H, 2))
    c3[..., 1] = 0
    c3[0, H - k:, 0] = 5.0
    c3[1, 0, 0] = 0.9
    assert D.select_chunk(c3, prev, k, "coherence", rho) == 0
    assert D.select_chunk(np.ones((3, H, 2)), prev, k, "coherence", rho) == 0  # ties → lowest index
    assert D.select_chunk(c, None, k, "coherence", rho) == 0  # first replan → sample 0
    assert D.select_chunk(c, prev, k, "first", rho) == 0
    assert D.select_chunk(c, prev, H, "coherence", rho) == 0  # no overlap


def test_regression_single_sample(tiny_root):
    pol = tiny_policy(tiny_root, video_stream=False, objective="regression")
    drv = D.PolicyDriver(pol, D.Scheme(n_samples=4, cfg_action=2.0), keep_candidates=True)
    assert drv.scheme.n_samples == 1 and drv.scheme.cfg_action == 1.0
    recs = D.run_episodes(drv, episode_specs("dev", 6), max_steps=5)
    assert all(len(c) == 1 for c in drv.last_candidates.values())
    assert all((r.selected == 0).all() for r in recs)


def test_noise_entry(tiny_root):
    pol = tiny_legacy(tiny_root)
    rng = np.random.default_rng(0)
    fr = rng.integers(0, 256, (2, 64, 64, 3), dtype=np.uint8)
    st = rng.standard_normal((2, 5)).astype(np.float32)
    ob = Observation(np.repeat(fr[:, None], 3, 1), np.zeros(2, np.float32), np.array([0, 2]))
    noise = Fl.initial_noise(pol.config, 6, torch.Generator().manual_seed(11))
    a = pol.act(ob, state_features=st, n_samples=3, n_steps=3, seed=11).actions
    b = pol.act(ob, state_features=st, n_samples=3, n_steps=3, noise=noise).actions
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        pol.act(ob, state_features=st, n_samples=3, seed=11, noise=noise)
    with pytest.raises(ValueError):
        pol.act(ob, state_features=st, n_samples=2, noise=noise)  # 4 rows, noise for 6
    obs = pol.encoder.encode(torch.from_numpy(fr))
    sti, ins = torch.from_numpy(st), torch.tensor([0, 2])
    nz = Fl.initial_noise(pol.config, 2, torch.Generator().manual_seed(3))
    z1, a1 = Fl.sample(pol.model, pol.config, obs, sti, ins, n_steps=2, generator=torch.Generator().manual_seed(3))
    z2, a2 = Fl.sample(pol.model, pol.config, obs, sti, ins, n_steps=2, noise=nz)
    assert torch.equal(a1, a2) and torch.equal(z1, z2)
    with pytest.raises(ValueError):
        Fl.sample(pol.model, pol.config, obs, sti, ins, generator=torch.Generator(), noise=nz)
    with pytest.raises(ValueError):
        Fl.sample(pol.model, pol.config, obs, sti, ins, noise=(nz[0], nz[1][:, :8]))
    with pytest.raises(ValueError):
        Fl.sample(pol.model, pol.config, obs, sti, ins, noise=(None, nz[1]))


def test_conditions_v1(monkeypatch):
    seed = 9_200_003
    sp = CL.episode_spec("robustness", 3, "brown_grass", "v1")
    assert sp.seed == seed and sp.world == "v1"
    env, _, _ = D.reset_env(sp)
    jit = sample_render_params(seed)
    assert env.render_params == PROBES["brown_grass"].apply(jit)
    assert env.render_params.grass == (120, 100, 50) and env.render_params.road == jit.road
    env, _, _ = D.reset_env(CL.episode_spec("robustness", 3, "none", "v1"))
    assert env.render_params == jit and env.track.spec.name == "v1"
    env, _, _ = D.reset_env(CL.episode_spec("robustness", 3, "wide_fork", "v1"))
    assert env.track.spec.name == "wide_fork" and env.track.spec.bulge_m == 7.0
    with pytest.raises(ValueError):
        D.reset_env(replace(sp, condition="rain"))
    with pytest.raises(ValueError):
        D.reset_env(replace(sp, condition="heldout_look"))  # a v2 condition
    with pytest.raises(ValueError):
        D.reset_env(D.EpisodeSpec(seed, "outer", "cw", world="v1"))  # no Track spec / Look

    # offset_start: within ranges and deterministic
    for spec in episode_specs("robustness", 12, "offset_start", "v1"):
        env, s, i = D.reset_env(spec)
        env2, s2, _ = D.reset_env(spec)
        assert s == s2
        route = spec.instruction if spec.instruction != "any" else None
        dists = [env.track.route(b).project(s.x, s.y).distance_m for b in ([route] if route else ["outer", "inner"])]
        assert any(1.0 - 1e-6 <= d <= 1.5 + 1e-6 for d in dists), dists
        assert 0.0 <= s.v <= 6.0 and i.direction == spec.direction

    # redrawn when invalid: the first draw is rejected → a different, valid start
    spec = episode_specs("robustness", 6, "offset_start", "v1")[0]
    _, s_first, _ = D.reset_env(spec)
    calls = {"n": 0}
    orig = CarEnv.reset

    def flaky(self, *a, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("invalid start")
        return orig(self, *a, **kw)

    monkeypatch.setattr(CarEnv, "reset", flaky)
    _, s_redrawn, _ = D.reset_env(spec)
    monkeypatch.undo()
    assert calls["n"] >= 2 and s_redrawn != s_first

    # Push: exactly on Ticks [60 + 60m, 68 + 60m), signs from [seed, 4]
    specs = episode_specs("robustness", 6, "push", "v1")
    recs = D.run_episodes(D.ExpertDriver(), specs, shadow_expert=False, max_steps=200)
    for sp, r in zip(specs, recs):
        assert not r.score.crashed
        assert r.push_ticks == [60, 120, 180]
        rng = np.random.default_rng([sp.seed, 4])
        want_sign = {p: float(rng.choice([-1, 1])) for p in r.push_ticks}
        on = np.zeros(r.steps, bool)
        for p in r.push_ticks:
            on[p:p + 8] = True
        diff = r.action_exec[:, 0] - r.action_driver[:, 0]
        assert (diff[~on] == 0).all() and (r.action_exec[:, 1] == r.action_driver[:, 1]).all()
        for p in r.push_ticks:
            d = diff[p:p + 8]
            unclipped = np.abs(r.action_driver[p:p + 8, 0] + want_sign[p] * 0.4) <= 1
            assert np.allclose(d[unclipped], want_sign[p] * 0.4)
    strong = D.run_episodes(D.ExpertDriver(), specs[:1], shadow_expert=False, max_steps=70)[0]
    d = strong.action_exec[60:68, 0] - strong.action_driver[60:68, 0]
    assert np.isclose(np.abs(d).max(), 0.4)
    st2 = D.run_episodes(D.ExpertDriver(), [replace(specs[0], condition="push_strong")], shadow_expert=False,
                         max_steps=70)[0]
    assert np.isclose(np.abs(st2.action_exec[60:68, 0] - st2.action_driver[60:68, 0]).max(), 0.5)
    assert math.isclose(D.PUSH_AMP["push_strong"], 0.5)


def test_v2_sets():
    """Seeds, Track sub-blocks, Looks and Recoverable starts of the v2 sets (world v2 SPEC §12.2)."""
    blocks = {"dev": (9_010_000, CLOSED_LOOP_TRACK_BLOCK), "gate": (9_100_000, CLOSED_LOOP_TRACK_BLOCK + 100_000_000),
              "robustness": (9_200_000, CLOSED_LOOP_TRACK_BLOCK + 200_000_000)}
    assert {k: v[1] for k, v in CL.V2_SETS.items()} == {"dev": 1000, "gate": 120, "robustness": 60}
    for name, (first, block) in blocks.items():
        for k in (0, 7):
            sp = CL.episode_spec(name, k)
            assert sp.seed == first + k and sp.world == "v2" and sp.condition == "none"
            assert sp.track_spec == draw_track(block, k) and sp.track_spec.generator == "ff-1"
            assert sp.look == sample_look(first + k + LOOK_SEED_OFFSET) and isinstance(sp.look, LookSpec)
            assert (sp.instruction, sp.direction) == CL.COMBINATIONS[k % 6]
    g = episode_specs("gate", 12)
    assert len({s.track_spec for s in g}) == 12  # one Track per gate episode
    with pytest.raises(ValueError):
        CL.episode_spec("gate", 120)
    with pytest.raises(ValueError):
        episode_specs("dev", 1002)
    with pytest.raises(ValueError):
        CL.episode_spec("gate", 0, "rain")

    # robustness conditions: paired on one Track sub-block; each changes the Track or the Look only
    k = 4
    base = CL.episode_spec("robustness", k)
    look_seed = base.seed + LOOK_SEED_OFFSET
    for cond in D.V2_SELECTABLE:
        sp = CL.episode_spec("robustness", k, cond)
        assert (sp.seed, sp.instruction, sp.direction, sp.condition) == (base.seed, base.instruction, base.direction,
                                                                         cond)
        want_track = {"train_tracks": draw_track(TRACK_BLOCKS["train"], k), "v1_track": V1_TRACK,
                      "wide_fork": WIDE_FORK}.get(cond, base.track_spec)
        assert sp.track_spec == want_track, cond
        if cond == "heldout_look":
            assert sp.look == probe_look(heldout_probe(look_seed), base.look, Track.of(base.track_spec))
            assert sp.look.probe is not None
        elif cond == "train_tracks":
            assert sp.look == sample_look(LOOK_BLOCKS["train"] + k)
        elif cond in D.COLOUR_CONDITIONS:
            assert sp.look != base.look and sp.look.probe is None
        else:
            assert sp.look == base.look, cond

    # starts are Recoverable; offset starts too, and stay deterministic
    for sp in episode_specs("robustness", 6) + episode_specs("robustness", 6, "offset_start"):
        env, s, i = D.reset_env(sp)
        assert recoverable(env.track)(s, i.direction), sp
        assert D.reset_env(sp)[1] == s
        assert env.track.spec == sp.track_spec and env.look == sp.look

    # JSON round trip of the spec, Track spec and Look included (episodes.jsonl)
    for sp in (base, CL.episode_spec("robustness", k, "heldout_look"), CL.episode_spec("gate", 3, "blue_car", "v1")):
        assert D.spec_from_json(D.spec_json(sp)) == sp


def test_slow_v_cap():
    sab = D.SaboteurDriver("slow")
    v1, v2 = CL.episode_spec("gate", 0, world="v1"), CL.episode_spec("gate", 0)
    assert sab._params(v1).v_cap == 5.0 and sab._params(v2).v_cap == 4.5
    assert D.SaboteurDriver("zero-steer")._params(v2) == D.CLEAN


class SpyDriver:
    """A Learned Driver that records what it is given."""

    name, privileged, needs_frames = "spy", False, True

    def reset(self, specs, envs, states, infos, observers):
        self.reset_args = (specs, envs, states, infos, observers)
        self.obs, self.priv = [], []

    def act(self, rows, tick, obs, privileged):
        self.obs.append((tick, list(rows), obs))
        self.priv.append(privileged)
        out = np.zeros((len(rows), 2))
        out[:, 1] = 0.3
        return out


def test_privilege(tiny_root):
    """A Learned Driver gets PublicSpecs and None in reset, privileged=None in act (world v2 SPEC §16 check 7);
    the Observations are the Observer's: Frames at t − 6, t − 3, t with the Pre-history, and the Speed reading."""
    specs = episode_specs("dev", 6)
    spy = SpyDriver()
    recs = D.run_episodes(spy, specs, max_steps=12)
    pspecs, envs, states, infos, observers = spy.reset_args
    assert envs is None and states is None and infos is None and len(observers) == 6
    assert all(type(p) is D.PublicSpec for p in pspecs)
    assert [(p.seed, p.instruction) for p in pspecs] == [(s.seed, s.instruction) for s in specs]
    assert all(p is None for p in spy.priv)
    for tick, rows, obs in spy.obs:
        assert isinstance(obs, Observation) and len(obs) == len(rows)
        for b, j in enumerate(rows):
            r, sp = recs[j], specs[j]
            track = Track.of(sp.track_spec)
            from toycar.state import State
            s0 = State(r.x[0], r.y[0], r.theta[0], r.v[0])
            for o, f in zip(OBS_OFFSETS, obs.frames[b]):
                t = tick + o
                st = State(r.x[t], r.y[t], r.theta[t], r.v[t]) if t >= 0 else pre_history(s0, -t)
                assert np.array_equal(f, render(st, track, sp.look)), (j, tick, o)
            assert obs.speed[b] == speed_reading(r.v[tick], sp.seed, tick)
            assert obs.instruction[b] == ["outer", "inner", "any"].index(sp.instruction)

    # PolicyDriver: privileged only around a LegacyPolicy
    assert not D.PolicyDriver(tiny_policy(tiny_root)).privileged
    assert D.PolicyDriver(tiny_legacy(tiny_root)).privileged
    for drv in (D.ExpertDriver(), D.SaboteurDriver("slow")):
        assert drv.privileged


def test_record_fields():
    """lateral / relative heading / curvature per Tick, progress_m, the spec's Track and Look (SPEC §12.5)."""
    specs = episode_specs("gate", 6)
    for sp, r in zip(specs, D.run_episodes(D.ExpertDriver(), specs, shadow_expert=False, max_steps=120)):
        assert r.track_spec == sp.track_spec and r.look == sp.look
        assert r.lateral_m.shape == r.rel_heading.shape == r.curvature.shape == (r.steps + 1,)
        assert np.allclose(np.abs(r.lateral_m[1:]), r.dist_m, atol=1e-9)
        assert math.isclose(abs(r.lateral_m[0]), r.dist0_m, abs_tol=1e-9)
        assert r.progress_m == r.score.progress_m and r.progress_m > 0
        assert np.abs(r.rel_heading).max() < math.pi / 4  # travel = the Direction (ccw not off by π)
        assert np.median(np.abs(r.rel_heading)) < math.radians(5)  # the clean Expert follows the road
        assert (r.curvature != 0).any() and (r.curvature == 0).any()


def test_pace_ratio():
    """Driver progress / clean-Expert progress per EpisodeSpec, mean over episodes; a crashed episode counts with
    the progress it made before the Crash (world v2 SPEC §12.3)."""
    specs = episode_specs("gate", 6)
    ref = D.run_episodes(D.ExpertDriver(), specs, shadow_expert=False, max_steps=150)
    sab = D.run_episodes(D.SaboteurDriver("zero-steer"), specs, shadow_expert=False, max_steps=150)
    assert any(r.score.crashed for r in sab)
    p = CL.pace_ratio(sab, ref)
    want = np.mean([s.progress_m / e.progress_m for s, e in zip(sab, ref)])
    assert p["pace_n"] == 6 and math.isclose(p["pace_ratio"], want)
    for s in sab:
        if s.score.crashed:
            assert s.progress_m == s.score.progress_m and s.steps < 150  # progress up to the Crash
    assert CL.pace_ratio(ref, ref)["pace_ratio"] == 1.0
    assert CL.pace_ratio(sab, None)["pace_ratio"] is None
    with pytest.raises(ValueError):
        CL.pace_ratio(sab, ref[:3])
