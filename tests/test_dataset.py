"""Dataset v2: recording, reader, Displaced Frames, eval picks, Windows, background disk cache, v1 data
through the same code, and the CLI (world v2 SPEC §7, §15)."""

import json
import math
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

from toycar import RenderParams, State, Track, render, step_state
from toycar import dataset as D
from toycar.expert import INSTRUCTIONS, Expert, ExpertAction
from toycar.look import LOOK_PROBES, V1_COLOUR_PROBES, LookSpec, lift_render_params, sample_look, v1_probe
from toycar.observe import OBS_OFFSETS, pre_history, speed_reading
from toycar.render import Background
from toycar.track import V1_TRACK, TrackSpec, draw_track, relative_labels

from conftest import TINY_V2_EPISODES as SMALL
from conftest import TINY_V2_LENGTH as LENGTH

REPO = Path(__file__).resolve().parents[1]
PER_TICK = {
    "states": ((LENGTH + 1, 4), np.float64), "clean": ((LENGTH, 2), np.float32),
    "executed": ((LENGTH, 2), np.float32), "perturbed": ((LENGTH,), np.bool_),
    "planned_branch": ((LENGTH,), np.int8), "station_m": ((LENGTH + 1,), np.float32),
    "branch": ((LENGTH + 1,), np.int8),
}
ARRAYS = {
    **PER_TICK,
    "k": ((), np.int32), "seed": ((), np.int64), "track_seed": ((), np.int64), "look_seed": ((), np.int64),
    "instruction": ((), np.int8), "direction": ((), np.int8), "start_route": ((), np.int8),
    "length": ((), np.int32), "start_redraws": ((), np.int16), "frames_sha256": ((), np.dtype("<U64")),
}
V1_SMALL = {"train": 2, "val": 2, "test": 1}
V1_LENGTH = 30


@pytest.fixture(scope="module")
def small(tiny_v2):
    return tiny_v2


@pytest.fixture(scope="module")
def ds(small):
    return D.open_dataset(small)


@pytest.fixture(scope="module")
def v1(tmp_path_factory):
    return D.record(tmp_path_factory.mktemp("v1") / "v1", episodes=V1_SMALL, length=V1_LENGTH, workers=1,
                    format_version=1)


def _load(path, split):
    with np.load(path / f"{split}.npz", allow_pickle=False) as z:
        return {n: z[n] for n in z.files}


def _specs(path, split):
    return [json.loads(line) for line in (path / f"{split}_specs.jsonl").read_text().splitlines()]


def _st(row) -> State:
    return State(*(float(v) for v in row))


# -- recording -----------------------------------------------------------------------------------
def test_constants():
    assert D.FORMAT_VERSION == 2 and D.DEFAULT_DIR == Path("data/step3-v2")
    assert D.LOOK_BLOCKS == {"train": 11_000_000, "val": 12_000_000, "test": 13_000_000}
    assert all(D.LOOK_BLOCKS[sp] == D.SEED_BLOCKS[sp] + D.LOOK_SEED_OFFSET for sp in D.SPLITS)
    assert D.TRACK_STRIDE == 100_000 and D.EVAL_PICKS == 4096
    assert D.EVAL_PICK_STREAMS == {"heldout_cells": 10, "train_cells": 11}
    assert D.KEYBOARD_TRACK_BLOCK == 9_900_000_000
    assert set(D.SOURCE_FILES) == {"render.py", "track.py", "look.py", "physics.py", "env.py", "expert.py", "observe.py"}


def test_record_layout(small):
    names = sorted(p.name for p in small.iterdir() if p.is_file())
    assert names == ["manifest.json", "test.npz", "test_specs.jsonl", "train.npz", "train_specs.jsonl",
                     "val.npz", "val_specs.jsonl"]
    for sp in D.SPLITS:
        a = _load(small, sp)
        E = SMALL[sp]
        assert set(a) == set(ARRAYS)
        for name, (shape, dtype) in ARRAYS.items():
            assert a[name].shape == (E, *shape), name
            assert a[name].dtype == dtype, name
        assert (a["seed"] == D.SEED_BLOCKS[sp] + np.arange(E)).all()
        assert (a["look_seed"] == D.LOOK_BLOCKS[sp] + np.arange(E)).all()
        assert (a["k"] == np.arange(E)).all() and (a["length"] == LENGTH).all()
        specs = _specs(small, sp)
        assert len(specs) == E
        for k in range(E):
            ins, d = D.COMBINATIONS[k % 6]
            assert INSTRUCTIONS[a["instruction"][k]] == ins and D.DIRECTIONS[a["direction"][k]] == d
            assert (a["start_route"][k] == -1) == (ins == "any")
            sd = specs[k]
            assert set(sd) == {"track", "looks"}
            spec = TrackSpec.from_json(sd["track"])
            assert spec == draw_track(D.TRACK_BLOCKS[sp], k) and spec.seed == a["track_seed"][k]
            assert D.TRACK_BLOCKS[sp] + k * D.TRACK_STRIDE <= spec.seed < D.TRACK_BLOCKS[sp] + (k + 1) * D.TRACK_STRIDE
            assert set(sd["looks"]) == {"train", *LOOK_PROBES, "heldout"}
            assert sd["looks"]["heldout"] in LOOK_PROBES
            assert LookSpec.from_json(sd["looks"]["train"]) == sample_look(int(a["look_seed"][k]))
            for p in LOOK_PROBES:
                assert sd["looks"][p]["probe"] == p
    m = json.loads((small / "manifest.json").read_text())
    for key in ["format_version", "toycar_version", "python_version", "numpy_version", "platform", "created",
                "git_commit", "git_dirty", "source_sha256", "episode_ticks", "episodes", "seed_blocks",
                "track_blocks", "look_blocks", "track_stride", "generator_version", "gen_config",
                "look_sampler_version", "combinations", "start_rule", "expert_params", "eval_pick_streams",
                "displacement", "speed_sensor", "summary"]:
        assert key in m, key
    for gone in ("track_params", "render_defaults", "colour_jitter"):
        assert gone not in m
    assert m["format_version"] == 2 and m["episode_ticks"] == LENGTH and m["episodes"] == SMALL
    assert set(m["source_sha256"]) == set(D.SOURCE_FILES)
    assert m["generator_version"] == "ff-1" and m["look_sampler_version"] == "look-1"
    assert m["start_rule"]["accept"] == "recoverable"
    assert m["displacement"] == {"lateral_m": 2.0, "heading_deg": 30.0, "stream": "[seed, tick, 6]"}
    assert m["speed_sensor"]["streams"] == ["[seed, 7]", "[seed, tick, 8]"]
    s = m["summary"]
    for key in ["splits", "combinations", "any_outer_fraction", "perturbed_fraction", "approaches_section_fraction",
                "tracks"]:
        assert key in s
    tr = s["tracks"]
    assert set(tr["splits"]) == set(D.SPLITS) and tr["splits"]["val"]["track_attempts"]["max"] >= 1
    assert sum(tr["heldout_probes"].values()) == sum(SMALL.values()) == sum(tr["corners_k"].values())
    assert sum(tr["route_length_m"]["counts"]) == sum(SMALL.values()) and 0 <= tr["concave_share"] <= 1


def test_record_deterministic(small, tmp_path):
    one = D.record(tmp_path / "one", episodes=SMALL, length=LENGTH, workers=1)
    for sp in D.SPLITS:
        assert (small / f"{sp}.npz").read_bytes() == (one / f"{sp}.npz").read_bytes(), sp
        assert (small / f"{sp}_specs.jsonl").read_bytes() == (one / f"{sp}_specs.jsonl").read_bytes(), sp


def test_record_atomic_and_force(tmp_path, monkeypatch):
    out = tmp_path / "ds"
    tiny = {"train": 2, "val": 1, "test": 1}
    D.record(out, episodes=tiny, length=10, workers=1)
    with pytest.raises(FileExistsError):
        D.record(out, episodes=tiny, length=10, workers=1)

    real = D._record_episode
    calls = {"n": 0}

    def flaky(job):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyError("injected")
        return real(job)

    monkeypatch.setattr(D, "_record_episode", flaky)
    fresh = tmp_path / "fresh"
    with pytest.raises(KeyError):
        D.record(fresh, episodes=tiny, length=10, workers=1)
    assert not fresh.exists() and not (tmp_path / "fresh.tmp").exists()
    calls["n"] = 0
    before = (out / "train_specs.jsonl").read_bytes()
    with pytest.raises(KeyError):
        D.record(out, episodes=tiny, length=10, workers=1, force=True)
    assert (out / "train_specs.jsonl").read_bytes() == before and not (tmp_path / "ds.tmp").exists()

    monkeypatch.setattr(D, "_record_episode", real)
    D.record(out, episodes={"train": 3, "val": 1, "test": 1}, length=10, workers=1, force=True)
    assert len(_load(out, "train")["k"]) == 3 and len(_specs(out, "train")) == 3
    with pytest.raises(ValueError, match="format_version"):
        D.record(tmp_path / "bad", episodes=tiny, length=10, format_version=3)


def test_crash_aborts(tmp_path, monkeypatch):
    def into_grass(self, state, info):
        return ExpertAction((1.0, 1.0), (1.0, 1.0), False)

    monkeypatch.setattr(Expert, "act", into_grass)
    out = tmp_path / "crash"
    with pytest.raises(RuntimeError, match=r"seed 1000000\b.*instruction outer, direction cw"):
        D.record(out, episodes={"train": 1, "val": 0, "test": 0}, length=300, workers=1)
    assert not out.exists() and not (tmp_path / "crash.tmp").exists()


def test_episode_replays(ds, small):
    for sp in D.SPLITS:
        es = ds.split(sp)
        specs = _specs(small, sp)
        for i in (0, len(es) - 1):
            ep = es.episode(i)
            res = D._record_episode((sp, ep.k, ep.length))
            for n in PER_TICK:
                assert np.array_equal(res[n], getattr(ep, n)), (sp, i, n)
            assert res["frames_sha256"] == ep.frames_sha256 == es.frames_hash(i)
            assert res["specs"] == specs[i]
            assert ep.track_seed == ep.track_spec.seed and ep.look_seed == ep.seed + D.LOOK_SEED_OFFSET
            assert ep.look == es.look(i) == sample_look(ep.look_seed) and ep.start_redraws == 0
            assert es.track(i) is Track.of(ep.track_spec)


# -- Looks -----------------------------------------------------------------------------------------
def test_look_selection(ds, small):
    es = ds.split("test")
    for i in range(len(es)):
        raw = _specs(small, "test")[i]["looks"]
        assert es.look(i, "heldout") == es.look(i, raw["heldout"]) and es.look(i, "heldout").probe == raw["heldout"]
        for p in LOOK_PROBES:
            assert es.look(i, p) == LookSpec.from_json(raw[p])
        for p in V1_COLOUR_PROBES:
            assert es.look(i, p) == v1_probe(p, es.look(i))
    for bad in ("wide_fork", "nope"):
        with pytest.raises(ValueError):
            es.look(0, bad)
        with pytest.raises(ValueError):
            es.windows(look=bad)
        with pytest.raises(ValueError):
            D.frame_dataset(es, look=bad)
    base = es.frames(0, [0, 5])
    for name in ("heldout", "cyan_car", "dim", "brown_grass"):
        fr = es.frames(0, [0, 5], look=name)
        assert fr.shape == (2, 64, 64, 3) and not np.array_equal(fr, base), name
        s = _st(es.arrays["states"][0, 5])
        assert np.array_equal(fr[1], render(s, es.track(0), es.look(0, name))), name
    w = es.windows(look="heldout", future_frames=(0,))
    item = w[0]
    e, t = int(item["episode"]), int(item["t"])
    assert np.array_equal(item["obs_frames"], es.frames(e, [t - 6, t - 3, t], look="heldout"))
    assert np.array_equal(item["future_frames"][0], es.frames(e, [t + 1], look="heldout")[0])


# -- Windows ---------------------------------------------------------------------------------------
def test_window_layout(ds):
    es = ds.split("train")
    w = es.windows(clean_future=False)
    assert len(w) and (w.index[:, 1] == 0).any()
    for row in [0, *np.linspace(1, len(w) - 1, 5).astype(int)]:
        item = w[int(row)]
        assert "state" not in item and "obs_frame" not in item
        e, t = int(item["episode"]), int(item["t"])
        ep = es.episode(e)
        track, look = es.track(e), es.look(e)
        st = [_st(r) for r in ep.states]
        assert item["obs_frames"].shape == (3, 64, 64, 3) and item["obs_frames"].dtype == np.uint8
        for j, o in enumerate(OBS_OFFSETS):
            s = st[t + o] if t + o >= 0 else pre_history(st[0], -(t + o))
            assert np.array_equal(item["obs_frames"][j], render(s, track, look)), (t, o)
        assert item["speed_reading"].dtype == np.float32
        assert item["speed_reading"] == speed_reading(ep.states[t, 3], ep.seed, t)
        assert np.array_equal(item["state_raw"], ep.states[t])
        rl = relative_labels(track, *ep.states[t, :3], ep.direction)
        assert set(item["labels"]) == {"lateral_m", "rel_heading", "branch", "curvature_ahead"}
        for k in item["labels"]:
            assert item["labels"][k] == getattr(rl, k), k
        assert list(item["future_index"]) == list(range(16))
        for k in range(16):
            assert np.array_equal(item["future_frames"][k], render(st[t + 1 + k], track, look))
            nxt = step_state(st[t + k], [float(x) for x in ep.executed[t + k]])
            assert np.array_equal(item["future_frames"][k], render(nxt, track, look))
            assert np.array_equal(item["actions"][k], ep.clean[t + k])
        assert int(item["seed"]) == ep.seed and int(item["instruction"]) == INSTRUCTIONS.index(ep.instruction)
        assert int(item["direction"]) == D.DIRECTIONS.index(ep.direction)


def test_pre_history_frames(ds):
    es = ds.split("val")
    s0 = _st(es.arrays["states"][1, 0])
    fr = es.frames(1, [-6, -3, -1, 0])
    for j, k in enumerate((6, 3, 1)):
        assert np.array_equal(fr[j], render(pre_history(s0, k), es.track(1), es.look(1)))
    assert np.array_equal(fr[3], render(s0, es.track(1), es.look(1)))
    with pytest.raises(IndexError):
        es.frames(1, [LENGTH + 1])
    with pytest.raises(IndexError):
        es.labels(1, [-1])
    with pytest.raises(IndexError):
        es.speed_reading(1, [-1])


@pytest.mark.parametrize("horizon", [16, 8])
@pytest.mark.parametrize("clean_future", [True, False])
def test_clean_future_filter(ds, horizon, clean_future):
    es = ds.split("train")
    w = es.windows(horizon=horizon, clean_future=clean_future, future_frames=())
    expect = [
        (e, t)
        for e in range(len(es))
        for t in range(LENGTH - horizon + 1)
        if not (clean_future and es.arrays["perturbed"][e, t : t + horizon].any())
    ]
    assert w.index.dtype == np.int32 and w.index.shape == (len(expect), 2)
    assert [tuple(map(int, r)) for r in w.index] == expect
    if clean_future:
        for i in range(0, len(w), 7):
            item = w[i]
            assert np.array_equal(item["executed"], item["actions"]) and not item["perturbed"].any()


def test_future_frames_subset(ds):
    es = ds.split("val")
    w = es.windows(future_frames=(15, 3, 11, 7))
    item = w[0]
    assert item["future_frames"].shape == (4, 64, 64, 3)
    assert list(item["future_index"]) == [3, 7, 11, 15]
    full = es.windows()[0]
    assert np.array_equal(item["future_frames"], full["future_frames"][[3, 7, 11, 15]])
    assert es.windows(future_frames=())[0]["future_frames"].shape == (0, 64, 64, 3)
    for bad in [(16,), (-1,), (3, 3)]:
        with pytest.raises(ValueError):
            es.windows(future_frames=bad)
    for h in (0, LENGTH + 1):
        with pytest.raises(ValueError):
            es.windows(horizon=h)
    with pytest.raises(IndexError):
        w[len(w)]
    with pytest.raises(ValueError):
        ds.split("dev")


def test_section_flags(ds):
    for sp in D.SPLITS:
        es = ds.split(sp)
        w = es.windows(clean_future=False)
        br = es.arrays["branch"]
        for (e, t), appr, ins in zip(w.index, w.approaches_section, w.in_section):
            assert ins == (br[e, t] != -1)
            assert appr == (br[e, t] == -1 and bool((br[e, t + 1 : t + 17] != -1).any()))


def test_eval_subset_fixed(small):
    a = D.open_dataset(small, check=False).split("val").eval_subset(n=40)
    b = D.open_dataset(small, check=False).split("val").eval_subset(n=40)
    assert np.array_equal(a.index, b.index)
    es = D.open_dataset(small, check=False).split("val")
    full = es.windows()
    per_ep = np.bincount(full.index[:, 0], minlength=len(es))
    E = len(es)
    quota = [40 // E + (1 if i < 40 % E else 0) for i in range(E)]
    got = np.bincount(a.index[:, 0], minlength=E)
    assert list(got) == [min(q, int(p)) for q, p in zip(quota, per_ep)]
    assert np.array_equal(es.eval_subset(n=10**6).index, full.index)


# -- Displaced Frames, labels, speed reading, eval picks --------------------------------------------
def test_displaced_frames(ds):
    es = ds.split("val")
    for i in range(len(es)):
        ep = es.episode(i)
        track = es.track(i)
        ticks = [0, 7, LENGTH]
        lab = es.labels(i, ticks, displace=True)
        poses = es.poses(i, ticks, displace=True)
        frames = es.frames(i, ticks, displace=True)
        for j, t in enumerate(ticks):
            rng = np.random.default_rng([ep.seed, t, 6])
            d_lat, d_th = rng.uniform(-2, 2), math.radians(rng.uniform(-30, 30))
            x, y, th, v = ep.states[t]
            assert math.isclose(math.hypot(poses[j, 0] - x, poses[j, 1] - y), abs(d_lat), abs_tol=1e-12)
            name, proj = track.nearest(x, y)
            _, _, phi = track.route(name).pose_at(proj.station_m)
            side = (poses[j, 0] - x) * -math.sin(phi) + (poses[j, 1] - y) * math.cos(phi)  # + = right of cw
            assert math.copysign(1, side) == math.copysign(1, d_lat)
            assert math.isclose(math.remainder(poses[j, 2] - th - d_th, 2 * math.pi), 0, abs_tol=1e-12)
            assert poses[j, 3] == v
            assert (lab["x"][j], lab["y"][j], lab["theta"][j]) == tuple(poses[j, :3])
            rl = relative_labels(track, *poses[j, :3], ep.direction)
            for k in ("lateral_m", "rel_heading", "branch", "curvature_ahead", "station_m"):
                assert lab[k][j] == getattr(rl, k), k
            assert np.array_equal(frames[j], render(_st(poses[j]), track, es.look(i)))
        clean = es.labels(i, ticks)
        assert np.array_equal(clean["x"], ep.states[ticks, 0]) and not np.array_equal(clean["x"], lab["x"])
    assert np.array_equal(es.labels(0, [3], displace=True)["lateral_m"], es.labels(0, [3], displace=True)["lateral_m"])
    with pytest.raises(IndexError):
        es.frames(0, [-1], displace=True)
    # on a recorded (near-centre-line) pose the displacement moves lateral by about δ_lat in travel terms
    lat = np.concatenate([es.labels(i, displace=True)["lateral_m"] for i in range(len(es))])
    assert np.abs(lat).max() < 2.5 and np.abs(lat).mean() > 0.5


def test_speed_reading(ds):
    es = ds.split("train")
    for i in range(len(es)):
        ep = es.episode(i)
        r = es.speed_reading(i)
        assert r.dtype == np.float32 and r.shape == (LENGTH + 1,)
        assert np.array_equal(r, speed_reading(ep.states[:, 3], ep.seed, np.arange(LENGTH + 1)))
        assert np.array_equal(es.speed_reading(i, [4, 2]), r[[4, 2]])


def test_eval_picks(ds):
    es = ds.split("val")
    E, n = len(es), 50
    p = es.eval_picks(n)
    assert p.dtype == np.int32 and p.shape == (n, 2)
    assert np.array_equal(p[:, 0], (np.arange(n) * E) // n)
    assert np.array_equal(p, es.eval_picks(n, stream=10)) and np.array_equal(p, D.open_dataset(
        es.path, check=False).split("val").eval_picks(n))
    for i in range(E):
        t = p[p[:, 0] == i, 1]
        rng = np.random.default_rng([int(es.arrays["seed"][i]), 10])
        assert np.array_equal(t, np.sort(rng.choice(LENGTH + 1, size=len(t), replace=False)))
        assert len(set(t.tolist())) == len(t) and t.min() >= 0 and t.max() <= LENGTH
    assert not np.array_equal(p, es.eval_picks(n, stream=11))
    assert es.eval_picks(0).shape == (0, 2)
    with pytest.raises(ValueError):
        es.eval_picks(E * (LENGTH + 1) + E)
    # more picks than episodes spreads them evenly; fewer leaves episodes out but stays in order
    few = es.eval_picks(2)
    assert list(few[:, 0]) == [0, 1]


def test_frame_dataset(ds):
    es = ds.split("val")
    fd = D.frame_dataset(es)
    assert len(fd) == len(es) * (LENGTH + 1)
    for e, t in [(0, 0), (0, LENGTH), (1, 0), (2, 17)]:
        assert np.array_equal(fd[e * (LENGTH + 1) + t], es.frames(e, ticks=[t])[0])
        assert fd.locate(e * (LENGTH + 1) + t) == (e, t)
    assert fd.locate(-1) == (len(es) - 1, LENGTH)
    disp = D.frame_dataset(es, look="heldout", displace=True)
    assert np.array_equal(disp[5], es.frames(0, [5], look="heldout", displace=True)[0])
    with pytest.raises(IndexError):
        fd[len(fd)]
    with pytest.raises(IndexError):
        es.episode(len(es))


def test_dataloader_compat(ds):
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    w = ds.split("val").windows()
    batch = next(iter(DataLoader(w, batch_size=4, num_workers=0)))
    assert batch["obs_frames"].shape == (4, 3, 64, 64, 3) and batch["obs_frames"].dtype == torch.uint8
    assert batch["speed_reading"].shape == (4,) and batch["speed_reading"].dtype == torch.float32
    assert batch["future_frames"].shape == (4, 16, 64, 64, 3)
    assert batch["actions"].shape == (4, 16, 2) and batch["state_raw"].shape == (4, 4)
    assert batch["labels"]["lateral_m"].shape == (4,) and batch["labels"]["branch"].shape == (4,)
    assert batch["instruction"].shape == (4,) and batch["approaches_section"].dtype == torch.bool


# -- integrity -------------------------------------------------------------------------------------
def test_hash_check(small, tmp_path):
    bad = tmp_path / "bad"
    shutil.copytree(small, bad)
    lines = (bad / "val_specs.jsonl").read_text().splitlines()
    out = []
    for line in lines:  # every episode, so the open check hits one
        d = json.loads(line)
        d["looks"]["train"]["body"][0] = (d["looks"]["train"]["body"][0] + 64) % 256
        out.append(json.dumps(d, separators=(",", ":")))
    (bad / "val_specs.jsonl").write_text("\n".join(out) + "\n")
    with pytest.raises(ValueError, match="split val"):
        D.open_dataset(bad)
    with pytest.raises(ValueError, match="split val"):
        D.open_dataset(bad, check=False).verify()

    short = tmp_path / "short"
    shutil.copytree(small, short)
    (short / "test_specs.jsonl").write_text("".join(lines[:1]) + "\n")
    with pytest.raises(ValueError, match="test_specs.jsonl"):
        D.open_dataset(short, check=False)

    fake = tmp_path / "fake"
    shutil.copytree(small, fake)
    m = json.loads((fake / "manifest.json").read_text())
    m["source_sha256"]["look.py"] = "0" * 64
    (fake / "manifest.json").write_text(json.dumps(m))
    with pytest.warns(UserWarning, match="look.py"):
        D.open_dataset(fake)
    m["format_version"] = 3
    (fake / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="format_version"):
        D.open_dataset(fake, check=False)


def test_verify_redraws_specs(small, tmp_path):
    D.open_dataset(small, check=False).verify()
    bad = tmp_path / "bad"
    shutil.copytree(small, bad)
    for sp in D.SPLITS:  # a pointer change renders nothing, so only the re-draw catches it
        out = []
        for line in (bad / f"{sp}_specs.jsonl").read_text().splitlines():
            d = json.loads(line)
            d["looks"]["heldout"] = LOOK_PROBES[(LOOK_PROBES.index(d["looks"]["heldout"]) + 1) % len(LOOK_PROBES)]
            out.append(json.dumps(d, separators=(",", ":")))
        (bad / f"{sp}_specs.jsonl").write_text("\n".join(out) + "\n")
    ds = D.open_dataset(bad)
    with pytest.raises(ValueError, match="re-drawn Track or Look specs differ"):
        ds.verify()


# -- background disk cache -------------------------------------------------------------------------
def test_background_cache(small, tmp_path):
    root = tmp_path / "ds"
    shutil.copytree(small, root)
    es = D.open_dataset(root, check=False).split("val")
    uncached = {name: [es.frames(i, [-6, 0, 9, LENGTH], look=name) for i in range(len(es))] for name in ("train", "heldout")}
    disp = es.frames(1, [3, 4], displace=True)
    with pytest.raises(ValueError):
        es.background_cache("train", build=False)
    arr = es.background_cache("train", workers=1)
    npy, meta = root / "cache/bg_val_train.npy", root / "cache/bg_val_train.json"
    assert npy.exists() and meta.exists()
    assert arr.shape == (len(es), 256, 256, 3) and arr.dtype == np.uint8
    for i in range(len(es)):
        assert np.array_equal(arr[i], Background(es.track_spec(i), es.look(i), 64, 4).sub)
    es.background_cache("heldout", workers=2)
    for name in ("train", "heldout"):  # cached = uncached
        for i in range(len(es)):
            assert np.array_equal(es.frames(i, [-6, 0, 9, LENGTH], look=name), uncached[name][i])
    assert np.array_equal(es.frames(1, [3, 4], displace=True), disp)
    m = json.loads(meta.read_text())
    assert m["created"] == es.created and m["episodes"] == [0, 1, 2] and len(m["sha256"]) == 3

    # a fresh EpisodeSet maps the valid cache without rebuilding
    stamp = npy.stat().st_mtime_ns
    es2 = D.open_dataset(root, check=False).split("val")
    es2.background_cache("train")
    assert npy.stat().st_mtime_ns == stamp
    # a corrupted check row is rebuilt …
    del arr, es
    mm = np.load(npy, mmap_mode="r+")
    mm[1, 100:120, 100:120] ^= 0x10
    mm.flush()
    del mm
    es3 = D.open_dataset(root, check=False).split("val")
    with pytest.raises(ValueError):
        es3.background_cache("train", build=False)
    fixed = es3.background_cache("train")
    assert np.array_equal(fixed[1], Background(es3.track_spec(1), es3.look(1), 64, 4).sub)
    # … and so is a cache of another recording (the manifest's `created` differs)
    mf = json.loads((root / "manifest.json").read_text())
    mf["created"] = "1999-01-01T00:00:00+00:00"
    (root / "manifest.json").write_text(json.dumps(mf))
    stamp = npy.stat().st_mtime_ns
    es4 = D.open_dataset(root, check=False).split("val")
    es4.background_cache("train")
    assert npy.stat().st_mtime_ns != stamp
    assert json.loads(meta.read_text())["created"] == "1999-01-01T00:00:00+00:00"


# -- v1 data through the same code (§7.10) ----------------------------------------------------------
def test_v1_opens(v1):
    ds = D.open_dataset(v1)
    assert ds.version == 1
    m = json.loads((v1 / "manifest.json").read_text())
    assert m["format_version"] == 1 and "track_params" in m and set(m["source_sha256"]) == set(D.V1_SOURCE_FILES)
    es = ds.split("val")
    a = _load(v1, "val")
    for i in range(len(es)):
        ep = es.episode(i)
        rp = D._rp_from_array(a["render_params"][i])
        assert rp == D.sample_render_params(ep.seed)
        assert ep.track_spec == V1_TRACK and es.look(i) == lift_render_params(rp) == ep.look
        assert ep.track_seed == ep.look_seed == -1 and ep.start_redraws == 0
        assert es.look(i, "blue_car") == v1_probe("blue_car", es.look(i))
        for bad in ("heldout", "dim", "wide_fork"):
            with pytest.raises(ValueError):
                es.look(i, bad)
        st = [_st(r) for r in ep.states]
        fr = es.frames(i, [0, 5])
        assert np.array_equal(fr[0], render(st[0], Track.default(), rp))  # bit-identical to the v1 renderer
        assert np.array_equal(fr[1], render(st[5], Track.default(), rp))
    w = es.windows()
    item = w[0]
    assert item["obs_frames"].shape == (3, 64, 64, 3) and "state" not in item and "labels" in item
    e, t = int(item["episode"]), int(item["t"])
    assert np.array_equal(item["obs_frames"][-1], render(_st(es.arrays["states"][e, t]), Track.default(),
                                                         D._rp_from_array(a["render_params"][e])))
    ds.verify()
    res = D._record_episode_v1(("val", 0, V1_LENGTH))
    assert res["frames_sha256"] == es.episode(0).frames_sha256


def test_colour_jitter_v1(tmp_path, monkeypatch):
    lo, hi = D.BRIGHTNESS_RANGE
    for seed in range(1000):
        rp = D.sample_render_params(seed)
        assert rp.supersample == 4
        for f in D.COLOUR_FIELDS:
            for c, c0 in zip(getattr(rp, f), getattr(RenderParams(), f)):
                assert max(0, int(np.floor(c0 * lo - D.CHANNEL_OFFSET))) <= c <= min(255, int(np.ceil(c0 * hi + D.CHANNEL_OFFSET)))
    assert D.sample_render_params(5) == D.sample_render_params(5) != D.sample_render_params(6)
    for name, probe in D.PROBES.items():  # v1 closed-loop conditions
        if probe.track_params is None:
            rp = D.sample_render_params(3)
            assert lift_render_params(probe.apply(rp)) == v1_probe(name, lift_render_params(rp))


@pytest.mark.skipif(not (REPO / "data/step3-v1").exists(), reason="needs data/step3-v1")
def test_real_v1_data_opens():
    """Hand-off fact (§16): data/step3-v1 opens with its hash check passing."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # its recorded source hashes predate world v2
        ds = D.open_dataset(REPO / "data/step3-v1", check=True)
    assert ds.version == 1 and len(ds.split("train")) == 4800


# -- CLI -------------------------------------------------------------------------------------------
def test_cli(tmp_path, capsys):
    out = tmp_path / "cli"
    assert D.main(["record", "--out", str(out), "--episodes", "train=2,val=2,test=1", "--length", "30",
                   "--workers", "1"]) == 0
    assert D.main(["record", "--out", str(out), "--episodes", "train=2,val=2,test=1", "--length", "30"]) == 1
    assert D.main(["verify", str(out)]) == 0
    assert "PASS" in capsys.readouterr().out
    assert D.main(["stats", str(out)]) == 0
    text = capsys.readouterr().out
    assert "speed histogram" in text and "Tracks" in text and "held-out Probe counts" in text
    assert D.main(["cache", str(out), "--split", "val", "--look", "train", "--workers", "1"]) == 0
    assert (out / "cache/bg_val_train.npy").exists()
    pytest.importorskip("matplotlib")
    png = tmp_path / "w.png"
    assert D.main(["plot", str(out), "--seed", "3", "--out", str(png)]) == 0
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    png2 = tmp_path / "w2.png"
    assert D.main(["plot", str(out), "--episode", "0", "--t", "5", "--look", "heldout", "--displace",
                   "--out", str(png2)]) == 0
    assert png2.exists()
    png3 = tmp_path / "w3.png"
    assert D.main(["plot", str(out), "--seed", "1", "--zoom", "12", "--look", "blue_car", "--out", str(png3)]) == 0
    assert png3.exists()
    with pytest.raises(SystemExit):
        D.main(["plot", str(out), "--zoom", "0"])
    with pytest.raises(SystemExit):
        D.main(["plot", str(out), "--look", "wide_fork", "--out", str(png3)])


def test_zoom_box():
    # a still car mid-track: exactly zoom_m wide (12 m = 19.2 → 20 px), centred on the car
    r0, r1, c0, c1 = D._zoom_box(np.array([[20.0, 20.0]]), 12.0)
    assert r1 - r0 == c1 - c0 == 20 and (r0 + r1) / 2 == (c0 + c1) / 2 == 32
    # a long path grows the box to keep it (plus a car length each side) in view
    path = np.array([[10.0, 20.0], [22.0, 21.0]])
    r0, r1, c0, c1 = D._zoom_box(path, 6.0)
    assert c1 - c0 >= (12.0 + 2 * 4.4) * 1.6 and c0 <= 10 * 1.6 and c1 >= 22 * 1.6
    # near the edge the box is shifted inside the Frame, never shrunk
    r0, r1, c0, c1 = D._zoom_box(np.array([[1.0, 39.0]]), 12.0)
    assert (c0, r1) == (0, 64) and r1 - r0 == c1 - c0 == 20
    assert D._zoom_box(np.array([[20.0, 20.0]]), 40.0) == (0, 64, 0, 64)
