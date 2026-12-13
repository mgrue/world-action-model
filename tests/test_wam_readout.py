"""The Track-relative readout (world v2 SPEC §11, §15 `test_wam_readout.py`; readout version 2)."""

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from toycar.dataset import open_dataset  # noqa: E402
from toycar.track import Track  # noqa: E402
from wam import encoder as E  # noqa: E402
from wam import readout as R  # noqa: E402

N_TRAIN, STEPS, HEAD_STEPS, N_EVAL = 256, 30, 30, 24
FIT = {"n_train": N_TRAIN, "steps": STEPS, "head_steps": HEAD_STEPS, "progress": False}


class StubEncoder:
    """A fixed random projection: 8 × 8 average pool of the Frame, then 3 → C channels."""

    kind = "stub"
    can_decode = False

    def __init__(self, channels: int = 4, seed: int = 0, name: str = "stub") -> None:
        self.proj = torch.randn(channels, 3, generator=torch.Generator().manual_seed(seed))
        self.grid = (channels, 8, 8)
        self.name = name
        self.card = {"name": name, "kind": self.kind, "seed": seed, "channels": channels}
        self.device = torch.device("cpu")

    def encode(self, frames):
        x = torch.as_tensor(np.asarray(frames)).float() / 255
        lead = x.shape[:-3]
        x = x.reshape(-1, 64, 64, 3).permute(0, 3, 1, 2)
        z = torch.einsum("cd,bdhw->bchw", self.proj, torch.nn.functional.avg_pool2d(x, 8))
        return z.reshape(*lead, *self.grid)

    def decode(self, latents):
        raise NotImplementedError


@pytest.fixture(scope="module")
def ds(tiny_v2):
    return open_dataset(tiny_v2, check=False)


@pytest.fixture(scope="module")
def stub():
    return StubEncoder()


@pytest.fixture(scope="module")
def ro(stub, ds):
    return R.fit(stub, ds, **FIT)


@pytest.fixture(scope="module")
def res(stub, ro, ds):
    return R.evaluate(stub, ro, ds, "val", n=N_EVAL, workers=1, progress=False)


def test_stub_is_an_encoder(stub):
    assert isinstance(stub, E.Encoder)


def test_fit_predict(stub, ro, ds):
    assert ro.grid == (4, 8, 8) and ro.encoder_card_sha256 == E.card_sha256(stub.card)
    assert ro.meta["n_train"] == N_TRAIN and ro.meta["stream"] == 13 and ro.meta["look"] == "train"
    assert ro.meta["flat_n_train"] == N_TRAIN and ro.meta["head_steps"] == HEAD_STEPS
    assert ro.meta["recipe"]["version"] == 2 and ro.meta["device"] == "cpu"
    assert ro.ridge_lambda in R.LAMBDAS and len(ro.meta["lambda_sweep"]) == len(R.LAMBDAS)
    assert set(ro.heads) == set(R.GROUPS)
    frames = ds.split("val").frames(0, range(10), displace=True)
    z = stub.encode(frames)
    p = ro.predict(z)
    keys = ["lateral_m", "rel_heading", "branch", "curvature_ahead", "x", "y", "theta"]
    parts = ["car_axis", "road_axis", "nose_theta", "offset_x", "offset_y"]
    assert set(p) == set(keys) | set(parts) | {"flat_lateral_m", "flat_rel_heading"} | {f"ridge_{k}" for k in keys}
    for k, v in p.items():
        assert v.shape == (10,) and np.isfinite(v).all(), k
    assert p["branch"].dtype == np.int8 and set(p["branch"]) <= {-1, 0, 1}
    assert np.all(np.abs(p["rel_heading"]) <= math.pi / 2) and np.all(np.abs(p["theta"]) <= math.pi)
    assert np.allclose(R.derive(ro.predict_gate(z))["lateral_m"], p["lateral_m"])
    q = ro.predict(z.numpy())  # numpy and torch Latents alike
    assert all(np.array_equal(p[k], q[k]) for k in p)
    with pytest.raises(ValueError, match="latents must be"):
        ro.predict(z[:, :3])


def test_fit_learns_on_training_frames(stub, ro, ds):
    """Even the stub reads absolute position better than predicting the mean, on its own training Frames."""
    from wam.data import FrameSampler

    s = FrameSampler(ds.split("train"), seed=0, stream=13, displace=True).sample(N_TRAIN)
    p = ro.predict(stub.encode(s["frames"]))
    lab = s["labels"]
    err = np.hypot(p["x"] - lab["x"], p["y"] - lab["y"])
    spread = np.hypot(lab["x"] - lab["x"].mean(), lab["y"] - lab["y"].mean())
    assert err.mean() < spread.mean()


def test_fit_is_deterministic_and_saves(stub, ro, ds, tmp_path):
    z = stub.encode(ds.split("val").frames(1, range(8), displace=True))
    again = R.fit(stub, ds, **FIT)
    a, b = ro.predict(z), again.predict(z)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    ro.save(tmp_path / "heads.pt")
    for where in (tmp_path / "heads.pt", tmp_path):
        c = R.Readout.load(where, stub).predict(z)
        assert all(np.array_equal(a[k], c[k]) for k in a)
    assert R.Readout.load(tmp_path, stub).meta == ro.meta


def test_refuses_other_heads_formats(stub, ro, tmp_path):
    ro.save(tmp_path / "heads.pt")
    d = torch.load(tmp_path / "heads.pt", weights_only=True)
    assert d["format"] == 2 and json.loads(d["recipe"])["version"] == 2
    for fmt in (1, None):
        d["format"] = fmt
        torch.save(d, tmp_path / "old.pt")
        with pytest.raises(ValueError, match=f"heads.pt format {fmt!r}, this harness reads format 2"):
            R.Readout.load(tmp_path / "old.pt", stub)


def test_flat_heads_use_the_first_frames(stub, ro, ds, monkeypatch):
    """The version 1 flat MLPs and ridge see only the first FLAT_N_TRAIN Frames of the same draw: more
    Frames for the gate head leave them unchanged (so the version 1 row reproduces at 65,536)."""
    monkeypatch.setattr(R, "FLAT_N_TRAIN", N_TRAIN)
    more = R.fit(stub, ds, **{**FIT, "n_train": 2 * N_TRAIN})
    assert more.meta["flat_n_train"] == N_TRAIN and more.meta["n_train"] == 2 * N_TRAIN
    z = stub.encode(ds.split("val").frames(2, range(8), displace=True))
    a, b = ro.predict(z), more.predict(z)
    for k in ("flat_lateral_m", "flat_rel_heading", "branch", "x", "ridge_lateral_m"):
        assert np.array_equal(a[k], b[k]), k
    assert not np.array_equal(a["lateral_m"], b["lateral_m"])


def _labels(ds, split="val"):
    es = ds.split(split)
    labs = [es.labels(e, displace=True) for e in range(len(es))]
    return {k: np.concatenate([b[k] for b in labs]) for k in ("lateral_m", "rel_heading", "theta")}


def test_derive_inverts_gate_targets(ds):
    lab = _labels(ds)
    fwd = np.abs(lab["rel_heading"]) < math.pi / 2  # the derived relative heading lives in (−90°, 90°]
    assert fwd.mean() > 0.99 and len(fwd) > 100
    d = R.derive(R.gate_targets(lab))
    assert np.allclose(d["lateral_m"][fwd], lab["lateral_m"][fwd], atol=1e-9)
    assert np.allclose(R._wrap(d["rel_heading"] - lab["rel_heading"])[fwd], 0, atol=1e-9)
    assert np.allclose(R._wrap(d["nose_theta"] - lab["theta"]), 0, atol=1e-9)
    assert R.gate_targets(lab).shape == (len(fwd), R.GATE_COLS) == (len(fwd), 8)
    # hand case: car pointing +y (θ = 90°) on a road along +y, 0.4 m to the right of the centreline (+x)
    one = {"theta": np.array([math.pi / 2]), "rel_heading": np.array([0.0]), "lateral_m": np.array([0.4])}
    assert np.allclose(R.gate_targets(one)[0, 4:6], [-0.4, 0.0])


def test_nose_picks_the_travel_direction(ds):
    """Road axis and offset are nose-free; the nose only picks the sign of lateral. A nose within 90° of
    θ gives the label; the opposite nose flips lateral; relative heading ignores the nose."""
    lab = _labels(ds)
    fwd = np.abs(lab["rel_heading"]) < math.pi / 2
    lab = {k: v[fwd] for k, v in lab.items()}
    t = R.gate_targets(lab)
    rng = np.random.default_rng(0)
    off = rng.uniform(-1.4, 1.4, len(t))  # any nose within ±80° of θ
    th = lab["theta"] + off
    near = t.copy()
    near[:, 6:] = np.c_[np.cos(th), np.sin(th)] * 0.3  # the nose's length doesn't matter
    flipped = t.copy()
    flipped[:, 6:] = -t[:, 6:]
    a, b = R.derive(near), R.derive(flipped)
    road_to_nose = np.abs(R._wrap(lab["theta"] - lab["rel_heading"] - th))
    sure = road_to_nose < math.pi / 2 - 1e-6  # nose and travel direction on the same side
    assert sure.mean() > 0.9
    assert np.allclose(a["lateral_m"][sure], lab["lateral_m"][sure], atol=1e-9)
    assert np.allclose(b["lateral_m"], -R.derive(t)["lateral_m"], atol=1e-9)
    assert np.allclose(a["rel_heading"], b["rel_heading"])


def test_wrap_half():
    a = np.array([0.0, math.pi / 2, -math.pi / 2, math.pi, 3 * math.pi / 4, -3 * math.pi / 4])
    assert np.allclose(R._wrap_half(a), [0, math.pi / 2, math.pi / 2, 0, -math.pi / 4, math.pi / 4])


def test_recipe_is_pinned():
    assert R.RECIPE == {"version": 2, "gate_head": "decomposed joint conv", "n_train": 131_072, "head_steps": 8000,
                        "targets": ["car_axis", "road_axis", "offset", "nose"], "flat_n_train": 65_536,
                        "flat_steps": 4000}
    assert (R.N_TRAIN, R.HEAD_STEPS, R.FLAT_N_TRAIN, R.MLP_STEPS) == (131_072, 8000, 65_536, 4000)
    net = R.GateHead(16)
    assert net(torch.zeros(3, 16, 8, 8)).shape == (3, 8)


def test_refuses_another_encoder(stub, ro, ds, tmp_path):
    ro.save(tmp_path / "heads.pt")
    other = StubEncoder(seed=1, name="other")  # same name and grid would still differ by card
    with pytest.raises(ValueError, match="fitted on Encoder 'stub'"):
        R.Readout.load(tmp_path, other)
    with pytest.raises(ValueError, match="fitted on Encoder"):
        R.evaluate(other, ro, ds, "val", n=N_EVAL, workers=1, progress=False)
    same_card = StubEncoder(seed=0)
    same_card.card = {**stub.card, "extra": 1}
    with pytest.raises(ValueError, match="fitted on Encoder"):
        R.Readout.load(tmp_path, same_card)
    no_card = StubEncoder()
    no_card.card = None
    with pytest.raises(ValueError, match="no card"):
        R.fit(no_card, ds, **FIT)


def test_card_sha256_is_canonical():
    assert E.card_sha256({"a": 1, "b": [1, 2]}) == E.card_sha256({"b": [1, 2], "a": 1})
    assert E.card_sha256({"a": 1}) != E.card_sha256({"a": 2})


def test_table_has_every_cell(res):
    assert list(res["cells"]) == list(R.CELLS)
    assert len(R.CELLS) == 4 + 8 + 4
    assert res["recipe"]["version"] == 2 and res["flat"]["parts"] is None and res["ridge"]["parts"] is None
    for key, row in res["cells"].items():
        q = row["parts"]
        assert 0 <= q["nose_acc"] <= 1, key
        for k in ("car_axis_deg", "road_axis_deg"):
            assert 0 <= q[k]["p50"] <= q[k]["p95"] <= 90, (key, k)
        assert q["offset_norm_m"]["p95"] >= 0 and q["lateral_true_dir_m"]["p95"] >= 0
    for key, row in [*res["cells"].items(), *((k, res[k]) for k in ("flat", "ridge", "baseline"))]:
        assert row["frames"] == N_EVAL, key
        for metric in ("lateral_m", "rel_heading_deg"):
            assert all(v is not None and v >= 0 for v in row[metric].values()), (key, metric)
        assert 0 <= row["branch_acc"] <= 1
        assert row["curvature_ahead"]["frames"] > 0 and row["curvature_ahead"]["p95"] is not None, key
        if key != "baseline":
            assert row["abs_pos_p95_m"] is not None and row["abs_heading_p95_deg"] is not None, key
    c = res["cells"]
    assert c["gate"]["split"] == "val" and c["gate"]["look"] == "train" and c["gate"]["stream"] == 10
    assert c["train_tracks_heldout_looks"]["split"] == "train" and c["train_tracks_heldout_looks"]["stream"] == 11
    assert c["probe:wedge_nose"]["look"] == "wedge_nose" and c["v1:blue_car"]["look"] == "blue_car"
    md = R.report(res, "stub")
    for row in [*c.values(), res["flat"], res["ridge"], res["baseline"]]:
        assert f"| {row['title']} | {N_EVAL} |" in md
    assert "Gate-head parts" in md and "readout version 2, thresholds version 2" in md
    assert "development split, no verdict" in md
    json.dumps(res)  # metrics.json-ready


def test_cells_share_picks_and_labels(stub, ro, ds, res):
    """Look cells differ only by Look: the gate and the baseline score the same picks; the baseline is
    |label| for lateral and relative heading."""
    picks = ds.split("val").eval_picks(N_EVAL, 10)
    lat = np.concatenate([ds.split("val").labels(int(e), [int(t)], displace=True)["lateral_m"] for e, t in picks])
    assert res["baseline"]["lateral_m"]["p50"] == pytest.approx(float(np.percentile(np.abs(lat), 50)))
    assert res["baseline"]["abs_pos_p95_m"] is None


def test_worker_pool_matches_serial(stub, ro, ds, res):
    pooled = R.evaluate(stub, ro, ds, "val", n=N_EVAL, workers=2, progress=False)
    assert pooled["cells"] == res["cells"] and pooled["baseline"] == res["baseline"]


def test_evaluate_rejects_train_split(stub, ro, ds):
    with pytest.raises(ValueError, match="'val' or 'test'"):
        R.evaluate(stub, ro, ds, "train", n=N_EVAL, workers=1, progress=False)


def _gate(lat95, lat99, h95, h99):
    return {"lateral_m": {"p50": 0.0, "p95": lat95, "p99": lat99}, "rel_heading_deg": {"p50": 0.0, "p95": h95, "p99": h99}}


def test_frozen_readout_version_2():
    """Readout version 2 and thresholds version 2 are frozen together, once (SPEC §11.3, §16)."""
    assert R.RECIPE["version"] == 2 and R.RECIPE["head_steps"] == 8000 and R.RECIPE["n_train"] == 131_072
    assert R.THRESHOLDS == {"version": 2, "lateral_p95_m": 0.4, "lateral_p99_m": 0.8, "rel_heading_p95_deg": 13.0,
                            "rel_heading_p99_deg": 24.0}
    assert [k for k, _, _ in R.GATE] == ["lateral_p95_m", "lateral_p99_m", "rel_heading_p95_deg",
                                         "rel_heading_p99_deg"]  # the nose is report-only


def test_verdict_at_the_thresholds():
    T = R.THRESHOLDS
    bars = (T["lateral_p95_m"], T["lateral_p99_m"], T["rel_heading_p95_deg"], T["rel_heading_p99_deg"])
    assert bars == (0.4, 0.8, 13.0, 24.0) and T["version"] == 2  # frozen: world v2 models ticket 04
    v = R.verdict(_gate(*bars), "test")
    assert v["verdict"] == "PASS" and v["pass"] and v["thresholds_version"] == 2 and v["recipe_version"] == 2
    names = [k for k, _, _ in R.GATE]
    for i, name in enumerate(names):
        vals = list(bars)
        vals[i] = math.nextafter(vals[i], math.inf)
        v = R.verdict(_gate(*vals), "test")
        assert v["verdict"] == "FAIL"
        assert [k for k, c in v["checks"].items() if not c["pass"]] == [name]
    assert R.verdict(_gate(0.4, 0.8, float("nan"), 1.0), "test")["verdict"] == "FAIL"
    assert R.verdict(_gate(None, 0.8, 1.0, 1.0), "test")["verdict"] == "FAIL"
    dev = R.verdict(_gate(9.0, 9.0, 99.0, 99.0), "val")
    assert dev["verdict"] is None and not dev["pass"] and dev["note"] == "development split, no verdict"
    assert "development split, no verdict" in R.verdict_line(dev)
    assert R.verdict_line(R.verdict(_gate(*bars), "test")).startswith("verdict: PASS")


def test_curvature_scored_excludes_10_m_before_the_fork_section():
    tr = Track.default()
    L, M = tr.length_m, tr.merge_station_m
    s = np.array([L - 11.0, L - 9.0, L - 0.5, 0.5, M - 1.0, M + 1.0, M + 9.0, M + 11.0])
    assert R.curvature_scored(tr, s, "cw").tolist() == [True, False, False, True, True, True, True, True]
    assert R.curvature_scored(tr, s, "ccw").tolist() == [True, True, True, True, True, False, False, True]


def test_targets_branch_classes():
    lab = {"lateral_m": np.zeros(3), "rel_heading": np.zeros(3), "branch": np.array([0, 1, -1], np.int8),
           "curvature_ahead": np.zeros(3), "x": np.zeros(3), "y": np.zeros(3), "theta": np.zeros(3)}
    t = R.targets(lab)
    assert np.array_equal(t["branch"], np.eye(3))
    assert [t[g].shape[1] for g in R.GROUPS] == list(R.GROUPS.values())
    dec = R._decode({g: t[g] for g in R.GROUPS})
    assert dec["branch"].tolist() == [0, 1, -1]


def test_cli(tiny_v2, tiny_root, tmp_path, capsys):
    args = ["eval", "vae-v1", "--data", str(tiny_v2), "--root", str(tiny_root), "--runs", str(tmp_path),
            "--n-train", "128", "--n-eval", str(N_EVAL), "--steps", "10", "--head-steps", "10", "--workers", "1",
            "--cpu"]
    assert R.main([*args, "--split", "val"]) == 0
    (run,) = tmp_path.iterdir()
    assert sorted(p.name for p in run.iterdir()) == ["config.json", "heads.pt", "metrics.json", "report.md"]
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["encoder"] == "vae-v1" and cfg["split"] == "val" and cfg["n_train"] == 128
    assert cfg["recipe"]["version"] == 2 and cfg["recipe"]["head_steps"] == 10 and cfg["recipe"]["flat_n_train"] == 128
    m = json.loads((run / "metrics.json").read_text())
    assert m["verdict"]["verdict"] is None and list(m["cells"]) == list(R.CELLS)
    assert m["recipe"] == cfg["recipe"] and m["verdict"]["recipe_version"] == 2 and m["fit"]["head_s"] >= 0
    assert "development split, no verdict" in capsys.readouterr().out
    assert R.main([*args, "--split", "test"]) == 1  # an untrained VAE fails the gate
    assert R.main(["eval", "nope", "--data", str(tiny_v2), "--root", str(tiny_root), "--runs", str(tmp_path)]) == 2
    with pytest.raises(SystemExit) as exc:
        R.main(["eval", "vae-v1", "--split", "train"])
    assert exc.value.code == 2
