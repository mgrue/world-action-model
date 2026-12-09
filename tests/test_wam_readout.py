"""The Track-relative readout (world v2 SPEC §11, §15 `test_wam_readout.py`)."""

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from toycar.dataset import open_dataset  # noqa: E402
from toycar.track import Track  # noqa: E402
from wam import encoder as E  # noqa: E402
from wam import readout as R  # noqa: E402

N_TRAIN, STEPS, N_EVAL = 256, 30, 24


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
    return R.fit(stub, ds, n_train=N_TRAIN, steps=STEPS, progress=False)


@pytest.fixture(scope="module")
def res(stub, ro, ds):
    return R.evaluate(stub, ro, ds, "val", n=N_EVAL, workers=1, progress=False)


def test_stub_is_an_encoder(stub):
    assert isinstance(stub, E.Encoder)


def test_fit_predict(stub, ro, ds):
    assert ro.grid == (4, 8, 8) and ro.encoder_card_sha256 == E.card_sha256(stub.card)
    assert ro.meta["n_train"] == N_TRAIN and ro.meta["stream"] == 13 and ro.meta["look"] == "train"
    assert ro.ridge_lambda in R.LAMBDAS and len(ro.meta["lambda_sweep"]) == len(R.LAMBDAS)
    assert set(ro.heads) == set(R.GROUPS)
    frames = ds.split("val").frames(0, range(10), displace=True)
    z = stub.encode(frames)
    p = ro.predict(z)
    keys = ["lateral_m", "rel_heading", "branch", "curvature_ahead", "x", "y", "theta"]
    assert set(p) == set(keys) | {f"ridge_{k}" for k in keys}
    for k, v in p.items():
        assert v.shape == (10,) and np.isfinite(v).all(), k
    assert p["branch"].dtype == np.int8 and set(p["branch"]) <= {-1, 0, 1}
    assert np.all(np.abs(p["rel_heading"]) <= math.pi) and np.all(np.abs(p["theta"]) <= math.pi)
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
    again = R.fit(stub, ds, n_train=N_TRAIN, steps=STEPS, progress=False)
    a, b = ro.predict(z), again.predict(z)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    ro.save(tmp_path / "heads.pt")
    for where in (tmp_path / "heads.pt", tmp_path):
        c = R.Readout.load(where, stub).predict(z)
        assert all(np.array_equal(a[k], c[k]) for k in a)
    assert R.Readout.load(tmp_path, stub).meta == ro.meta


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
        R.fit(no_card, ds, n_train=N_TRAIN, steps=STEPS, progress=False)


def test_card_sha256_is_canonical():
    assert E.card_sha256({"a": 1, "b": [1, 2]}) == E.card_sha256({"b": [1, 2], "a": 1})
    assert E.card_sha256({"a": 1}) != E.card_sha256({"a": 2})


def test_table_has_every_cell(res):
    assert list(res["cells"]) == list(R.CELLS)
    assert len(R.CELLS) == 4 + 8 + 4
    for key, row in [*res["cells"].items(), ("ridge", res["ridge"]), ("baseline", res["baseline"])]:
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
    for row in [*c.values(), res["ridge"], res["baseline"]]:
        assert f"| {row['title']} | {N_EVAL} |" in md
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


def test_verdict_at_the_thresholds():
    T = R.THRESHOLDS
    bars = (T["lateral_p95_m"], T["lateral_p99_m"], T["rel_heading_p95_deg"], T["rel_heading_p99_deg"])
    assert bars == (0.25, 0.5, 8.0, 16.0) and T["version"] == 1
    v = R.verdict(_gate(*bars), "test")
    assert v["verdict"] == "PASS" and v["pass"] and v["thresholds_version"] == 1
    names = [k for k, _, _ in R.GATE]
    for i, name in enumerate(names):
        vals = list(bars)
        vals[i] = math.nextafter(vals[i], math.inf)
        v = R.verdict(_gate(*vals), "test")
        assert v["verdict"] == "FAIL"
        assert [k for k, c in v["checks"].items() if not c["pass"]] == [name]
    assert R.verdict(_gate(0.25, 0.5, float("nan"), 1.0), "test")["verdict"] == "FAIL"
    assert R.verdict(_gate(None, 0.5, 1.0, 1.0), "test")["verdict"] == "FAIL"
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
            "--n-train", "128", "--n-eval", str(N_EVAL), "--steps", "10", "--workers", "1", "--cpu"]
    assert R.main([*args, "--split", "val"]) == 0
    (run,) = tmp_path.iterdir()
    assert sorted(p.name for p in run.iterdir()) == ["config.json", "heads.pt", "metrics.json", "report.md"]
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["encoder"] == "vae-v1" and cfg["split"] == "val" and cfg["n_train"] == 128
    m = json.loads((run / "metrics.json").read_text())
    assert m["verdict"]["verdict"] is None and list(m["cells"]) == list(R.CELLS)
    assert "development split, no verdict" in capsys.readouterr().out
    assert R.main([*args, "--split", "test"]) == 1  # an untrained VAE fails the gate
    assert R.main(["eval", "nope", "--data", str(tiny_v2), "--root", str(tiny_root), "--runs", str(tmp_path)]) == 2
    with pytest.raises(SystemExit) as exc:
        R.main(["eval", "vae-v1", "--split", "train"])
    assert exc.value.code == 2
