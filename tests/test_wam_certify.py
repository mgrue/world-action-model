"""The world v2 hand-off certificate runner (SPEC §16): comparisons, the Step 9 match, and a CLI run on tiny data."""

import json
import math

import pytest

from wam import certify as C

from test_wam_closedloop import V2_SABOTEUR_FAILS


def test_saboteur_fails_are_step9s():
    """Check 2's table is Step 9's SABOTEUR_FAILS with laps → Pace (§18 C26)."""
    assert C.SABOTEUR_FAILS == V2_SABOTEUR_FAILS


def test_compare():
    stored = {"a": 0.5, "b": {"c": [1.0, 2.0], "ok": True}, "big": 50.0, "n": float("nan"), "s": "text"}
    same = C.compare(stored, json.loads(json.dumps(stored).replace("NaN", "NaN")))
    assert same["ok"] and same["compared"] == 6 and same["max_dev"] == 0.0
    near = C.compare(stored, {**stored, "a": 0.5009, "big": 50.04})  # 9e-4 absolute, 8e-4 relative
    assert near["ok"] and math.isclose(near["max_dev"], 9e-4, rel_tol=1e-6)
    far = C.compare(stored, {**stored, "a": 0.502})
    assert not far["ok"] and far["out_of_tol"] == [{"key": "a", "stored": 0.5, "fresh": 0.502}]
    gone = C.compare(stored, {k: v for k, v in stored.items() if k != "b"})
    assert not gone["ok"] and gone["missing"] == ["b.c[0]", "b.c[1]", "b.ok"]
    assert not C.compare({}, {})["ok"]


def _cl(crashes=37, followed=119, outer=65, any_scored=130, frac=3.3594, sets="v1", mode="gate"):
    total = {"episodes": 120, "crashes": crashes, "instruction_followed_rate": followed / 120,
             "outer_fraction": outer / any_scored, "any_scored_passages": any_scored, "frac_laps_mean": frac}
    return {"sets": sets, "mode": mode, "verdict": "FAIL",
            "rows": [{"role": "driver", "condition": "none", "metrics": {"total": total}},
                     {"role": "reference", "condition": "none", "metrics": {"total": {}}}]}


def test_v1_closedloop_match():
    """§13: crash / followed / `any` counts within ±1 episode, mean Fractional laps within 0.02."""
    step9 = _cl()
    m = C.v1_closedloop_match(step9, _cl())
    assert m["ok"] and m["rows"]["followed"] == {"step9": 119, "now": 119, "ok": True}
    assert C.v1_closedloop_match(step9, _cl(crashes=38, followed=118, outer=66, frac=3.3784))["ok"]
    for bad in (_cl(crashes=39), _cl(followed=117), _cl(outer=63), _cl(frac=3.38), _cl(sets="v2"),
                _cl(mode="robustness")):
        assert not C.v1_closedloop_match(step9, bad)["ok"]


def test_cli_on_tiny(tiny_v2, tiny_data, tmp_path):
    """The cheap checks on the tiny sets: recording fails (not the full episode counts), the others pass, and the
    Run directory holds the certificate and its report."""
    rc = C.main(["--data", str(tiny_v2), "--v1-data", str(tiny_data), "--runs", str(tmp_path), "--workers", "2",
                 "--only", "recording", "verify", "v1_data", "parity", "privilege"])
    assert rc == 1
    (run,) = tmp_path.iterdir()
    cert = json.loads((run / "certificate.json").read_text())
    passed = {c["key"]: c["passed"] for c in cert["checks"]}
    assert passed == {"recording": False, "verify": True, "v1_data": True, "parity": True, "privilege": True}
    assert cert["verdict"] == "FAIL"
    parity = next(c for c in cert["checks"] if c["key"] == "parity")
    assert parity["detail"]["episodes"] == 3 and parity["detail"]["observations"] == 3 * 40
    report = (run / "report.md").read_text()
    assert report.startswith("# World v2 hand-off certificate: FAIL") and report.count("| PASS |") == 4


def test_parity_detects_a_mismatch(tiny_v2, monkeypatch):
    """A changed speed reading in the Observer is caught."""
    import toycar.observe as O

    real = O.speed_reading
    monkeypatch.setattr(O, "speed_reading", lambda v, seed, tick: real(v, seed, tick) + (tick == 5))
    C._val_windows.cache_clear()
    e, t, err = C._parity_episode((str(tiny_v2), "train", 0))
    assert (e, t) == (0, 5) and "speed reading" in err
    C._val_windows.cache_clear()


@pytest.mark.parametrize("look", ["train"])
def test_parity_episode_passes(tiny_v2, look):
    C._val_windows.cache_clear()
    assert C._parity_episode((str(tiny_v2), look, 1)) == (1, 40, None)
