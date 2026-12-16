"""The Vast.ai job runner (`wam.vast`) without renting anything: the budget gate, the ledger, the offer query."""

import json

import pytest

from wam import vast as V


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    p = tmp_path / "vast-ledger.jsonl"
    monkeypatch.setattr(V, "LEDGER", p)
    return p


def test_ledger_sums_with_prior(ledger):
    assert V.spent() == pytest.approx(V.PRIOR_USD)
    ledger.write_text("\n".join(json.dumps({"name": n, "instance": i, "dph": 0.4, "start": "x", "cost_usd": c})
                                for n, i, c in (("a", 1, 0.5), ("b", 2, 1.25))) + "\n")
    assert V.spent() == pytest.approx(V.PRIOR_USD + 1.75)


def test_refuses_past_budget(ledger, monkeypatch):
    created = []
    monkeypatch.setattr(V, "offers", lambda q=V.QUERY: [{"id": 7, "dph_total": 0.5}])
    monkeypatch.setattr(V, "vast", lambda *a, **k: created.append(a) or [])
    ledger.write_text(json.dumps({"name": "a", "instance": 1, "dph": 0.5, "start": "x", "cost_usd": 18.0}) + "\n")
    with pytest.raises(RuntimeError, match="passes the \\$20 budget"):
        V.run("job", "true", [], [], max_hours=2)  # 1.10 + 18 + 2 × 0.5 > 20
    assert not [c for c in created if c[0] == "create"]  # nothing rented


def test_query_has_the_criteria():
    for k in ("gpu_name=RTX_4090", "num_gpus=1", "verified=True", "reliability>=0.98", "cuda_vers>=13.0",
              "cpu_ram>=32", "inet_down>=500", f"disk_space>={V.DISK_GB}", "geolocation in [SE,"):
        assert k in V.QUERY


def test_slow_host_tries_the_next_offer(ledger, monkeypatch):
    monkeypatch.setattr(V, "offers", lambda q=V.QUERY: [{"id": i, "dph_total": 0.4} for i in (1, 2, 3, 4)])
    tried = []

    def fake(off, *a, **k):
        tried.append(off["id"])
        if off["id"] < 3:
            raise V._Slow("slow")
        return 0

    monkeypatch.setattr(V, "_run_on", fake)
    monkeypatch.setattr(V, "_sweep", lambda name: None)
    assert V.run("job", "true", [], [], max_hours=1) == 0 and tried == [1, 2, 3]
    tried.clear()
    monkeypatch.setattr(V, "_run_on", lambda off, *a, **k: (tried.append(off["id"]), (_ for _ in ()).throw(V._Slow("s"))))
    assert V.run("job", "true", [], [], max_hours=1) == 1 and tried == [1, 2, 3]  # gives up after TRIES


def test_offers_taken_meanwhile_dont_count_as_tries(ledger, monkeypatch):
    monkeypatch.setattr(V, "offers", lambda q=V.QUERY: [{"id": i, "dph_total": 0.4} for i in range(1, 20)])
    monkeypatch.setattr(V, "_sweep", lambda name: None)
    tried = []

    def fake(off, *a, **k):
        tried.append(off["id"])
        raise (V._Gone if off["id"] % 2 else V._Slow)("x")

    monkeypatch.setattr(V, "_run_on", fake)
    assert V.run("job", "true", [], [], max_hours=1) == 1 and tried == [1, 2, 3, 4, 5, 6]  # 3 slow hosts rented
    tried.clear()
    monkeypatch.setattr(V, "_run_on", lambda off, *a, **k: (tried.append(off["id"]), (_ for _ in ()).throw(V._Gone("g"))))
    assert V.run("job", "true", [], [], max_hours=1) == 1 and len(tried) == V.MAX_OFFERS


def test_usable_cpus_reads_the_cgroup_quota(tmp_path):
    from wam.runs import usable_cpus

    assert usable_cpus(tmp_path) >= 1  # no cgroup files: the affinity mask
    (tmp_path / "cpu.max").write_text("2800000 100000\n")
    assert usable_cpus(tmp_path) == min(28, usable_cpus(tmp_path / "none"))
    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert usable_cpus(tmp_path) == usable_cpus(tmp_path / "none")


def test_sweep_destroys_leftovers_only(ledger, monkeypatch):
    calls = []
    ledger.write_text(json.dumps({"name": "job", "instance": 2, "dph": 0.4, "start": "x", "left_running": True}) + "\n")

    def fake(*a, **k):
        calls.append(a)
        return [{"id": 1, "label": "wam-job"}, {"id": 2, "label": "wam-job"}, {"id": 3, "label": "other"}] \
            if a[:2] == ("show", "instances") else ""

    monkeypatch.setattr(V, "vast", fake)
    V._sweep("job")
    assert [c for c in calls if c[0] == "destroy"] == [("destroy", "instance", "1", "-y")]
