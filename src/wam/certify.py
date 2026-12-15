"""The world v2 hand-off certificate (SPEC §16): the recording facts and checks 1–7 in one report.

    python -m wam.certify                       # every check; exit 0 when all pass
    python -m wam.certify --only expert saboteurs parity

Checks:
- recording: the full Dataset v2 opens with its hash check (every episode recorded; `record` raises on any Crash).
- verify: `Dataset.verify()` (re-render all, re-draw specs, re-simulate).
- v1_data: `data/step3-v1` opens with its hash check.
- 1 expert: the clean Expert on the v2 `gate` set passes all four gates with 0 crashes.
- 2 saboteurs: each Saboteur's failed gates on the v2 `gate` set equal `SABOTEUR_FAILS`.
- 3 parity: replaying recorded val episodes through an `Observer` reproduces `windows()` bit for bit.
- 4 fork_refs: clean labels against the counterfactual Fork references: commit ≥ 0.99, follow = 1.0 on val.
- 5 v1: `vae-v1` carcheck and `wam-v1` offline metrics reproduce their cards (1e-3), and a `--sets v1` closed-loop
  gate run of `wam-v1` matches Step 9 (crash / followed / `any` counts ±1, mean Fractional laps ±0.02).
- 6 readout: `wam.readout` on `vae-v1`, split val, fills every cell of the §11.3 table.
- 7 privilege: a learned Driver gets `PublicSpec`s and None in `reset` and `privileged=None` in `act`; every
  training sampler refuses a Look other than `train`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from toycar.dataset import DEFAULT_DIR, DEFAULT_EPISODES, DIRECTIONS, EPISODE_TICKS, SPLITS, open_dataset
from toycar.observe import Observation, Observer
from toycar.state import State

from .runs import CHECKPOINTS, _git_info, _new_run_dir, _now, _rel, _Tee

V1_DATA = Path("data/step3-v1")
STEP9_RUN = Path("runs/drive/20261105-1324-wam-v1")  # SPEC §13: the run `--sets v1` reproduces
# §16 check 2: each Saboteur's exact set of failed gates on the v2 gate set (Step 9's, laps → Pace; §18 C26)
SABOTEUR_FAILS = {
    "zero-steer": {"crashes", "pace", "balance"},
    "slow": {"pace"},
    "wrong-branch": {"followed"},
    "always-outer": {"balance"},
    "averaged-fork": {"crashes", "pace", "balance"},
}
COMMIT_MIN, FOLLOW_MIN = 0.99, 1.0  # §16 check 4
OFFLINE_TOL = 1e-3  # §13: offline metrics to 1e-3
COUNT_TOL, LAPS_TOL = 1, 0.02  # §13: closed-loop counts ±1 episode, mean Fractional laps ±0.02


@dataclass
class Result:
    key: str
    title: str
    passed: bool
    summary: str
    detail: dict = field(default_factory=dict)
    seconds: float = 0.0


@dataclass
class Ctx:
    data: Path
    v1_data: Path
    runs: Path
    root: Path = CHECKPOINTS
    workers: int | None = None
    device: str | None = None
    v1_closedloop: Path | None = None
    parity_episodes: int | None = None
    readout_n_train: int | None = None
    expert_records: list | None = None


# -- recording facts -------------------------------------------------------------------------
def check_recording(ctx: Ctx) -> Result:
    ds = open_dataset(ctx.data, check=True)
    counts = {sp: len(ds.split(sp)) for sp in SPLITS}
    lengths = {sp: sorted({int(x) for x in ds.split(sp).arrays["length"]}) for sp in SPLITS}
    redraws = {sp: int(ds.split(sp).arrays["start_redraws"].sum()) for sp in SPLITS}
    ok = ds.version == 2 and counts == dict(DEFAULT_EPISODES) and all(v == [EPISODE_TICKS] for v in lengths.values())
    return Result("recording", "Recording: full Dataset v2, 0 Expert crashes", ok,
                  f"format {ds.version}, episodes {counts}, Ticks {lengths}, start redraws {redraws}; "
                  "`record` raises on any Expert Crash",
                  {"counts": counts, "lengths": lengths, "start_redraws": redraws,
                   "summary": ds.manifest.get("summary")})


def check_verify(ctx: Ctx) -> Result:
    ds = open_dataset(ctx.data, check=False)
    try:
        ds.verify()
    except ValueError as exc:
        return Result("verify", "Recording: `verify` passes", False, str(exc))
    n = sum(len(ds.split(sp)) for sp in SPLITS)
    return Result("verify", "Recording: `verify` passes", True,
                  f"{n} episodes re-rendered, one Track + Look set re-drawn and one episode re-simulated per split")


def check_v1_data(ctx: Ctx) -> Result:
    try:
        ds = open_dataset(ctx.v1_data, check=True)
    except (ValueError, FileNotFoundError) as exc:
        return Result("v1_data", "Recording: `data/step3-v1` opens with its hash check", False, str(exc))
    return Result("v1_data", "Recording: `data/step3-v1` opens with its hash check", ds.version == 1,
                  f"format {ds.version}, episodes {({sp: len(ds.split(sp)) for sp in SPLITS})}")


# -- checks 1 and 2: the v2 gate set ---------------------------------------------------------
def _gate_specs():
    from .closedloop import GATE_EPISODES, episode_specs

    return episode_specs("gate", GATE_EPISODES)


def _expert_records(ctx: Ctx) -> list:
    if ctx.expert_records is None:
        from .drive import ExpertDriver, run_episodes

        ctx.expert_records = run_episodes(ExpertDriver(), _gate_specs(), shadow_expert=False)
    return ctx.expert_records


def _gate_row(records, reference) -> tuple[dict, dict]:
    from .closedloop import gates, metrics

    m = metrics(records, reference=reference, flips=True)
    return m["total"], gates(m["total"], "v2")


def _gates_str(g: Mapping) -> str:
    def v(x):
        return "—" if x["value"] is None else f"{x['value']:.3f}"

    return ", ".join(f"{k} {v(x)} {'✓' if x['pass'] else '✗'}" for k, x in g.items())


def check_expert(ctx: Ctx) -> Result:
    recs = _expert_records(ctx)
    total, g = _gate_row(recs, recs)
    crashes = sum(r.score.crashed for r in recs)
    ok = all(x["pass"] for x in g.values()) and crashes == 0
    return Result("expert", "1. Clean Expert on the v2 gate set: PASS on all four gates, 0 crashes", ok,
                  f"{len(recs)} episodes, {crashes} crashes; {_gates_str(g)}",
                  {"gates": g, "crashes": crashes, "episodes": len(recs)})


def check_saboteurs(ctx: Ctx) -> Result:
    from .drive import SaboteurDriver, run_episodes

    ref = _expert_records(ctx)
    specs = _gate_specs()
    rows, ok = {}, True
    for name, want in SABOTEUR_FAILS.items():
        recs = run_episodes(SaboteurDriver(name), specs)
        _, g = _gate_row(recs, ref)
        failed = {k for k, x in g.items() if not x["pass"]}
        rows[name] = {"failed": sorted(failed), "want": sorted(want), "ok": failed == want, "gates": g}
        ok &= failed == want
    summ = "; ".join(f"{n}: {{{', '.join(r['failed'])}}} {'✓' if r['ok'] else '✗ want {' + ', '.join(r['want']) + '}'}"
                     for n, r in rows.items())
    return Result("saboteurs", "2. Each Saboteur fails exactly its gate on the v2 gate set", ok, summ, rows)


# -- check 3: Observer parity ----------------------------------------------------------------
@lru_cache(maxsize=1)
def _val_windows(data: str, look: str):
    es = open_dataset(data, check=False).split("val")
    w = es.windows(horizon=1, future_frames=(), clean_future=False, look=look)  # every t in [0, T − 1]
    return es, w, {(int(e), int(t)): i for i, (e, t) in enumerate(w.index)}


def _parity_episode(job: tuple[str, str, int]) -> tuple[int, int, str | None]:
    """(episode, Ticks compared, first mismatch or None) for one val episode."""
    data, look, e = job
    es, w, by_t = _val_windows(data, look)
    ep = es.episode(e)
    obs = Observer()
    states = [State(*map(float, r)) for r in ep.states]
    obs.reset(es.track(e), es.look(e, look), states[0], ep.direction, ep.instruction, ep.seed)
    for t in range(ep.length):
        if t:
            obs.step(states[t])
        o = obs.observation()
        item = w[by_t[(e, t)]]
        if not np.array_equal(o.frames[0], item["obs_frames"]):
            return e, t, f"episode {e} Tick {t}: Frames differ"
        if not (o.speed[0] == item["speed_reading"] and o.speed.dtype == item["speed_reading"].dtype):
            return e, t, f"episode {e} Tick {t}: speed reading {o.speed[0]!r} vs {item['speed_reading']!r}"
        if o.instruction[0] != item["instruction"] or obs.direction != DIRECTIONS[int(item["direction"])]:
            return e, t, f"episode {e} Tick {t}: Instruction or Direction differ"
    return e, ep.length, None


def check_parity(ctx: Ctx) -> Result:
    es = open_dataset(ctx.data, check=False).split("val")
    n = len(es) if ctx.parity_episodes is None else min(ctx.parity_episodes, len(es))
    jobs = [(str(ctx.data), "train", e) for e in range(n)]
    workers = ctx.workers or 8
    ticks, bad = 0, []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _, t, err in pool.map(_parity_episode, jobs, chunksize=max(1, n // (workers * 8))):
            ticks += t
            if err:
                bad.append(err)
    ok = not bad and n > 0
    return Result("parity", "3. Observer parity: Observer replay = `windows()` bit for bit (val)", ok,
                  f"{n} val episodes, {ticks} Observations (Frames t − 6 / t − 3 / t incl. Pre-history, speed "
                  f"reading, Instruction): {'identical' if ok else bad[0]}",
                  {"episodes": n, "observations": ticks, "mismatches": bad[:20]})


# -- check 4: Fork references ----------------------------------------------------------------
def check_fork_refs(ctx: Ctx) -> Result:
    from .evaluate import label_check

    r = label_check(open_dataset(ctx.data, check=False), split="val")
    ok = r["n_windows"] > 0 and r["commit"] >= COMMIT_MIN and r["follow"] >= FOLLOW_MIN
    return Result("fork_refs", "4. Fork-reference sanity: clean labels commit ≥ 0.99, follow = 1.0 (val)", ok,
                  f"commit {r['commit']:.4f}, follow {r['follow']:.4f} on {r['n_windows']} Fork Windows", r)


# -- check 5: v1 reproduction ----------------------------------------------------------------
def _numeric_leaves(obj, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            out.update(_numeric_leaves(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(_numeric_leaves(v, f"{prefix}[{i}]"))
    elif isinstance(obj, (bool, np.bool_)):
        out[prefix] = float(obj)
    elif isinstance(obj, (int, float, np.integer, np.floating)) and obj is not None:
        out[prefix] = float(obj)
    return out


def compare(stored: Mapping, fresh: Mapping, tol: float = OFFLINE_TOL) -> dict:
    """Every numeric leaf of `stored` against `fresh` (absolute, or relative for values above 1): the count, the
    largest deviation, and the leaves out of tolerance or missing."""
    a, b = _numeric_leaves(stored), _numeric_leaves(fresh)
    worst, bad, missing = 0.0, [], [k for k in a if k not in b]
    for k, x in a.items():
        if k not in b:
            continue
        y = b[k]
        if math.isnan(x) and math.isnan(y):
            continue
        d = abs(x - y) / max(1.0, abs(x))
        worst = max(worst, d)
        if not d <= tol:
            bad.append({"key": k, "stored": x, "fresh": y})
    return {"compared": len(a) - len(missing), "max_dev": worst, "out_of_tol": bad[:20], "missing": missing[:20],
            "ok": not bad and not missing and len(a) > 0}


def v1_closedloop_match(step9: Mapping, run: Mapping) -> dict:
    """Step 9's gate row against a `--sets v1` gate run of `wam-v1` (§13 tolerance)."""
    def driver_total(m):
        return next(r for r in m["rows"] if r["role"] == "driver" and r["condition"] == "none")["metrics"]["total"]

    def counts(t):  # rates back to episode / Passage counts
        n, m = t["episodes"], t["any_scored_passages"]
        return {"crashes": t["crashes"], "followed": round(t["instruction_followed_rate"] * n),
                "any_outer": round((t["outer_fraction"] or 0.0) * m), "any_scored": m}

    a, b = driver_total(step9), driver_total(run)
    ca, cb = counts(a), counts(b)
    rows = {k: {"step9": ca[k], "now": cb[k], "ok": abs(ca[k] - cb[k]) <= COUNT_TOL} for k in ca}
    la, lb = a["frac_laps_mean"], b["frac_laps_mean"]
    rows["frac_laps_mean"] = {"step9": la, "now": lb, "ok": abs(la - lb) <= LAPS_TOL}
    return {"rows": rows, "ok": run.get("sets") == "v1" and run.get("mode") == "gate" and all(r["ok"] for r in rows.values()),
            "verdict_step9": step9.get("verdict"), "verdict_now": run.get("verdict")}


def _latest_v1_run(runs: Path) -> Path | None:
    for p in sorted(runs.glob("*-wam-v1-v1sets"), reverse=True):
        try:
            m = json.loads((p / "metrics.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        if m.get("mode") == "gate" and m.get("sets") == "v1":
            return p
    return None


def check_v1(ctx: Ctx) -> Result:
    from . import compressor as C
    from . import evaluate as E
    from . import policy as P

    parts = {}
    # vae-v1: Step 4 carcheck numbers on data/step3-v1
    card = json.loads((ctx.root / "vae-v1" / "card.json").read_text())
    comp = C.load("vae-v1", ctx.device or card.get("device"), root=ctx.root)
    res = C.evaluate(comp, ctx.v1_data, card["config"]["eval_frames"], quiet=True)["summary"]
    fresh = {"clean": res["clean"]["all"], "noisy": res["noisy"]["all"],  # the card's shape (compressor.promote)
             "probes": {p: v["all"] for p, v in res["probes"].items()},
             "clean_slices": {k: v for k, v in res["clean"].items() if k != "all"}}
    parts["vae-v1"] = compare(card["check"], fresh)
    # wam-v1: offline Step 7 metrics, pooled references on v1 data
    card = json.loads((ctx.root / "wam-v1" / "card.json").read_text())
    pol = P.load("wam-v1", ctx.device or card.get("device"), root=ctx.root)
    out = E.evaluate(pol, open_dataset(ctx.v1_data, check=False), sz=E.sizes(None), quiet=True)
    stored = {k: card["metrics"][k] for k in ("gates", "general", "fork", "report")}
    parts["wam-v1"] = {**compare(stored, {k: out[k] for k in stored}),
                       "eval_data_sha256": out["eval_data_sha256"] == card["eval_data_sha256"],
                       "fork_references": out["fork_references"]}
    parts["wam-v1"]["ok"] &= parts["wam-v1"]["eval_data_sha256"] and out["fork_references"] == "pooled"
    # closed loop: a `--sets v1` gate run against Step 9
    run = ctx.v1_closedloop or _latest_v1_run(ctx.runs.parent / "drive")
    if run is None:
        from .closedloop import main as cl_main

        print("no `--sets v1` gate run of wam-v1 found: running one (≈ 46 min on MPS)", flush=True)
        cl_main(["eval", "wam-v1", "--sets", "v1"] + (["--device", ctx.device] if ctx.device else []))
        run = _latest_v1_run(ctx.runs.parent / "drive")
    m = v1_closedloop_match(json.loads((STEP9_RUN / "metrics.json").read_text()),
                            json.loads((Path(run) / "metrics.json").read_text()))
    parts["closed loop"] = {**m, "run": _rel(run)}
    ok = all(p["ok"] for p in parts.values())
    cl = parts["closed loop"]["rows"]
    summ = (f"vae-v1 carcheck: {parts['vae-v1']['compared']} numbers, max dev {parts['vae-v1']['max_dev']:.1e}; "
            f"wam-v1 offline: {parts['wam-v1']['compared']} numbers, max dev {parts['wam-v1']['max_dev']:.1e}, "
            f"eval set hash {'=' if parts['wam-v1']['eval_data_sha256'] else '≠'}; closed loop `{_rel(run)}` vs Step 9: "
            + ", ".join(f"{k} {r['now']:.4g} vs {r['step9']:.4g}" if isinstance(r['now'], float) else
                        f"{k} {r['now']} vs {r['step9']}" for k, r in cl.items()))
    return Result("v1", "5. v1 reproduction (SPEC §13)", ok, summ, parts)


# -- check 6: readout smoke run --------------------------------------------------------------
def check_readout(ctx: Ctx) -> Result:
    from . import encoder as E
    from . import readout as R

    enc = E.load("vae-v1", device=ctx.device, root=ctx.root)
    ds = open_dataset(ctx.data, check=False)
    ro = R.fit(enc, ds, **({"n_train": ctx.readout_n_train} if ctx.readout_n_train else {}))
    res = R.evaluate(enc, ro, ds, "val", workers=ctx.workers)
    empty = []
    for key in R.CELLS:
        cell = res["cells"].get(key)
        if cell is None or cell["frames"] != res["n_picks"] or any(
                v is None or not math.isfinite(v) for v in _numeric_leaves(
                    {k: cell[k] for k in ("lateral_m", "rel_heading_deg", "branch_acc")}).values()):
            empty.append(key)
    gate = res["cells"]["gate"]
    ok = not empty
    return Result("readout", "6. Readout smoke run: `wam.readout eval vae-v1 --split val` fills every cell", ok,
                  f"{len(R.CELLS) - len(empty)} / {len(R.CELLS)} cells × {res['n_picks']} Frames; gate cell lateral "
                  f"p95 {gate['lateral_m']['p95']:.3f} m, rel. heading p95 {gate['rel_heading_deg']['p95']:.1f}° "
                  f"(readout version {R.RECIPE['version']}; vae-v1 is a v1 Encoder: reported, not gated)", {"empty": empty, "result": res,
                                                                       "report": R.report(res, "vae-v1")})


# -- check 7: privilege ----------------------------------------------------------------------
class _Spy:
    """A learned (unprivileged) Driver that records what it is given and drives straight."""
    name = "spy"
    privileged = False
    needs_frames = True
    horizon = 1

    def __init__(self) -> None:
        self.reset_args = None
        self.priv: list = []
        self.obs: list = []

    def reset(self, specs, envs, states, infos, observers) -> None:
        self.reset_args = (specs, envs, states, infos, observers)

    def act(self, rows, tick, obs, privileged):
        self.priv.append(privileged)
        self.obs.append(isinstance(obs, Observation) and len(obs) == len(rows))
        return np.tile(np.array([0.0, 0.3]), (len(rows), 1))


def check_privilege(ctx: Ctx) -> Result:
    from toycar.dataset import open_dataset as _open

    from . import data as W
    from .drive import PublicSpec, run_episodes

    specs = _gate_specs()[:6]
    spy = _Spy()
    run_episodes(spy, specs, max_steps=12)
    pspecs, envs, states, infos, observers = spy.reset_args
    reset_ok = (envs is None and states is None and infos is None and len(observers) == len(specs)
                and all(type(p) is PublicSpec for p in pspecs))
    act_ok = bool(spy.priv) and all(p is None for p in spy.priv) and all(spy.obs)
    es = _open(ctx.data, check=False).split("train")
    refused = {}
    for cls, kw in ((W.FrameSampler, {}), (W.ClipSampler, {"offsets": (0,)}), (W.WindowSampler, {})):
        for look in ("heldout", "dim"):
            try:
                cls(es, seed=0, stream=0, look=look, **kw)
                refused[f"{cls.__name__}({look})"] = False
            except ValueError:
                refused[f"{cls.__name__}({look})"] = True
    ok = reset_ok and act_ok and all(refused.values())
    return Result("privilege", "7. Privilege: learned Drivers never see the State; samplers render the train Look only",
                  ok, f"reset: PublicSpec + None envs / States / infos {'✓' if reset_ok else '✗'}; act: "
                  f"privileged=None on {len(spy.priv)} calls {'✓' if act_ok else '✗'}; samplers refuse other Looks "
                  f"{sum(refused.values())} / {len(refused)}", {"reset": reset_ok, "act": act_ok, "samplers": refused})


CHECKS: dict[str, Callable[[Ctx], Result]] = {
    "recording": check_recording, "verify": check_verify, "v1_data": check_v1_data,
    "expert": check_expert, "saboteurs": check_saboteurs, "parity": check_parity, "fork_refs": check_fork_refs,
    "v1": check_v1, "readout": check_readout, "privilege": check_privilege,
}


# -- report ----------------------------------------------------------------------------------
def report_md(results: Sequence[Result], cfg: Mapping) -> str:
    ok = all(r.passed for r in results)
    lines = [f"# World v2 hand-off certificate: {'PASS' if ok else 'FAIL'}", "",
             f"Dataset `{cfg['data']}`, v1 data `{cfg['v1_data']}`, commit `{cfg['git_commit']}`"
             + (" (dirty)" if cfg["git_dirty"] else "") + f", {cfg['created']}.", "",
             "| Check | Result | Details | Time |", "|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r.title} | {'PASS' if r.passed else '**FAIL**'} | {r.summary} | {r.seconds:.0f} s |")
    for r in results:
        if r.key == "readout" and "report" in r.detail:
            lines += ["", r.detail["report"].replace("# Readout", "## Readout (check 6)")]
    return "\n".join(lines) + "\n"


def _jsonable(o):
    if isinstance(o, Mapping):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_jsonable(v) for v in (sorted(o) if isinstance(o, set) else o)]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, Path):
        return _rel(o)
    return o


def run(ctx: Ctx, keys: Sequence[str]) -> list[Result]:
    out = []
    for k in keys:
        print(f"[{k}] …", flush=True)
        t0 = time.time()
        r = CHECKS[k](ctx)
        r.seconds = time.time() - t0
        print(f"[{k}] {'PASS' if r.passed else 'FAIL'} ({r.seconds:.0f} s): {r.summary}", flush=True)
        out.append(r)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wam.certify", description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--v1-data", type=Path, default=V1_DATA)
    ap.add_argument("--only", nargs="+", choices=list(CHECKS), help="run these checks only (default: all)")
    ap.add_argument("--v1-closedloop", type=Path,
                    help="a `closedloop eval wam-v1 --sets v1` gate run (default: the newest; runs one if none)")
    ap.add_argument("--parity-episodes", type=int, help="replay only the first N val episodes")
    ap.add_argument("--readout-n-train", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--device", choices=("mps", "cuda", "cpu"))
    ap.add_argument("--runs", type=Path, default=Path("runs/certify"))
    ap.add_argument("--root", type=Path, default=CHECKPOINTS, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    keys = a.only or list(CHECKS)
    ctx = Ctx(a.data, a.v1_data, a.runs, a.root, a.workers, a.device, a.v1_closedloop, a.parity_episodes,
              a.readout_n_train)
    run_dir = _new_run_dir(a.runs, "certificate" if not a.only else "partial")
    commit, dirty = _git_info()
    cfg = {"data": _rel(a.data), "v1_data": _rel(a.v1_data), "checks": keys, "git_commit": commit,
           "git_dirty": dirty, "created": _now(), "argv": list(sys.argv[1:] if argv is None else argv)}
    with open(run_dir / "stdout.txt", "a") as so, contextlib.redirect_stdout(_Tee(sys.stdout, so)):
        print(f"world v2 certificate → {_rel(run_dir)}", flush=True)
        results = run(ctx, keys)
        ok = all(r.passed for r in results)
        (run_dir / "certificate.json").write_text(json.dumps(_jsonable(
            {**cfg, "verdict": "PASS" if ok else "FAIL",
             "checks": [{"key": r.key, "title": r.title, "passed": r.passed, "summary": r.summary,
                         "seconds": round(r.seconds, 1),
                         "detail": {k: v for k, v in r.detail.items() if k != "report"}} for r in results]}),
            indent=1) + "\n")
        (run_dir / "report.md").write_text(report_md(results, cfg))
        print(f"\ncertificate: {'PASS' if ok else 'FAIL'} → {_rel(run_dir / 'report.md')}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
