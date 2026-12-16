"""Run one job on a rented Vast.ai GPU, end to end (world v2 WAM gap, "DAgger on sup16"): rent the cheapest
offer that meets the criteria, set it up, run, copy the results back, check them, destroy the instance.

    uv run python -m wam.vast run --name dagger-r1 --upload data/step3-v2 runs/wam/<run> ... \\
        --fetch data/dagger-sup16/round-1 'runs/wam/*-dagger-r1' --max-hours 2 -- '<remote command>'
    uv run python -m wam.vast ledger          # rented spending so far, against the budget
    uv run python -m wam.vast offers          # the offers that meet the criteria, cheapest first

The Vast CLI (`vastai`, or `uvx vastai`) must be logged in on this Mac (`vastai set api-key …`); the API key
never leaves the Mac. The machine gets the code as a git bundle of `master` (no other refs), the uploads by
rsync, and an SSH key used only for Vast (`~/.ssh/id_ed25519_vast`, registered with `vastai create ssh-key`).
The instance is destroyed after the fetched results check out, or after a failed job once its log is fetched;
if fetching fails it is left running and the command says so loudly. Every rental is recorded in
`runs/vast-ledger.jsonl` (id, $/h, start, end, cost), and a job is refused if the ledger plus its worst case
(`--max-hours` × $/h) would pass the budget.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .runs import REPO, _now

BUDGET_USD = 20.0
LEDGER = REPO / "runs" / "vast-ledger.jsonl"
PRIOR_USD = 1.10  # the hand-rented session of 2026-12-16 (setup, checks, the two full-length Runs)
SSH_KEY = Path.home() / ".ssh" / "id_ed25519_vast"
IMAGE = "vastai/base-image:@vastai-automatic-tag"
DISK_GB = 40
EUROPE = ("SE,UA,GB,PL,PT,SI,DE,IT,CH,LT,GR,FI,IS,AT,FR,RO,MD,HU,NO,MK,BG,ES,HR,NL,CZ,EE,LV,BE,DK,AD,AL,BA,BY,CY,"
          "IE,LI,LU,MC,ME,MT,RS,SK,SM,VA,XK")
QUERY = ("gpu_name=RTX_4090 num_gpus=1 verified=True rentable=True rented=False reliability>=0.98 "
         f"cuda_vers>=13.0 cpu_ram>=32 cpu_cores_effective>=12 inet_down>=500 disk_space>={DISK_GB} direct_port_count>=1 "
         f"geolocation in [{EUROPE}]")
REMOTE = "/workspace/world-action-model"
POLL_S = 60
PROBE_BYTES = 8_000_000
PROBE_TIMEOUT_S = 90
MIN_UPLOAD_MBS = 1.0  # MB/s from this Mac; slower hosts are destroyed and the next offer tried
TRIES = 3  # hosts actually rented and found slow or broken
MAX_OFFERS = 12  # offers looked at, counting ones taken before we could rent them


# -- the Vast CLI -----------------------------------------------------------------------------------
def _cli() -> list[str]:
    if shutil.which("vastai"):
        return ["vastai"]
    if shutil.which("uvx"):
        return ["uvx", "vastai"]
    raise RuntimeError("no Vast CLI: `uv tool install vastai`, then `vastai set api-key <key>`")


def vast(*args: str, raw: bool = True):
    """Run `vastai args… [--raw]`; JSON output parsed when raw."""
    cmd = [*_cli(), *args, *(["--raw"] if raw else [])]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if out.returncode:
        raise RuntimeError(f"`vastai {' '.join(args)}` failed: {out.stderr.strip() or out.stdout.strip()}")
    if not raw:
        return out.stdout
    try:
        return json.loads(out.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"`vastai {' '.join(args)}` answered: {(out.stdout or out.stderr).strip()[:300]}") from None


def offers(query: str = QUERY) -> list[dict]:
    """Offers meeting the criteria, cheapest first, without machines that failed us before (ledger `bad_host`)."""
    bad = [e for e in ledger() if e.get("bad_host")]
    machines, ids = {e.get("machine") for e in bad} - {None}, {e.get("offer") for e in bad}
    return [o for o in vast("search", "offers", query, "-o", "dph_total")
            if o.get("machine_id") not in machines and o.get("id") not in ids]


# -- the ledger ---------------------------------------------------------------------------------------
def ledger() -> list[dict]:
    if not LEDGER.exists():
        return []
    return [json.loads(x) for x in LEDGER.read_text().splitlines() if x.strip()]


def spent() -> float:
    return PRIOR_USD + sum(float(e.get("cost_usd") or 0.0) for e in ledger())


def _record(entry: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps(entry) + "\n")


# -- ssh / rsync -------------------------------------------------------------------------------------
class Machine:
    def __init__(self, host: str, port: int) -> None:
        self.host, self.port = host, port
        self.opts = ["-i", str(SSH_KEY), "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=accept-new",
                     "-o", "ServerAliveInterval=30", "-o", "ConnectTimeout=20", "-o", "LogLevel=ERROR", "-p", str(port)]

    def ssh(self, cmd: str, check: bool = True, capture: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(["ssh", *self.opts, f"root@{self.host}", cmd], capture_output=capture, text=True,
                              check=check)

    def rsync(self, src: str, dst: str, timeout: float | None = None) -> None:
        e = "ssh " + " ".join(shlex.quote(o) for o in self.opts)
        subprocess.run(["rsync", "-a", "-e", e, src, dst], check=True, timeout=timeout)

    def remote(self, path: str) -> str:
        return f"root@{self.host}:{path}"


def _wait_running(iid: int, timeout_s: float = 1200) -> Machine:
    t0 = time.time()
    while True:
        inst = vast("show", "instance", str(iid))
        st = inst.get("actual_status")
        if st == "running" and inst.get("ssh_host"):
            url = vast("ssh-url", str(iid), raw=False).strip()  # ssh://root@HOST:PORT
            host, port = url.split("@", 1)[1].rsplit(":", 1)
            m = Machine(host, int(port))
            for _ in range(20):
                if m.ssh("true", check=False).returncode == 0:
                    return m
                time.sleep(15)
            raise RuntimeError(f"instance {iid} runs but ssh to {host}:{port} fails")
        if time.time() - t0 > timeout_s:
            raise RuntimeError(f"instance {iid} not running after {timeout_s / 60:.0f} min (status {st!r})")
        print(f"  instance {iid}: {st or 'starting'}, {(time.time() - t0) / 60:.1f} min", flush=True)
        time.sleep(20)


# -- one job ------------------------------------------------------------------------------------------
class _Slow(Exception):
    pass


class _Gone(_Slow):
    """The offer was taken before we could rent it: nothing was rented, so it doesn't count as a try."""


def _upload_speed(m: Machine) -> float:
    """MB/s of an 8 MB rsync from this Mac to the machine (incompressible bytes)."""
    probe = REPO / "runs" / "vast-probe.bin"
    probe.parent.mkdir(exist_ok=True)
    probe.write_bytes(os.urandom(PROBE_BYTES))
    t0 = time.time()
    try:
        m.rsync(str(probe), m.remote("/tmp/vast-probe.bin"), timeout=PROBE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return PROBE_BYTES / 1e6 / PROBE_TIMEOUT_S / 10  # far below MIN_UPLOAD_MBS
    return PROBE_BYTES / 1e6 / max(time.time() - t0, 1e-3)


def run(name: str, command: str, uploads: list[str], fetch: list[str], *, max_hours: float,
        budget: float = BUDGET_USD, keep: bool = False) -> int:
    """Rent the cheapest offer that meets the criteria and uploads fast enough (up to TRIES offers), run."""
    for u in uploads:
        if not (REPO / u).exists():
            raise FileNotFoundError(u)
    cands = offers()
    if not cands:
        raise RuntimeError("no offer meets the criteria right now; try again later")
    tries = 0
    try:
        for off in cands[:MAX_OFFERS]:
            try:
                return _run_on(off, name, command, uploads, fetch, max_hours=max_hours, budget=budget, keep=keep)
            except _Gone as exc:
                print(f"[{name}] {exc}; trying the next offer", flush=True)
            except _Slow as exc:
                print(f"[{name}] {exc}; trying the next offer", flush=True)
                tries += 1
                if tries >= TRIES:
                    break
        print(f"[{name}] no fast enough host after {tries} rented and {MAX_OFFERS} offers at most", flush=True)
        return 1
    finally:
        if not keep:
            _sweep(name)


def _sweep(name: str) -> None:
    """Destroy any instance still labelled for this job (e.g. rented by a create call whose answer was lost),
    unless the ledger says it was left running on purpose (results not fetched)."""
    kept = {e["instance"] for e in ledger() if e.get("left_running")}
    try:
        insts = vast("show", "instances")
    except RuntimeError as exc:
        print(f"[{name}] !!! could not list instances to sweep ({exc}); check `vastai show instances`", flush=True)
        return
    for inst in insts:
        if inst.get("label") == f"wam-{name}" and inst["id"] not in kept:
            vast("destroy", "instance", str(inst["id"]), "-y", raw=False)
            print(f"[{name}] swept leftover instance {inst['id']}", flush=True)


def _run_on(off: dict, name: str, command: str, uploads: list[str], fetch: list[str], *, max_hours: float,
            budget: float, keep: bool) -> int:
    dph = float(off["dph_total"])
    worst = max_hours * dph
    if spent() + worst > budget:
        raise RuntimeError(f"refused: spent ${spent():.2f} + worst case ${worst:.2f} ({max_hours} h × ${dph:.3f}) "
                           f"passes the ${budget:.0f} budget")
    print(f"[{name}] offer {off['id']}: ${dph:.3f}/h, {off.get('geolocation')}, {off.get('cpu_cores_effective', 0):.0f} "
          f"cores, {off.get('cpu_ram', 0) / 1000:.0f} GB, reliability {off.get('reliability', 0):.3f}; "
          f"spent so far ${spent():.2f} of ${budget:.0f}", flush=True)
    try:
        res = vast("create", "instance", str(off["id"]), "--image", IMAGE, "--disk", str(DISK_GB), "--ssh", "--direct",
                   "--label", f"wam-{name}", "--cancel-unavail")
        iid = int(res["new_contract"])
    except (RuntimeError, KeyError, TypeError, ValueError) as exc:
        raise _Gone(f"offer {off['id']} could not be rented ({exc})") from None
    t_start = time.time()
    entry = {"name": name, "instance": iid, "offer": off["id"], "machine": off.get("machine_id"), "dph": dph,
             "start": _now()}
    ok_fetch, rc, slow = False, None, None
    try:
        try:
            m = _wait_running(iid)
            mbs = _upload_speed(m)
        except Exception as exc:  # noqa: BLE001: a host that won't start or connect counts as a bad host
            mbs, m = 0.0, None
            print(f"[{name}] instance {iid} failed to start or connect: {exc}", flush=True)
        if m is not None:
            print(f"[{name}] instance {iid} up at {m.host}:{m.port} after {(time.time() - t_start) / 60:.1f} min; "
                  f"upload {mbs:.1f} MB/s", flush=True)
        if mbs < MIN_UPLOAD_MBS:
            slow = f"upload to instance {iid} only {mbs:.2f} MB/s (< {MIN_UPLOAD_MBS})"
            entry.update({"slow_upload_mbs": round(mbs, 2), "bad_host": True})
        else:
            _setup(m, uploads)
            rc = _job(m, name, command, max_hours, t_start)
            ok_fetch = _fetch(m, name, fetch if rc == 0 else [])
    except Exception as exc:  # noqa: BLE001: log, then decide about the instance below
        print(f"[{name}] ERROR: {exc}", flush=True)
    finally:
        hours = (time.time() - t_start) / 3600
        fetched_all = ok_fetch and (rc != 0 or all(glob.glob(str(REPO / f)) for f in fetch))
        if (keep and slow is None) or (rc == 0 and not fetched_all):
            print(f"[{name}] !!! instance {iid} LEFT RUNNING (${dph:.3f}/h): "
                  + ("--keep" if keep else "results not all fetched") + f". Destroy it with `vastai destroy instance {iid} -y`"
                  " once the results are safe.", flush=True)
            entry.update({"end": None, "cost_usd": round(hours * dph, 3), "left_running": True})
        else:
            vast("destroy", "instance", str(iid), "-y", raw=False)
            entry.update({"end": _now(), "cost_usd": round(hours * dph, 3)})
            print(f"[{name}] instance {iid} destroyed after {hours:.2f} h, ≈ ${hours * dph:.2f}; "
                  f"spent ${spent() + hours * dph:.2f} of ${budget:.0f}", flush=True)
        entry.update({"exit": rc, "fetched": ok_fetch})
        _record(entry)
    if slow:
        raise _Slow(slow)
    return 0 if rc == 0 and ok_fetch else 1


def _setup(m: Machine, uploads: list[str]) -> None:
    bundle = REPO / "runs" / "vast-master.bundle"
    subprocess.run(["git", "-C", str(REPO), "bundle", "create", str(bundle), "master"], check=True,
                   capture_output=True)
    m.ssh(f"mkdir -p /workspace && rm -rf {REMOTE}")
    m.rsync(str(bundle), m.remote("/workspace/master.bundle"))
    m.ssh(f"git clone -q -b master /workspace/master.bundle {REMOTE}")
    for u in uploads:
        parent = str(Path(u).parent)
        m.ssh(f"mkdir -p {REMOTE}/{parent}")
        src = str(REPO / u) + ("/" if (REPO / u).is_dir() else "")
        dst = f"{REMOTE}/{u}" + ("/" if (REPO / u).is_dir() else "")
        m.rsync(src, m.remote(dst))
    t0 = time.time()
    m.ssh(f"cd {REMOTE} && uv sync --locked -q")
    print(f"  setup done: code, {len(uploads)} uploads, uv sync {time.time() - t0:.0f} s", flush=True)


def _job(m: Machine, name: str, command: str, max_hours: float, t_start: float) -> int:
    log = f"{REMOTE}/runs/vast-{name}.log"
    m.ssh(f"mkdir -p {REMOTE}/runs && cd {REMOTE} && nohup bash -c {shlex.quote(command + '; echo EXIT=$?')} "
          f"> {log} 2>&1 < /dev/null &")
    last = ""
    while True:
        time.sleep(POLL_S)
        r = m.ssh(f"tail -n 3 {log}", check=False)
        lines = [x for x in r.stdout.splitlines() if x.strip() and "Warning" not in x]
        if lines and lines[-1] != last:
            last = lines[-1]
            print(f"  [{name} {(time.time() - t_start) / 60:5.1f} min] {last}", flush=True)
        done = [x for x in r.stdout.splitlines() if x.startswith("EXIT=")]
        if done:
            return int(done[-1].split("=", 1)[1])
        if time.time() - t_start > max_hours * 3600:
            print(f"[{name}] over --max-hours {max_hours}: stopping the job", flush=True)
            m.ssh("pkill -f 'python -m wam' || true", check=False)
            return 124


def _fetch(m: Machine, name: str, fetch: list[str]) -> bool:
    (REPO / "runs").mkdir(exist_ok=True)
    try:
        m.rsync(m.remote(f"{REMOTE}/runs/vast-{name}.log"), str(REPO / "runs" / f"vast-{name}.log"))
        for f in fetch:
            r = m.ssh(f"cd {REMOTE} && ls -d {f}", check=False)
            paths = r.stdout.split()
            if not paths:
                print(f"  fetch: nothing matches {f!r} on the machine", flush=True)
                return False
            for p in paths:
                (REPO / p).parent.mkdir(parents=True, exist_ok=True)
                m.rsync(m.remote(f"{REMOTE}/{p}"), str((REPO / p).parent) + "/")
                print(f"  fetched {p}", flush=True)
    except subprocess.CalledProcessError as exc:
        print(f"  fetch failed: {exc}", flush=True)
        return False
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wam.vast", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="rent, set up, run one job, fetch, destroy")
    r.add_argument("--name", required=True)
    r.add_argument("--upload", nargs="*", default=[], help="repo-relative paths to copy to the machine")
    r.add_argument("--fetch", nargs="*", default=[], help="repo-relative paths or globs to copy back")
    r.add_argument("--max-hours", type=float, required=True, help="stop the job after this long")
    r.add_argument("--budget", type=float, default=BUDGET_USD)
    r.add_argument("--keep", action="store_true", help="leave the instance running afterwards")
    r.add_argument("command", help="the remote command, run in the repo root (after `--`)")
    sub.add_parser("ledger", help="rented spending so far")
    sub.add_parser("offers", help="offers meeting the criteria, cheapest first")
    a = ap.parse_args(argv)
    if a.cmd == "ledger":
        for e in ledger():
            print(f"{e['start']}  {e['name']:<16} instance {e['instance']}  ${e['dph']:.3f}/h  ${e.get('cost_usd', 0):.2f}"
                  + ("  LEFT RUNNING" if e.get("left_running") else ""))
        print(f"spent ${spent():.2f} of ${BUDGET_USD:.0f} (incl. ${PRIOR_USD:.2f} before the ledger)")
        return 0
    if a.cmd == "offers":
        for o in offers()[:10]:
            print(f"{o['id']:>10}  ${o['dph_total']:.3f}/h  {o.get('geolocation')}  {o.get('cpu_cores_effective', 0):.0f} "
                  f"cores  {o.get('cpu_ram', 0) / 1000:.0f} GB  rel {o.get('reliability', 0):.3f}  "
                  f"↓{o.get('inet_down', 0):.0f} Mb/s  CUDA {o.get('cuda_max_good')}")
        return 0
    os.chdir(REPO)
    return run(a.name, a.command, a.upload, a.fetch, max_hours=a.max_hours, budget=a.budget, keep=a.keep)


if __name__ == "__main__":
    sys.exit(main())
