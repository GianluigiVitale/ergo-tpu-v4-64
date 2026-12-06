"""Host preflight (stdlib only; prints one JSON report): python/venv, jax/jaxlib/libtpu versions, `sudo -n fuser
/dev/accel*` (must be empty AND must have run: a failing sudo is a problem, fail closed), the co-tenant pause file
(`--pause-file ~/pause/STOP`, must exist), required files (`--need-file`, e.g. rank 0's tokenizer.json), /dev/shm
free space, Linger, clock (the controller computes the skew), coordinator reachability (group F, DESIGN §8).

Host RAM / disk rules (PLAN §1 + PF-OPS; DR#8, DR#30, LS 3.15): refuse if the user.slice cgroup headroom
(`memory.max - memory.current`; the cap is shared with co-tenants and our /dev/shm counts) minus the planned shm
writes is < 60 GB [E], or MemAvailable minus the planned shm writes is < 120 GB, or if the TMPDIR / TPU_LOG_DIR the
worker will use are not under /dev/shm/ergo; '/' only WARNS below 2 GB free (6 of 8 roots are > 80 % used [M u5],
a percent rule would block every step). Also recorded: loadavg, boot_id, jax-cache presence. On Linux an unreadable
/proc/meminfo or user.slice cgroup fails closed; elsewhere (CPU tests) it is only a warning. GB = 1e9 bytes.
`--op hostcheck` runs just these host checks (scripts/tpu/run_single_host.sh uses it before a 1H job).

Also the other stdlib-only remote operations, all read-only except `stop` (which signals ONLY the PIDs recorded by
our own workers in <root>/runs/<run_id>/rank*.pid.json, after verifying boot id and process start ticks, and kills
only the tmux session `ergo-<run_id>`; never pkill -f, never foreign processes):

    python3 - --op preflight [--coordinator H:P] [--need-shm-gb N] [--venv DIR] [--src DIR --rev SHA]  < preflight.py
    python3 - --op hostcheck [--planned-shm-gb N] [--tmpdir D --tpu-log-dir D]                    < preflight.py
    python3 - --op status --run-id ID                                                             < preflight.py
    python3 - --op stop --run-id ID                                                               < preflight.py
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import posixpath
import re
import shutil
import signal
import socket
import subprocess
import sys
import time

ROOT = "/dev/shm/ergo"
CGROUP = "/sys/fs/cgroup"
MEMINFO = "/proc/meminfo"
BOOT_ID = "/proc/sys/kernel/random/boot_id"
PROC = "/proc"
ORACLE_MARK = b"oracle_precompute.py"    # the B6 oracle job (host CPU; never overlaps LD1/L3/L5, PLAN §5)
IS_LINUX = sys.platform.startswith("linux")
MIN_HEADROOM_GB = 60.0         # [E] user.slice headroom after planned shm writes (PLAN §1 RAM rule)
MIN_MEM_AVAILABLE_GB = 120.0   # DR#8 (94.3 GB load + oracle + tokenizer on rank 0)
ROOT_WARN_GB = 2.0             # '/' free below this -> warning only
_NO_LIMIT = 1 << 60            # cgroup v1 "unlimited" is ~2^63


def _run(argv, timeout=20):
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except Exception as e:
        return None, "", repr(e)


def accel_holders() -> dict:
    """`checked` is True only when `sudo -n fuser` itself works (fuser exits 1 both for "no holder" and for errors,
    so sudo is probed separately with `fuser -V`) and its stderr carries no sudo error."""
    devs = sorted(glob.glob("/dev/accel*"))
    if not devs:
        return {"devices": [], "pids": [], "checked": False, "error": "no /dev/accel* devices"}
    rc0, _, err0 = _run(["sudo", "-n", "fuser", "-V"])
    if rc0 != 0:
        return {"devices": devs, "pids": [], "checked": False,
                "error": f"sudo -n fuser unavailable (rc={rc0}): {err0.strip()[-200:]}"}
    rc, out, err = _run(["sudo", "-n", "fuser", *devs])
    pids = sorted({int(x) for x in re.findall(r"\d+", out)})
    lock = None
    if os.path.exists("/tmp/libtpu_lockfile"):
        rc2, out2, _ = _run(["sudo", "-n", "fuser", "/tmp/libtpu_lockfile"])
        lock = sorted({int(x) for x in re.findall(r"\d+", out2)})
    sudo_err = "sudo:" in err.lower() or "password" in err.lower()
    return {"devices": devs, "pids": pids, "checked": rc is not None and not sudo_err,
            "error": err.strip()[-200:] if (rc is None or sudo_err) else None, "libtpu_lock_pids": lock}


def venv_info(venv: str) -> dict:
    py = os.path.join(venv, "bin", "python")
    if not os.path.exists(py):
        return {"present": False}
    code = ("import json,sys\nr={'python':sys.version.split()[0]}\n"
            "from importlib import metadata as m\n"
            "for n in ('jax','jaxlib','libtpu','libtpu-nightly','numpy'):\n"
            "  try: r[n]=m.version(n)\n  except Exception: r[n]=None\nprint(json.dumps(r))")
    rc, out, err = _run([py, "-c", code], timeout=60)
    try:
        return {"present": True, **json.loads(out.strip().splitlines()[-1])}
    except Exception:
        return {"present": True, "error": (err or out)[-300:]}


def linger() -> str | None:
    user = os.environ.get("USER") or ""
    rc, out, _ = _run(["loginctl", "show-user", user, "-p", "Linger"])
    m = re.search(r"Linger=(\w+)", out or "")
    return m.group(1) if m else None


def coordinator_reachable(addr: str | None) -> bool | None:
    if not addr:
        return None
    host, _, port = addr.rpartition(":")
    try:
        with socket.create_connection((host, int(port)), timeout=3):
            return True
    except Exception:
        return False


def meminfo(path: str = MEMINFO) -> dict | None:
    """{'mem_total_gb', 'mem_available_gb'} from /proc/meminfo (kB), or None when unreadable."""
    try:
        with open(path, encoding="utf-8") as f:
            kv = {k.strip(): v for k, _, v in (ln.partition(":") for ln in f)}
        return {"mem_total_gb": round(int(kv["MemTotal"].split()[0]) * 1024 / 1e9, 1),
                "mem_available_gb": round(int(kv["MemAvailable"].split()[0]) * 1024 / 1e9, 1)}
    except Exception:
        return None


def _read_int(path: str) -> int | None:
    with open(path, encoding="utf-8") as f:
        v = f.read().strip()
    return None if v == "max" else int(v)


def cgroup_mem(base: str = CGROUP, slice_: str = "user.slice") -> dict | None:
    """user.slice memory limit / usage / headroom (cgroup v2, else v1), or None when unreadable. limit None = no cap
    (then headroom is None and only the MemAvailable rule applies)."""
    for ver, lim_f, cur_f in (("v2", f"{base}/{slice_}/memory.max", f"{base}/{slice_}/memory.current"),
                              ("v1", f"{base}/memory/{slice_}/memory.limit_in_bytes",
                               f"{base}/memory/{slice_}/memory.usage_in_bytes")):
        try:
            lim, cur = _read_int(lim_f), _read_int(cur_f)
        except Exception:
            continue
        if cur is None:
            continue
        if lim is not None and lim >= _NO_LIMIT:
            lim = None
        return {"version": ver, "limit_gb": None if lim is None else round(lim / 1e9, 1),
                "current_gb": round(cur / 1e9, 1),
                "headroom_gb": None if lim is None else round((lim - cur) / 1e9, 1)}
    return None


def _under(path: str, root: str) -> bool:
    p, r = posixpath.normpath(path), posixpath.normpath(root)
    return p == r or p.startswith(r.rstrip("/") + "/")


def _loadavg():
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except (AttributeError, OSError):
        return None


def _boot_id():
    try:
        with open(BOOT_ID, encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return None


def _du(path: str) -> int:
    tot = 0
    for d, _, fs in os.walk(path):
        for f in fs:
            try:
                tot += os.lstat(os.path.join(d, f)).st_size
            except OSError:
                pass
    return tot


def oracle_pids(proc: str = PROC) -> list[int] | None:
    """PIDs of OUR uid whose cmdline names oracle_precompute.py (read-only /proc scan; None: /proc unreadable)."""
    try:
        names = os.listdir(proc)
    except OSError:
        return None
    uid = os.getuid() if hasattr(os, "getuid") else None
    out = []
    for d in names:
        if not d.isdigit() or int(d) == os.getpid():
            continue
        try:
            if uid is not None and os.stat(os.path.join(proc, d)).st_uid != uid:
                continue
            with open(os.path.join(proc, d, "cmdline"), "rb") as f:
                if ORACLE_MARK in f.read():
                    out.append(int(d))
        except (OSError, ValueError):
            continue
    return sorted(out)


def jax_caches(root: str = ROOT) -> dict:
    """{dir name: number of top-level entries} for every <root>/jax-cache* (presence only; DR#32)."""
    out = {}
    for d in sorted(glob.glob(os.path.join(root, "jax-cache*"))):
        try:
            out[os.path.basename(d)] = len(os.listdir(d))
        except OSError:
            out[os.path.basename(d)] = None
    return out


def host_checks(args, rep: dict, problems: list, warnings: list) -> None:
    """RAM (cgroup headroom + MemAvailable), worker TMPDIR/TPU_LOG_DIR placement, '/' warn, and the recorded host
    facts. Missing attributes on `args` take the module defaults (callers may pass a bare Namespace)."""
    g = lambda k, d: d if getattr(args, k, None) is None else getattr(args, k)  # noqa: E731
    root = g("root", ROOT)
    planned = float(g("planned_shm_gb", g("need_shm_gb", 0.0)) or 0.0)
    # review:1 LOW 7: bytes already in the shm-cache dir are counted in cgroup usage and MemAvailable already; only
    # the rest is still to be written (an LD3 cache-hit run must not need twice the RAM)
    shm_dir = getattr(args, "shm_cache_dir", None)
    present_gb = None
    if shm_dir and _under(shm_dir, root) and os.path.isdir(shm_dir):
        present_gb = round(_du(shm_dir) / 1e9, 1)
        planned = max(0.0, planned - present_gb)
    min_head, min_avail = float(g("min_headroom_gb", MIN_HEADROOM_GB)), float(g("min_mem_available_gb",
                                                                                 MIN_MEM_AVAILABLE_GB))
    unreadable = problems if IS_LINUX else warnings
    mi, cg = meminfo(), cgroup_mem()
    ram = {"planned_shm_gb": planned, "min_headroom_gb": min_head, "min_mem_available_gb": min_avail,
           "meminfo": mi, "cgroup": cg, "shm_cache_present_gb": present_gb}
    if min_avail > 0:
        if mi is None:
            unreadable.append(f"MemAvailable not readable ({MEMINFO}): RAM rule not checked")
        else:
            ram["mem_available_after_gb"] = round(mi["mem_available_gb"] - planned, 1)
            if ram["mem_available_after_gb"] < min_avail:
                problems.append(f"MemAvailable {mi['mem_available_gb']} GB - planned shm {planned} GB = "
                                f"{ram['mem_available_after_gb']} GB < {min_avail} GB")
    if min_head > 0:
        if cg is None:
            unreadable.append(f"user.slice cgroup memory not readable under {CGROUP}: headroom rule not checked")
        elif cg["headroom_gb"] is not None:
            ram["headroom_after_gb"] = round(cg["headroom_gb"] - planned, 1)
            if ram["headroom_after_gb"] < min_head:
                problems.append(f"user.slice headroom {cg['headroom_gb']} GB (max {cg['limit_gb']} - current "
                                f"{cg['current_gb']}) - planned shm {planned} GB = {ram['headroom_after_gb']} GB "
                                f"< {min_head} GB")
    rep["ram"] = ram
    dirs = {"TMPDIR": getattr(args, "tmpdir", None), "TPU_LOG_DIR": getattr(args, "tpu_log_dir", None)}
    rep["worker_dirs"] = dirs
    for k, v in dirs.items():
        if not v:
            warnings.append(f"worker {k} not passed: placement under {root} not checked")
        elif not _under(v, root):
            problems.append(f"worker {k}={v} is not under {root} (a full '/' looks like a refused ssh key, DR#30)")
    try:
        du = shutil.disk_usage("/")
        rep["root_disk"] = {"free_gb": round(du.free / 1e9, 1)}
        if getattr(du, "total", None):
            rep["root_disk"]["used_pct"] = round(100.0 * (du.total - du.free) / du.total, 1)
        warn_gb = float(g("root_warn_gb", ROOT_WARN_GB))
        if rep["root_disk"]["free_gb"] < warn_gb:
            warnings.append(f"'/' free {rep['root_disk']['free_gb']} GB < {warn_gb} GB (warning only: nothing of ours "
                            f"may write to '/'; never delete there)")
    except OSError as e:
        rep["root_disk"] = {"error": repr(e)}
    rep["loadavg"] = _loadavg()
    rep["boot_id"] = _boot_id()
    rep["jax_caches"] = jax_caches(root)
    # review:1 MED 2: B6 (oracle on host CPU) never overlaps a launch; /dev/accel* stays free while it runs, so look
    # for the process itself. MED 1: report its RAM-backed leftovers (shm-clean reclaims them).
    proc = g("proc_root", PROC)
    op = oracle_pids(proc)
    rep["oracle_pids"] = op
    if op and g("allow_oracle", False):     # audit A4: only no-weights launches (W2 ici_bench / replica_gate) may overlap
        warnings.append(f"oracle_precompute.py is running (pids {op}): overlap allowed (--allow-oracle, no-weights run)")
    elif op:
        problems.append(f"oracle_precompute.py is running (pids {op}): B6 must not overlap a launch (PLAN §5)")
    elif op is None:
        (problems if IS_LINUX else warnings).append(f"{proc} not readable: oracle overlap not checked")
    rep["oracle_shm_gb"] = {n: round(_du(os.path.join(root, n)) / 1e9, 2)
                            for n in ("oracle-ckpt", "oracle-cache") if os.path.isdir(os.path.join(root, n))}


def hostcheck(args) -> dict:
    rep = {"op": "hostcheck", "hostname": socket.gethostname(), "time": time.time()}
    problems, warnings = [], []
    host_checks(args, rep, problems, warnings)
    rep["problems"], rep["warnings"], rep["ok"] = problems, warnings, not problems
    return rep


def preflight(args) -> dict:
    st = shutil.disk_usage("/dev/shm")
    rep = {
        "op": "preflight", "hostname": socket.gethostname(), "time": time.time(),
        "python3": sys.version.split()[0], "venv": venv_info(args.venv), "accel": accel_holders(),
        "shm_free_gb": round(st.free / 1e9, 1), "linger": linger(),
        "env_partial_bounds": {k: os.environ.get(k) for k in ("TPU_PROCESS_BOUNDS", "TPU_PROCESS_ADDRESSES")
                               if os.environ.get(k)},
    }
    m = re.search(r"-w-(\d+)$", rep["hostname"])
    rep["worker"] = int(m.group(1)) if m else None
    if args.src:
        try:
            with open(os.path.join(args.src, "REV"), encoding="utf-8") as f:
                rep["src_rev"] = f.read().strip()
        except Exception:
            rep["src_rev"] = None
    if args.coordinator and args.check_coordinator:
        rep["coordinator_reachable"] = coordinator_reachable(args.coordinator)
    problems = []
    if rep["accel"]["pids"]:
        problems.append(f"/dev/accel* busy: pids {rep['accel']['pids']}")
    if not rep["accel"].get("checked"):
        problems.append(f"/dev/accel* holder check did not run: {rep['accel'].get('error')}")
    if args.pause_file:
        path = os.path.expanduser(args.pause_file)
        rep["pause_file"] = {"path": path, "exists": os.path.exists(path)}
        if not rep["pause_file"]["exists"]:
            problems.append(f"other-tenant TPU jobs not paused: {path} missing")
    for f in args.need_file or ():
        ok = os.path.isfile(f)
        rep.setdefault("need_files", {})[f] = ok
        if not ok:
            problems.append(f"required file missing: {f}")
    if args.need_shm_gb and rep["shm_free_gb"] < args.need_shm_gb:
        problems.append(f"/dev/shm free {rep['shm_free_gb']} GB < {args.need_shm_gb} GB")
    v = rep["venv"]
    if not v.get("present"):
        problems.append(f"venv missing at {args.venv}")
    elif args.jax and (v.get("jax") != args.jax or v.get("jaxlib") != args.jax):
        problems.append(f"jax/jaxlib {v.get('jax')}/{v.get('jaxlib')} != {args.jax}")
    if args.rev and rep.get("src_rev") != args.rev:
        problems.append(f"staged REV {rep.get('src_rev')} != {args.rev}")
    if args.expect_worker is not None and rep["worker"] is not None and rep["worker"] != args.expect_worker:
        problems.append(f"hostname worker {rep['worker']} != expected rank {args.expect_worker}")
    warnings = []
    host_checks(args, rep, problems, warnings)
    if rep["linger"] == "no":
        warnings.append("Linger=no: /dev/shm may be wiped at logout (keep the tmux session alive)")
    if rep.get("coordinator_reachable") is False:
        warnings.append("coordinator not reachable yet (normal before rank 0 starts)")
    rep["problems"], rep["warnings"], rep["ok"] = problems, warnings, not problems
    return rep


def _pid_ok(rec: dict) -> bool:
    pid = int(rec.get("pid", -1))
    if pid <= 0 or not os.path.exists(f"/proc/{pid}"):
        return False
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="utf-8") as f:
            if rec.get("boot_id") and f.read().strip() != rec["boot_id"]:
                return False
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            ticks = int(f.read().rsplit(")", 1)[1].split()[19])
        return rec.get("start_ticks") is None or ticks == int(rec["start_ticks"])
    except Exception:
        return False


def _pid_files(run_id: str) -> list[tuple[str, dict]]:
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, "runs", run_id, "rank*.pid.json"))):
        try:
            with open(p, encoding="utf-8") as f:
                out.append((p, json.load(f)))
        except Exception:
            pass
    return out


def _cpu_s(pid) -> float | None:
    """utime + stime of a live pid in seconds (a stale log with rising CPU = still compiling, DR#3)."""
    try:
        with open(f"/proc/{int(pid)}/stat", encoding="utf-8") as f:
            fields = f.read().rsplit(")", 1)[1].split()
        return round((int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK"), 1)
    except Exception:
        return None


def _newest_age_s(run_dir: str, now: float) -> float | None:
    """Age of the newest file directly in the run dir (logs, pid files, receipts, heartbeats); non-recursive."""
    try:
        mt = [e.stat().st_mtime for e in os.scandir(run_dir) if e.is_file()]
    except OSError:
        return None
    return round(now - max(mt), 1) if mt else None


def status(args) -> dict:
    now = time.time()
    run_dir = os.path.join(ROOT, "runs", args.run_id)
    rep = {"op": "status", "hostname": socket.gethostname(), "run_id": args.run_id, "workers": [], "time": now,
           "newest_age_s": _newest_age_s(run_dir, now),
           # review:1 LOW 6: a run_single_host.sh tag has <tag>.log and no run.json / pid records (the waiter refuses it)
           "run_json": os.path.isfile(os.path.join(run_dir, "run.json")),
           "single_host_log": os.path.isfile(os.path.join(run_dir, f"{args.run_id}.log"))}
    for p, rec in _pid_files(args.run_id):
        rank = rec.get("rank")
        log = os.path.join(ROOT, "runs", args.run_id, f"rank{rank}.log")
        last = None
        try:
            log_age = round(now - os.path.getmtime(log), 1)
        except OSError:
            log_age = None
        try:
            with open(log, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 4096))
                lines = f.read().decode("utf-8", "replace").splitlines()
                last = lines[-1][-300:] if lines else None
        except Exception:
            pass
        alive = _pid_ok(rec)
        rep["workers"].append({"rank": rank, "pid": rec.get("pid"), "alive": alive, "last_log": last,
                               "log_age_s": log_age, "cpu_s": _cpu_s(rec.get("pid")) if alive else None})
    rc, out, _ = _run(["tmux", "has-session", "-t", f"ergo-{args.run_id}"])
    rep["tmux_session"] = rc == 0
    rep["accel"] = accel_holders()
    return rep


def stop(args) -> dict:
    rep = {"op": "stop", "hostname": socket.gethostname(), "run_id": args.run_id, "signalled": [], "skipped": []}
    recs = _pid_files(args.run_id)
    wait = float(getattr(args, "wait_exit_s", 0.0) or 0.0)
    if wait > 0:                       # follower: let it exit on rank 0's shutdown command first (clean teardown)
        deadline = time.time() + wait
        while time.time() < deadline and any(_pid_ok(r) for _, r in recs):
            time.sleep(0.5)
        rep["exited_on_their_own"] = [r.get("pid") for _, r in recs if not _pid_ok(r)]
    for p, rec in recs:
        if _pid_ok(rec):
            os.kill(int(rec["pid"]), signal.SIGTERM)
            rep["signalled"].append(rec["pid"])
        else:
            rep["skipped"].append(rec.get("pid"))
    deadline = time.time() + args.grace_s
    while time.time() < deadline and any(_pid_ok(r) for _, r in recs):
        time.sleep(0.5)
    for _, rec in recs:
        if _pid_ok(rec):
            os.kill(int(rec["pid"]), signal.SIGKILL)
            rep.setdefault("killed", []).append(rec["pid"])
    if re.fullmatch(r"[A-Za-z0-9_.\-]+", args.run_id):
        _run(["tmux", "kill-session", "-t", f"ergo-{args.run_id}"])
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", default="preflight", choices=("preflight", "hostcheck", "status", "stop"))
    ap.add_argument("--run-id", default="")
    ap.add_argument("--coordinator", default=None)
    ap.add_argument("--check-coordinator", action="store_true")
    ap.add_argument("--need-shm-gb", type=float, default=0.0)
    ap.add_argument("--venv", default=os.path.join(ROOT, "venv"))
    ap.add_argument("--jax", default="0.11.2")
    ap.add_argument("--src", default=None)
    ap.add_argument("--rev", default=None)
    ap.add_argument("--expect-worker", type=int, default=None)
    ap.add_argument("--grace-s", type=float, default=20.0)
    ap.add_argument("--wait-exit-s", type=float, default=0.0, help="stop: wait this long for a clean exit first")
    ap.add_argument("--pause-file", default=None, help="co-tenant pause file that must exist (e.g. ~/pause/STOP)")
    ap.add_argument("--need-file", action="append", default=None, help="file that must exist (repeatable)")
    ap.add_argument("--root", default=ROOT, help="our tree on the host; worker dirs must be under it")
    ap.add_argument("--allow-oracle", action="store_true",
                    help="a running B6 oracle is a warning, not a refusal (no-weights launches only; audit A4)")
    ap.add_argument("--planned-shm-gb", type=float, default=None,
                    help="shm GB this job will still write (counts against cgroup + MemAvailable); "
                         "default: --need-shm-gb")
    ap.add_argument("--min-headroom-gb", type=float, default=MIN_HEADROOM_GB, help="0 disables (not advised)")
    ap.add_argument("--min-mem-available-gb", type=float, default=MIN_MEM_AVAILABLE_GB, help="0 disables")
    ap.add_argument("--root-warn-gb", type=float, default=ROOT_WARN_GB, help="'/' free below this: warning only")
    ap.add_argument("--tmpdir", default=None, help="TMPDIR the worker will use (must be under --root)")
    ap.add_argument("--tpu-log-dir", default=None, help="TPU_LOG_DIR the worker will use (must be under --root)")
    ap.add_argument("--shm-cache-dir", default=None, help="the run's shm weight cache (bytes present count as written)")
    ap.add_argument("--proc-root", default=PROC, help="process table to scan for a running oracle (tests)")
    args = ap.parse_args(argv)
    fn = {"preflight": preflight, "hostcheck": hostcheck, "status": status, "stop": stop}[args.op]
    rep = fn(args)
    print("ERGO_JSON " + json.dumps(rep, sort_keys=True))
    return 0 if rep.get("ok", True) else 2


if __name__ == "__main__":
    raise SystemExit(main())
