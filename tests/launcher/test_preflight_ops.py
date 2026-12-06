"""PF-OPS: host RAM / disk / worker-dir rules in launcher/remote/preflight.py (fake /proc + cgroup trees), the status
fields the B0 waiter reads, and scripts/tpu/run_single_host.sh driven by bash with fake ssh/hostname/sudo/tmux."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PF_PATH = REPO / "ergo_tpu" / "launcher" / "remote" / "preflight.py"
RSH = REPO / "scripts" / "tpu" / "run_single_host.sh"
GB = 10**9


@pytest.fixture
def pf():
    spec = importlib.util.spec_from_file_location("_pf_ops", PF_PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _meminfo(tmp_path, avail_gb, total_gb=400):
    p = tmp_path / "meminfo"
    p.write_text(f"MemTotal:       {int(total_gb * GB / 1024)} kB\nMemFree:  1 kB\n"
                 f"MemAvailable:   {int(avail_gb * GB / 1024)} kB\n", encoding="utf-8")
    return str(p)


def _cgroup(tmp_path, limit, current, v=2):
    base = tmp_path / "cg"
    d = base / "user.slice" if v == 2 else base / "memory" / "user.slice"
    d.mkdir(parents=True)
    names = ("memory.max", "memory.current") if v == 2 else ("memory.limit_in_bytes", "memory.usage_in_bytes")
    (d / names[0]).write_text(f"{limit}\n")
    (d / names[1]).write_text(f"{current}\n")
    return str(base)


def _host(pf, monkeypatch, tmp_path, *, avail=200, limit=387 * GB, current=100 * GB, root_free=50 * GB,
          linux=True):
    real = pf.meminfo, pf.cgroup_mem
    monkeypatch.setattr(pf, "meminfo", lambda path=_meminfo(tmp_path, avail): real[0](path))
    cg = _cgroup(tmp_path, limit, current)
    monkeypatch.setattr(pf, "cgroup_mem", lambda base=cg, slice_="user.slice": real[1](base, slice_))
    monkeypatch.setattr(pf.shutil, "disk_usage",
                        lambda p: type("U", (), {"free": root_free if p == "/" else 500 * GB, "total": 100 * GB})())
    monkeypatch.setattr(pf, "IS_LINUX", linux)
    monkeypatch.setattr(pf, "BOOT_ID", str(tmp_path / "boot_id"))
    (tmp_path / "boot_id").write_text("b00t\n")


def _args(tmp_path, **kw):
    root = (tmp_path / "ergo").as_posix()
    proc = tmp_path / "proc"                       # empty fake process table: no oracle running
    proc.mkdir(exist_ok=True)
    base = dict(root=root, tmpdir=f"{root}/tmp", tpu_log_dir=f"{root}/tpu_logs", planned_shm_gb=None,
                need_shm_gb=0.0, min_headroom_gb=60.0, min_mem_available_gb=120.0, root_warn_gb=2.0,
                proc_root=proc.as_posix())
    return argparse.Namespace(**{**base, **kw})


def test_meminfo_and_cgroup_readers(pf, tmp_path):
    assert pf.meminfo(_meminfo(tmp_path, 150)) == {"mem_total_gb": 400.0, "mem_available_gb": 150.0}
    assert pf.meminfo(str(tmp_path / "nope")) is None
    cg = pf.cgroup_mem(_cgroup(tmp_path / "a", 387 * GB, 300 * GB))
    assert cg == {"version": "v2", "limit_gb": 387.0, "current_gb": 300.0, "headroom_gb": 87.0}
    cg1 = pf.cgroup_mem(_cgroup(tmp_path / "b", 100 * GB, 30 * GB, v=1))
    assert cg1["version"] == "v1" and cg1["headroom_gb"] == 70.0
    assert pf.cgroup_mem(_cgroup(tmp_path / "c", "max", 5 * GB))["headroom_gb"] is None
    assert pf.cgroup_mem(_cgroup(tmp_path / "d", 2**63 - 4096, 5 * GB, v=1))["limit_gb"] is None
    assert pf.cgroup_mem(str(tmp_path / "missing")) is None


def test_hostcheck_ok_records_host_facts(pf, monkeypatch, tmp_path):
    _host(pf, monkeypatch, tmp_path)
    (tmp_path / "ergo" / "jax-cache-abc").mkdir(parents=True)
    (tmp_path / "ergo" / "jax-cache-abc" / "entry1").write_text("x")
    rep = pf.hostcheck(_args(tmp_path))
    assert rep["ok"], rep["problems"]
    assert rep["ram"]["headroom_after_gb"] == 287.0 and rep["ram"]["mem_available_after_gb"] == 200.0
    assert rep["boot_id"] == "b00t" and rep["jax_caches"] == {"jax-cache-abc": 1}
    assert rep["root_disk"]["free_gb"] == 50.0 and rep["warnings"] == []


@pytest.mark.parametrize("kw,needle", [
    (dict(current=330 * GB), "user.slice headroom 57.0 GB"),                       # 387 - 330 = 57 < 60
    (dict(avail=119), "MemAvailable 119.0 GB"),
])
def test_ram_rules_refuse(pf, monkeypatch, tmp_path, kw, needle):
    _host(pf, monkeypatch, tmp_path, **kw)
    rep = pf.hostcheck(_args(tmp_path))
    assert not rep["ok"] and any(needle in p for p in rep["problems"]), rep["problems"]


def test_planned_shm_writes_count_against_both_rules(pf, monkeypatch, tmp_path):
    _host(pf, monkeypatch, tmp_path, avail=200, current=250 * GB)               # headroom 137, avail 200
    assert pf.hostcheck(_args(tmp_path, planned_shm_gb=70.0))["ok"]               # 67 >= 60, 130 >= 120
    rep = pf.hostcheck(_args(tmp_path, planned_shm_gb=94.3))                      # 42.7 < 60, 105.7 < 120
    txt = " ".join(rep["problems"])
    assert not rep["ok"] and "= 42.7 GB < 60.0 GB" in txt and "= 105.7 GB < 120.0 GB" in txt
    rep = pf.hostcheck(_args(tmp_path, need_shm_gb=94.3))                         # --need-shm-gb is the default plan
    assert not rep["ok"] and rep["ram"]["planned_shm_gb"] == 94.3


def test_running_oracle_refuses_and_leftovers_are_reported(pf, monkeypatch, tmp_path):
    """review:1 MED 2: an oracle_precompute.py process of ours refuses the launch (B6 never overlaps LD1/L3/L5);
    MED 1: oracle-ckpt / oracle-cache sizes appear in the report; an unreadable /proc fails closed on Linux."""
    _host(pf, monkeypatch, tmp_path)
    a = _args(tmp_path)
    (tmp_path / "ergo" / "oracle-ckpt" / "k1").mkdir(parents=True)
    (tmp_path / "ergo" / "oracle-ckpt" / "k1" / "L0.npy").write_bytes(b"h" * 1000)
    rep = pf.hostcheck(a)
    assert rep["ok"] and rep["oracle_pids"] == [] and rep["oracle_shm_gb"] == {"oracle-ckpt": 0.0}
    d = Path(a.proc_root) / "4343"
    d.mkdir()
    (d / "cmdline").write_bytes(b"python3\x00scripts/oracle_precompute.py\x00--prompts\x00p.json\x00")
    (Path(a.proc_root) / "4444").mkdir()
    (Path(a.proc_root) / "4444" / "cmdline").write_bytes(b"python3\x00-m\x00ergo_tpu\x00")
    rep = pf.hostcheck(a)
    assert not rep["ok"] and rep["oracle_pids"] == [4343] and any("oracle_precompute" in p for p in rep["problems"])
    rep = pf.hostcheck(_args(tmp_path, proc_root=(tmp_path / "noproc").as_posix()))
    assert not rep["ok"] and any("oracle overlap not checked" in p for p in rep["problems"])


def test_shm_cache_bytes_present_are_not_planned_writes(pf, monkeypatch, tmp_path):
    """review:1 LOW 7: an already-filled shm cache is in cgroup usage + MemAvailable already: subtract it."""
    _host(pf, monkeypatch, tmp_path, avail=200, current=250 * GB)               # headroom 137, avail 200
    cache = tmp_path / "ergo" / "wcache"
    cache.mkdir(parents=True)
    (cache / "blob").write_bytes(b"x")
    # sized by a fake du: never write a 50 GB file (NTFS does not make truncate() sparse)
    monkeypatch.setattr(pf, "_du", lambda path: 50 * GB if os.path.normpath(path) == os.path.normpath(cache) else 0)
    rep = pf.hostcheck(_args(tmp_path, planned_shm_gb=94.3, shm_cache_dir=cache.as_posix()))
    assert rep["ok"], rep["problems"]                                            # 94.3 - 50 = 44.3 planned
    assert rep["ram"]["shm_cache_present_gb"] == 50.0 and rep["ram"]["planned_shm_gb"] == 44.3
    rep = pf.hostcheck(_args(tmp_path, planned_shm_gb=94.3, shm_cache_dir=(tmp_path / "elsewhere").as_posix()))
    assert not rep["ok"] and rep["ram"]["shm_cache_present_gb"] is None         # outside root / missing: no credit


def test_no_cgroup_limit_leaves_only_memavailable(pf, monkeypatch, tmp_path):
    _host(pf, monkeypatch, tmp_path, limit="max", current=390 * GB)
    rep = pf.hostcheck(_args(tmp_path))
    assert rep["ok"] and rep["ram"]["cgroup"]["headroom_gb"] is None


def test_unreadable_ram_fails_closed_on_linux_only(pf, monkeypatch, tmp_path):
    _host(pf, monkeypatch, tmp_path)
    monkeypatch.setattr(pf, "meminfo", lambda: None)
    monkeypatch.setattr(pf, "cgroup_mem", lambda: None)
    rep = pf.hostcheck(_args(tmp_path))
    assert not rep["ok"] and len([p for p in rep["problems"] if "not readable" in p]) == 2
    monkeypatch.setattr(pf, "IS_LINUX", False)
    rep = pf.hostcheck(_args(tmp_path))
    assert rep["ok"] and len([w for w in rep["warnings"] if "not readable" in w]) == 2


def test_worker_dirs_must_be_under_root(pf, monkeypatch, tmp_path):
    _host(pf, monkeypatch, tmp_path)
    root = (tmp_path / "ergo").as_posix()
    rep = pf.hostcheck(_args(tmp_path, tmpdir="/tmp", tpu_log_dir=f"{root}/../tpu_logs"))
    txt = " ".join(rep["problems"])
    assert not rep["ok"] and "TMPDIR=/tmp is not under" in txt and "TPU_LOG_DIR=" in txt
    assert pf._under(f"{root}/tmp", root) and not pf._under(f"{root}-other/tmp", root)
    rep = pf.hostcheck(_args(tmp_path, tmpdir=None, tpu_log_dir=None))
    assert rep["ok"] and sum("not passed" in w for w in rep["warnings"]) == 2


def test_root_disk_only_warns(pf, monkeypatch, tmp_path):
    _host(pf, monkeypatch, tmp_path, root_free=int(1.5 * GB))
    rep = pf.hostcheck(_args(tmp_path))
    assert rep["ok"] and any("'/' free 1.5 GB < 2.0 GB" in w for w in rep["warnings"])
    assert rep["root_disk"]["used_pct"] == 98.5


def test_full_preflight_includes_host_checks(pf, monkeypatch, tmp_path):
    _host(pf, monkeypatch, tmp_path, avail=100)
    monkeypatch.setattr(pf, "venv_info", lambda v: {"present": True, "jax": "0.11.2", "jaxlib": "0.11.2"})
    monkeypatch.setattr(pf, "linger", lambda: "yes")
    monkeypatch.setattr(pf, "accel_holders", lambda: {"devices": ["/dev/accel0"], "pids": [], "checked": True})
    a = _args(tmp_path, venv="v", src=None, coordinator=None, check_coordinator=False, jax="0.11.2", rev=None,
              expect_worker=None, pause_file=None, need_file=None)
    rep = pf.preflight(a)
    assert not rep["ok"] and any("MemAvailable" in p for p in rep["problems"]) and "ram" in rep and "boot_id" in rep


def test_cli_hostcheck_exit_codes(pf, monkeypatch, tmp_path, capsys):
    _host(pf, monkeypatch, tmp_path)
    root = (tmp_path / "ergo").as_posix()
    assert pf.main(["--op", "hostcheck", "--root", root, "--tmpdir", f"{root}/tmp", "--tpu-log-dir",
                    f"{root}/tpu_logs"]) == 0
    assert pf.main(["--op", "hostcheck", "--root", root, "--tmpdir", "/tmp"]) == 2
    out = capsys.readouterr().out.strip().splitlines()
    assert all(ln.startswith("ERGO_JSON ") for ln in out) and json.loads(out[-1][10:])["op"] == "hostcheck"


def test_status_reports_log_age_and_cpu(pf, monkeypatch, tmp_path):
    rd = tmp_path / "runs" / "r1"
    rd.mkdir(parents=True)
    log = rd / "rank0.log"
    log.write_text('{"event": "phase"}\n')
    (rd / "rank0.pid.json").write_text(json.dumps({"rank": 0, "pid": 77}))
    now = 1_000_000.0
    os.utime(log, (now - 300, now - 300))
    os.utime(rd / "rank0.pid.json", (now - 900, now - 900))
    monkeypatch.setattr(pf, "ROOT", str(tmp_path))
    monkeypatch.setattr(pf.time, "time", lambda: now)
    monkeypatch.setattr(pf, "_pid_ok", lambda rec: True)
    monkeypatch.setattr(pf, "_cpu_s", lambda pid: 42.0)
    monkeypatch.setattr(pf, "_run", lambda argv: (1, "", ""))
    monkeypatch.setattr(pf, "accel_holders", lambda: {"pids": []})
    rep = pf.status(argparse.Namespace(run_id="r1"))
    w = rep["workers"][0]
    assert w["log_age_s"] == 300.0 and w["cpu_s"] == 42.0 and w["alive"] and rep["newest_age_s"] == 300.0
    monkeypatch.setattr(pf, "_pid_ok", lambda rec: False)
    assert pf.status(argparse.Namespace(run_id="r1"))["workers"][0]["cpu_s"] is None


# ----------------------------------------------------------------------------- run_single_host.sh (fake ssh)

def _bash() -> str | None:
    if os.name == "nt":
        p = r"C:\Program Files\Git\bin\bash.exe"
        return p if os.path.exists(p) else None          # never System32\bash.exe (WSL)
    return shutil.which("bash")


BASH = _bash()


def _bash_path(p: Path) -> str:
    s = p.as_posix()
    if os.name == "nt" and len(s) > 1 and s[1] == ":":
        return f"/{s[0].lower()}{s[2:]}"
    return s


FAKE_SSH = r'''#!/usr/bin/env bash
# fake ssh: drop options, record "host<TAB>command", run the command locally (stdin passed through)
while [ "${1:-}" = "-o" ]; do shift 2; done
host=$1; shift
printf '%s\t%s\n' "$host" "$*" >> "$FAKE_DIR/ssh.log"
exec bash -c "$*"
'''
FAKE_HOSTNAME = '#!/usr/bin/env bash\necho "${FAKE_HOSTNAME:-}"\n'
FAKE_SUDO = '#!/usr/bin/env bash\necho "${FAKE_FUSER_OUT:-}"\n'
FAKE_TMUX = '#!/usr/bin/env bash\necho "$*" >> "$FAKE_DIR/tmux.log"\n'


def _rsh(tmp_path, alias, *, hostname="", stop=False, fuser="", python3=None, planned=None):
    fake = tmp_path / "fake"
    fake.mkdir(parents=True, exist_ok=True)
    home = tmp_path / "home"
    (home / "pause").mkdir(parents=True, exist_ok=True)
    if stop:
        (home / "pause" / "STOP").write_text("")
    py = Path(sys.executable).as_posix()
    shims = {"ssh": FAKE_SSH, "hostname": FAKE_HOSTNAME, "sudo": FAKE_SUDO, "tmux": FAKE_TMUX,
             "python3": python3 or f'#!/usr/bin/env bash\nexec "{py}" "$@"\n'}
    for k, v in shims.items():
        (fake / k).write_text(v, encoding="utf-8", newline="\n")
        (fake / k).chmod(0o755)
    root = (tmp_path / "ergo").as_posix()
    env = {**os.environ, "FAKE_DIR": fake.as_posix(), "FAKE_HOSTNAME": hostname, "FAKE_FUSER_OUT": fuser,
           "HOME": home.as_posix(), "ERGO_ROOT": root, "ERGO_PAUSE_CHECK": "1",
           "ERGO_PAUSE_WORKERS": "0,1,2,3,4,5"}   # w6/w7 outside the pause set (default: all 8)
    if planned is not None:
        env["ERGO_PLANNED_SHM_GB"] = planned
    # the fakes go first on PATH (bash-side PATH, MSYS form /c/... on Windows: "C:" would split at the colon).
    # Guard: refuse to run at all unless `ssh` resolves to the fake (the script must never reach a real host).
    fb = _bash_path(fake)
    cmd = (f'export PATH="{fb}:$PATH"; [ "$(command -v ssh)" = "{fb}/ssh" ] || {{ echo "real ssh on PATH" >&2; '
           f'exit 99; }}; exec bash "{RSH.as_posix()}" "$@"')
    p = subprocess.run([BASH, "-c", cmd, "rsh", alias, "t1", "scripts/tpu/x.py", "--out", "OUT"],
                       capture_output=True, text=True, env=env, timeout=120)
    ssh_log = (fake / "ssh.log").read_text(encoding="utf-8") if (fake / "ssh.log").exists() else ""
    tmux = (fake / "tmux.log").read_text(encoding="utf-8") if (fake / "tmux.log").exists() else ""
    checks = tmp_path / "ergo" / "runs" / "t1" / "checks.log"
    return p, ssh_log, tmux, checks.read_text(encoding="utf-8") if checks.exists() else ""


needs_bash = pytest.mark.skipif(BASH is None, reason="bash not available")


@needs_bash
def test_single_host_refuses_without_stop_on_w0_w5(tmp_path):
    p, ssh_log, tmux, checks = _rsh(tmp_path, "your-tpu-w3", hostname="t1v-n-abc-w-3")
    assert p.returncode == 4, (p.stdout, p.stderr)
    assert "REFUSE: other-tenant TPU jobs not paused" in p.stdout and tmux == ""
    assert "CHECK pause_file worker=3 present=no" in checks
    assert ssh_log.count("your-tpu-w3\t") == 2 and "--op hostcheck" in ssh_log


@needs_bash
def test_single_host_starts_with_stop_and_logs_the_check(tmp_path):
    p, ssh_log, tmux, checks = _rsh(tmp_path, "your-tpu-w0", hostname="t1v-n-abc-w-0", stop=True)
    assert p.returncode == 0, (p.stdout, p.stderr)
    assert "STARTED t1 on your-tpu-w0" in p.stdout and "CHECK pause_file worker=0 present=yes" in checks
    assert tmux.startswith("new-session -d -s ergo-t1") and "TPU_WORKER_ID=0" in tmux
    root = (tmp_path / "ergo").as_posix()
    assert f"--out {root}/runs/t1/t1.json" in tmux and f"TMPDIR={root}/tmp" in tmux
    rep = json.loads((tmp_path / "ergo" / "runs" / "t1" / "hostcheck.json").read_text().split("ERGO_JSON ", 1)[1])
    assert rep["op"] == "hostcheck" and rep["worker_dirs"]["TMPDIR"] == f"{root}/tmp"


@needs_bash
def test_single_host_skips_workers_outside_pause_set(tmp_path):
    p, _, tmux, checks = _rsh(tmp_path, "your-tpu-w7", hostname="t1v-n-abc-w-7")
    assert p.returncode == 0 and "skipped (worker not in ERGO_PAUSE_WORKERS)" in checks and tmux


@needs_bash
def test_single_host_remote_hostname_beats_alias_and_unknown_is_strict(tmp_path):
    p, *_ = _rsh(tmp_path / "a", "your-tpu-w7", hostname="t1v-n-abc-w-2")         # alias says w7, host is w2
    assert p.returncode == 4
    p, *_ = _rsh(tmp_path / "b", "mybox", hostname="mybox")                      # unknown index -> STOP required
    assert p.returncode == 4 and "worker ?" in p.stdout


@needs_bash
def test_single_host_refuses_busy_accel(tmp_path):
    p, _, tmux, _ = _rsh(tmp_path, "your-tpu-w1", hostname="x-w-1", stop=True, fuser="/dev/accel0: 1234")
    assert p.returncode == 4 and "REFUSE: /dev/accel* busy" in p.stdout and tmux == ""


@needs_bash
def test_single_host_refuses_on_failed_hostcheck(tmp_path):
    bad_py = ('#!/usr/bin/env bash\ncat >/dev/null\necho \'ERGO_JSON {"ok": false, "problems": '
              '["MemAvailable 90.0 GB - planned shm 0.0 GB = 90.0 GB < 120.0 GB"]}\'\nexit 2\n')
    p, ssh_log, tmux, _ = _rsh(tmp_path, "your-tpu-w0", hostname="x-w-0", stop=True, python3=bad_py)
    assert p.returncode == 8 and "REFUSE: host check failed" in p.stdout and "MemAvailable 90.0" in p.stdout
    assert tmux == "" and ssh_log.count("\n") == 1                                # never reached the start ssh


@needs_bash
def test_single_host_passes_planned_shm_and_validates_it(tmp_path):
    p, ssh_log, *_ = _rsh(tmp_path / "a", "your-tpu-w6", hostname="x-w-6", planned="94.3")
    assert p.returncode == 0 and "--planned-shm-gb 94.3" in ssh_log
    p, ssh_log, *_ = _rsh(tmp_path / "b", "your-tpu-w6", hostname="x-w-6", planned="1;rm")
    assert p.returncode == 64 and ssh_log == ""
