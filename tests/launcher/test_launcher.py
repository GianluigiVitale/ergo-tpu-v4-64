"""Launcher command rendering (dry-run, fake runners; never runs ssh) (DESIGN §8)."""
from __future__ import annotations

import ast
import hashlib
import json
import shlex
import subprocess
import tarfile
import io
from pathlib import Path

import pytest

from ergo_tpu.launcher import hosts as hs
from ergo_tpu.launcher import launch, stage

SHA = "0123456789abcdef0123456789abcdef01234567"


def test_parse_hosts():
    h = hs.parse_hosts(None)
    assert [x.target for x in h] == [f"your-tpu-w{i}" for i in range(8)] and [x.rank for x in h] == list(range(8))
    assert [x.target for x in hs.parse_hosts("ssh:your-tpu-w{0..7}")] == [x.target for x in h]
    assert [x.target for x in hs.parse_hosts("ssh:a,b")] == ["a", "b"]
    g = hs.parse_hosts("gcloud:YOUR_TPU_NAME:YOUR_ZONE")
    assert len(g) == 8 and g[3] == hs.Host(3, "gcloud", "YOUR_TPU_NAME:YOUR_ZONE")
    assert len(hs.parse_hosts("gcloud:t:z:2")) == 2
    for bad in ("ssh:", "ssh:a,a", "ssh:a;rm -rf", "gcloud:x", "k8s:x"):
        with pytest.raises(ValueError):
            hs.parse_hosts(bad)


def test_remote_command_exact(monkeypatch):
    monkeypatch.setattr(hs, "gcloud_argv", lambda: ["gcloud"])     # the Windows form is tested separately
    assert hs.remote_command(hs.Host(2, "ssh", "your-tpu-w2"), "echo hi") == [
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30", "-o", "ServerAliveInterval=30", "your-tpu-w2",
        "echo hi"]
    assert hs.remote_command(hs.Host(5, "gcloud", "YOUR_TPU_NAME:YOUR_ZONE"), "echo hi") == [
        "gcloud", "compute", "tpus", "tpu-vm", "ssh", "YOUR_TPU_NAME", "--zone", "YOUR_ZONE", "--worker=5",
        "--command", "echo hi", "--", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30"]


VERSIONS = {"jax": "0.11.2", "jaxlib": "0.11.2", "libtpu": "0.0.48"}       # == _report()'s venv


def _run(**kw):
    kw.setdefault("cache_versions", VERSIONS)
    return launch.make_run(commit=SHA, run_id="t1", **kw)


def _cache_reply(argv, data):
    """Fake `--op cache-prepare` (the real script is exercised in test_launch_cc0.py)."""
    assert data == launch.CACHE_PREP_SRC.encode()
    key = argv[-1].split("--key ")[1].split()[0]
    return 0, "ERGO_JSON " + json.dumps({"ok": True, "key_dir": f"/dev/shm/ergo/jax-cache-{key}", "files": 0}), ""


def test_env_and_start_command():
    run = _run(runtime={"mesh_shape": (8, 4), "xla_flags": ("--xla_allow_excess_precision=false",)})
    env = launch.worker_env(run, 3)
    assert env["ERGO_PROCESS_ID"] == "3" and env["ERGO_COORDINATOR"] == "YOUR_W0_INTERNAL_IP:8476"
    assert env["PYTHONPATH"] == f"/dev/shm/ergo/src/{SHA[:12]}" and env["JAX_PLATFORMS"] == "tpu"
    key = launch.compile_cache_key(launch.cache_key_inputs(run, VERSIONS))
    assert env["TMPDIR"] == "/dev/shm/ergo/tmp" and env["JAX_COMPILATION_CACHE_DIR"] == f"/dev/shm/ergo/jax-cache-{key}"
    assert env["XLA_FLAGS"] == "--xla_allow_excess_precision=false" and "LIBTPU_INIT_ARGS" not in env
    cmd = launch.start_command(run, 3)
    assert "sudo -n fuser /dev/accel*" in cmd and "exit 4" in cmd                 # refuses busy accel
    assert "tmux new-session -d -s ergo-t1" in cmd and "tmux has-session -t ergo-t1" in cmd
    inner = shlex.split(cmd.split("tmux new-session -d -s ergo-t1 ", 1)[1].split("; echo STARTED")[0])[0]
    assert inner.startswith(f"cd /dev/shm/ergo/src/{SHA[:12]} || exit 9; trap true HUP TERM INT; env -i ")
    assert "ERGO_PROCESS_ID=3" in inner and "exec " not in inner
    assert ("/dev/shm/ergo/venv/bin/python -u -m ergo_tpu.runtime.worker --run "
            "/dev/shm/ergo/runs/t1/run.json >> /dev/shm/ergo/runs/t1/rank3.log 2>&1; rc=$?; ") in inner
    assert inner.endswith("--run /dev/shm/ergo/runs/t1/run.json --upload-only >> /dev/shm/ergo/runs/t1/rank3.log 2>&1; "
                          "exit $rc")
    for bad in ("pkill", "kill -9", "killall"):
        assert bad not in cmd
    assert json.loads(json.dumps(run))["runtime"]["mesh_shape"] == [8, 4]
    with pytest.raises(launch.LaunchError):
        launch.make_run(commit=SHA, run_id="bad id;")


def test_dry_run_prints_full_plan_for_8_hosts():
    lines = []
    res = launch.start(hs.parse_hosts(None), _run(), dry_run=True, out=lines.append)
    assert res["dry_run"] and len(res["plan"]) == 8
    text = "\n".join(lines)
    for i in range(8):
        assert f"== rank {i} (your-tpu-w{i})" in text and f"ERGO_PROCESS_ID={i}" in text
    assert text.count("preflight : ssh") == 8 and text.count("start     : ssh") == 8


class FakeRunner:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def __call__(self, argv, data, timeout):
        self.calls.append((argv, data))
        return self.reply(argv, data)


def _report(ok=True, pids=(), worker=0):
    rep = {"ok": ok, "problems": [] if ok else ["/dev/accel* busy"], "venv": {"jax": "0.11.2", "jaxlib": "0.11.2",
           "python": "3.12.15", "libtpu": "0.0.48"}, "accel": {"pids": list(pids)}, "worker": worker}
    return "ERGO_JSON " + json.dumps(rep)


def test_start_runs_preflight_and_refuses_busy_accel():
    hosts = hs.parse_hosts(None)

    def busy(argv, data):
        cmd = argv[-1]
        if "RUN_WRITTEN" in cmd:
            return 0, "RUN_WRITTEN\n", ""
        if "--op preflight" in cmd:
            bad = argv[-2] == "your-tpu-w6"
            return (2 if bad else 0), _report(ok=not bad, pids=[123] if bad else []), ""
        raise AssertionError("start must not run after a failed preflight")

    fr = FakeRunner(busy)
    with pytest.raises(launch.LaunchError, match="preflight"):
        launch.start(hosts, _run(), runner=fr)
    pre = [c for c in fr.calls if "--op preflight" in c[0][-1]]
    assert len(pre) == 8 and all(c[1] == launch.preflight_source() for c in pre)

    def good(argv, data):
        cmd = argv[-1]
        if "RUN_WRITTEN" in cmd:
            assert json.loads(data)["run_id"] == "t1"
            return 0, "RUN_WRITTEN\n", ""
        if "--op preflight" in cmd:
            return 0, _report(), ""
        if "--op cache-prepare" in cmd:
            return _cache_reply(argv, data)
        return 0, "STARTED\n", ""

    fr = FakeRunner(good)
    res = launch.start(hosts, _run(), runner=fr, out=lambda s: None)
    assert res["started"] == list(range(8))
    with pytest.raises(launch.LaunchError):
        launch.start(hosts[:4], _run(), runner=fr)          # host count != num_processes


def test_stop_status_logs_commands():
    hosts = hs.parse_hosts(None)
    fr = FakeRunner(lambda argv, data: (0, 'ERGO_JSON {"op": "stop", "signalled": [1]}', ""))
    rep = launch.stop(hosts, "t1", runner=fr)
    assert rep[0]["signalled"] == [1] and "--op stop --run-id t1" in fr.calls[0][0][-1]
    fr = FakeRunner(lambda argv, data: (0, "line1\nline2\n", ""))
    assert launch.logs(hosts, "t1", rank=2, tail=5, runner=fr) == "line1\nline2\n"
    assert fr.calls[0][0][-2] == "your-tpu-w2" and fr.calls[0][0][-1] == "tail -n 5 /dev/shm/ergo/runs/t1/rank2.log"


def test_preflight_helper_is_stdlib_only_and_safe():
    src = (Path(launch.__file__).parent / "remote" / "preflight.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    import sys
    assert all(m in sys.stdlib_module_names or m == "__future__" for m in mods), mods
    assert '"pkill"' not in src and '"killall"' not in src and "kill -9" not in src


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def test_stage_archive_and_command(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "a.txt").write_text("hello")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-q", "-m", "x")
    sha, dirty = stage.resolve_commit("HEAD", repo=repo)
    assert len(sha) == 40 and not dirty
    tar = stage.archive(sha, repo=repo)
    with tarfile.open(fileobj=io.BytesIO(tar)) as tf:
        assert "a.txt" in tf.getnames()
    (repo / "b.txt").write_text("untracked")
    with pytest.raises(stage.StageError):
        stage.resolve_commit("HEAD", repo=repo)
    digest = hashlib.sha256(tar).hexdigest()
    cmd = stage.stage_command(sha, digest)
    assert f"d=$R/src/{sha[:12]}" in cmd and f"echo \"{digest}  $f\" | sha256sum -c" in cmd
    assert f"ln -sfn {sha[:12]} $R/src/current" in cmd
    (repo / "b.txt").unlink()
    fr = FakeRunner(lambda argv, data: (0, f"STAGED {sha[:12]} {sha}\n", ""))
    got = stage.stage(hs.parse_hosts("ssh:h0,h1"), "HEAD", repo=repo, runner=fr, out=lambda s: None)
    assert got == sha and all(c[1] == tar for c in fr.calls) and len(fr.calls) == 2
    fr = FakeRunner(lambda argv, data: (1, "", "disk full"))
    with pytest.raises(stage.StageError):
        stage.stage(hs.parse_hosts("ssh:h0"), "HEAD", repo=repo, runner=fr, out=lambda s: None)


def test_cli_dry_run_launch(capsys):
    from ergo_tpu.cli import main
    assert main(["launch", "--dry-run", "--no-stage", "--commit", SHA, "--run-id", "t9", "--mesh", "32x1"]) == 0
    out = capsys.readouterr().out
    assert out.count("== rank") == 8 and '"mesh_shape": [\n   32,\n   1\n  ]' in out.replace("  ", " ") or \
        "32" in out
    assert "your-tpu-w7" in out and "ERGO_RUN_ID=t9" in out


def test_cli_generate_payload():
    from ergo_tpu.cli import build_generate_payload, build_parser
    a = build_parser().parse_args(["generate", "--prompt", "hi", "--no-thinking", "--max-tokens", "8"])
    url, p = build_generate_payload(a)
    assert url.endswith("/v1/chat/completions") and p["messages"][-1] == {"role": "user", "content": "hi"}
    assert p["chat_template_kwargs"] == {"enable_thinking": False} and p["max_tokens"] == 8
    a = build_parser().parse_args(["generate", "--prompt", "raw text", "--raw"])
    url, p = build_generate_payload(a)
    assert url.endswith("/v1/completions") and p["prompt"] == "raw text"


# ------------------------------------------------------------------------------------------------ review fixes
def test_tokenizer_not_in_source_tree_and_staged_to_rank0(tmp_path):
    """fixtures/tokenizer is gitignored (not in `git archive`): the default tokenizer_dir lives outside the staged
    source, `stage_tokenizer` ships a digest-pinned bundle to rank 0 only, and rank 0's preflight requires it."""
    run = _run()
    tdir = run["model"]["tokenizer_dir"]
    assert not tdir.startswith(run["paths"]["src"]) and tdir == "/dev/shm/ergo/tokenizer/current"
    d = tmp_path / "tok"
    d.mkdir()
    (d / "tokenizer.json").write_text('{"x": 1}')
    (d / "tokenizer_config.json").write_text("{}")
    (d / "chat_template.jinja").write_text("t")
    blob, digest = stage.tokenizer_bundle(d)
    assert stage.tokenizer_bundle(d) == (blob, digest)                       # deterministic
    with tarfile.open(fileobj=io.BytesIO(blob)) as tf:
        assert sorted(tf.getnames()) == ["chat_template.jinja", "tokenizer.json", "tokenizer_config.json"]
    fr = FakeRunner(lambda argv, data: (0, f"TOKENIZER_STAGED {digest[:12]}\n", ""))
    remote = stage.stage_tokenizer(hs.parse_hosts(None), d, runner=fr, out=lambda s: None)
    assert remote == f"/dev/shm/ergo/tokenizer/{digest[:12]}"
    assert len(fr.calls) == 1 and fr.calls[0][0][-2] == "your-tpu-w0" and fr.calls[0][1] == blob
    assert "sha256sum -c" in fr.calls[0][0][-1] and f"ln -sfn {digest[:12]}" in fr.calls[0][0][-1]
    with pytest.raises(stage.StageError):
        stage.tokenizer_bundle(tmp_path)                                     # no tokenizer.json
    run = _run(tokenizer_dir=remote)
    assert f"--need-file {remote}/tokenizer.json" in launch.preflight_command(run, 0)
    assert "--need-file" not in launch.preflight_command(run, 1)
    assert "/fixtures/tokenizer/" in (Path(__file__).parents[2] / ".gitignore").read_text()


def test_worker_tokenizer_error_is_clear(tmp_path):
    from ergo_tpu.runtime import worker
    with pytest.raises(FileNotFoundError, match="tokenizer.json"):
        worker.load_tokenizer(str(tmp_path / "missing"))
    m = worker.mask_from_ids([1, 5], 8)
    assert m.tolist() == [False, True, False, False, False, True, False, False]


def test_start_command_fails_closed_and_checks_pause_file():
    assert _run()["preflight"]["pause_file"] in (None, launch.PAUSE_FILE)   # off unless ERGO_PAUSE_FILE
    run = _run()
    run["preflight"] = dict(run["preflight"], pause_file="~/pause/STOP", pause_workers=[0, 1, 2, 3, 4, 5])
    c0, c6 = launch.start_command(run, 0), launch.start_command(run, 6)
    for c in (c0, c6):
        assert "sudo -n fuser -V >/dev/null 2>&1 || {" in c and "exit 6" in c     # sudo failure refuses
        assert "REFUSE: no /dev/accel* devices" in c
        assert c.index("fuser -V") < c.index("tmux new-session")
    assert 'test -e "$HOME"/pause/STOP' in c0 and "exit 7" in c0
    assert "pause/STOP" not in c6                                               # only the configured pause workers
    assert "--pause-file '~/pause/STOP'" in launch.preflight_command(run, 5)
    assert "--pause-file" not in launch.preflight_command(run, 7)


def test_remote_preflight_fails_closed(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("_pf", Path(launch.__file__).parent / "remote" / "preflight.py")
    pf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pf)
    monkeypatch.setattr(pf, "venv_info", lambda v: {"present": True, "jax": "0.11.2", "jaxlib": "0.11.2"})
    monkeypatch.setattr(pf, "linger", lambda: "yes")
    monkeypatch.setattr(pf.shutil, "disk_usage", lambda p: type("U", (), {"free": 200e9})())
    monkeypatch.setattr(pf, "accel_holders", lambda: {"devices": ["/dev/accel0"], "pids": [], "checked": False,
                                                       "error": "sudo: a password is required"})
    stop = tmp_path / "STOP"
    args = lambda **kw: pf.argparse.Namespace(**{**dict(  # noqa: E731
        venv="v", src=None, coordinator=None, check_coordinator=False, need_shm_gb=0.0, jax="0.11.2", rev=None,
        expect_worker=None, pause_file=str(stop), need_file=[str(tmp_path / "tok.json")]), **kw})
    rep = pf.preflight(args())
    txt = " ".join(rep["problems"])
    assert not rep["ok"] and "holder check did not run" in txt and "not paused" in txt and "tok.json" in txt
    monkeypatch.setattr(pf, "accel_holders", lambda: {"devices": ["/dev/accel0"], "pids": [], "checked": True})
    stop.write_text("")
    (tmp_path / "tok.json").write_text("{}")
    assert pf.preflight(args())["ok"]


def test_preflight_clock_skew_shm_need_and_reports_written():
    hosts = hs.parse_hosts("ssh:h0,h1")
    run = _run(num_processes=2, shm_cache="/dev/shm/ergo/cache")
    assert run["model"]["shm_cache_need_gb"] == launch.SHM_CACHE_NEED_GB
    seen = []

    def reply(argv, data):
        cmd = argv[-1]
        if "RUN_WRITTEN" in cmd:
            return 0, "RUN_WRITTEN\n", ""
        if "--op preflight" in cmd:
            seen.append(cmd)
            t = 1000.0 + (60.0 if argv[-2] == "h1" else 0.0)                  # h1's clock is 60 s ahead
            rep = json.loads(_report()[len("ERGO_JSON "):])
            rep["time"] = t
            return 0, "ERGO_JSON " + json.dumps(rep), ""
        if "PF_WRITTEN" in cmd:
            seen.append((cmd, json.loads(data)))
            return 0, "PF_WRITTEN\n", ""
        return 0, "STARTED\n", ""
    fr = FakeRunner(reply)
    pf = launch.preflight(hosts, run, runner=fr, need_shm_gb=158.0, now=lambda: 1000.0)
    assert not pf["ok"] and list(pf["problems"]) == [1] and "clock skew" in pf["problems"][1][0]
    assert all("--need-shm-gb 158.0" in c for c in seen if isinstance(c, str))
    seen.clear()
    with pytest.raises(launch.LaunchError, match="preflight"):
        launch.start(hosts, run, runner=fr, out=lambda s: None)
    pre = [c for c in seen if isinstance(c, str)]
    written = [c for c in seen if isinstance(c, tuple)]
    assert pre and all(f"--need-shm-gb {launch.SHM_CACHE_NEED_GB}" in c for c in pre)
    assert len(written) == 2 and "preflight.rank" in written[0][0] and written[0][1]["preflight"] is not None


def test_gcloud_argv_runs_without_a_shell_on_windows(tmp_path):
    sdk = tmp_path / "google-cloud-sdk"
    (sdk / "bin").mkdir(parents=True)
    (sdk / "lib").mkdir()
    (sdk / "platform" / "bundledpython").mkdir(parents=True)
    (sdk / "bin" / "gcloud.cmd").write_text("@echo off")
    (sdk / "lib" / "gcloud.py").write_text("")
    (sdk / "platform" / "bundledpython" / "python.exe").write_text("")
    which = lambda name: str(sdk / "bin" / "gcloud.cmd") if name == "gcloud" else None   # noqa: E731
    argv = hs.gcloud_argv(platform="win32", which=which, environ={})
    assert argv[0].endswith("python.exe") and argv[1].endswith("gcloud.py") and len(argv) == 2
    assert hs.gcloud_argv(platform="win32", which=which, environ={"CLOUDSDK_PYTHON": "py"})[0] == "py"
    assert hs.gcloud_argv(platform="linux") == ["gcloud"]
    with pytest.raises(hs.GcloudNotFound):
        hs.gcloud_argv(platform="win32", which=lambda n: None, environ={})


@pytest.mark.skipif(__import__("sys").platform != "win32" or not __import__("shutil").which("gcloud"),
                    reason="needs the Cloud SDK on a Windows controller")
def test_gcloud_argv_executes_on_this_windows_controller():
    p = subprocess.run([*hs.gcloud_argv(), "--version"], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "Google Cloud SDK" in p.stdout


def _sh_available():
    import shutil
    return shutil.which("sh") is not None and shutil.which("env") is not None


def test_worker_env_is_clean_and_upload_runs_after_any_exit(tmp_path):
    """Review fix: the worker inherited the tmux server's global env (single-host TPU_* variables of co-tenant /
    microbench sessions) and `exec` meant nothing ran after a SIGKILL / quick exit. Runs the real wrapper shell with a
    fake venv python: polluted env -> nothing TPU_* reaches python; the upload step runs after a non-zero / killed exit
    and the exit code is preserved."""
    import os
    import subprocess
    if not _sh_available():
        pytest.skip("no POSIX sh")
    run = _run()
    root = tmp_path.as_posix()
    run["paths"].update(src=f"{root}/src", venv=f"{root}/venv", run_dir=f"{root}/run")
    (tmp_path / "src").mkdir()
    (tmp_path / "run").mkdir()
    (tmp_path / "venv" / "bin").mkdir(parents=True)
    fake = tmp_path / "venv" / "bin" / "python"
    fake.write_text("#!/bin/sh\n"
                    "if [ \"$6\" = --upload-only ]; then echo UPLOAD rc_env=$ERGO_ARTIFACTS_UPLOAD; exit 0; fi\n"
                    "env | sort | grep -E '^(TPU_|CLOUD_TPU|XLA_|ERGO_PROCESS_ID|HOME=|LANG=)' ; kill -9 $$\n",
                    newline="\n")
    fake.chmod(0o755)
    inner = launch.start_command(run, 2).split("tmux new-session -d -s ergo-t1 ", 1)[1].split("; echo STARTED")[0]
    inner = shlex.split(inner)[0]
    env = dict(os.environ, TPU_CHIPS_PER_PROCESS_BOUNDS="2,2,1", TPU_VISIBLE_DEVICES="0,1,2,3",
               TPU_WORKER_HOSTNAMES="localhost", CLOUD_TPU_TASK_ID="0", XLA_FLAGS="--bad", HOME=root)
    r = subprocess.run(["sh", "-c", inner], env=env, capture_output=True, text=True, timeout=60)
    log = (tmp_path / "run" / "rank2.log").read_text()
    assert r.returncode == 137, (r.returncode, r.stderr, log)        # SIGKILLed worker: exit code preserved
    for leaked in ("TPU_CHIPS_PER_PROCESS_BOUNDS", "TPU_VISIBLE_DEVICES", "TPU_WORKER_HOSTNAMES", "CLOUD_TPU",
                   "XLA_FLAGS"):
        assert leaked not in log, log
    assert [x for x in log.splitlines() if x.startswith("TPU_")] == ["TPU_LOG_DIR=/dev/shm/ergo/tpu_logs"]
    assert "ERGO_PROCESS_ID=2" in log and "HOME=" in log and "LANG=C.UTF-8" in log
    assert "UPLOAD rc_env=wrapper" in log                             # upload ran after the kill


def test_stop_signals_rank0_first_then_followers_wait_for_a_clean_exit():
    """Review fix (DESIGN §8): rank 0 is stopped alone first (longer grace: its SIGTERM handler stops the engine,
    which publishes `shutdown`), then the followers, which first wait for their workers to exit on their own."""
    hosts = hs.parse_hosts(None)
    order = []

    def reply(argv, data):
        order.append((argv[-2], argv[-1]))
        return 0, 'ERGO_JSON {"op": "stop", "signalled": []}', ""

    rep = launch.stop(hosts, "t1", runner=FakeRunner(reply))
    assert sorted(rep) == list(range(8))
    assert order[0][0] == "your-tpu-w0" and "--grace-s 60" in order[0][1] and "--wait-exit-s" not in order[0][1]
    assert all("--wait-exit-s 30" in c for h, c in order[1:]) and {h for h, _ in order[1:]} == {
        f"your-tpu-w{i}" for i in range(1, 8)}


def test_remote_stop_waits_for_clean_exit_before_signalling(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("_pf2", Path(launch.__file__).parent / "remote" / "preflight.py")
    pf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pf)
    alive = {"n": 3}

    def pid_ok(rec):
        alive["n"] -= 1
        return alive["n"] > 0
    killed = []
    monkeypatch.setattr(pf, "_pid_files", lambda rid: [("p", {"pid": 4242})])
    monkeypatch.setattr(pf, "_pid_ok", pid_ok)
    monkeypatch.setattr(pf.os, "kill", lambda pid, sig: killed.append(sig))
    monkeypatch.setattr(pf, "_run", lambda argv: (0, "", ""))
    monkeypatch.setattr(pf.time, "sleep", lambda s: None)
    args = type("A", (), {"run_id": "t1", "grace_s": 1.0, "wait_exit_s": 5.0})()
    rep = pf.stop(args)
    assert killed == [] and rep["exited_on_their_own"] == [4242] and rep["skipped"] == [4242]


def test_allow_oracle_flag_reaches_preflight_command():
    """audit A4: --allow-oracle-overlap sets run.preflight.allow_oracle -> remote preflight gets --allow-oracle."""
    from ergo_tpu.launcher import launch
    run = launch.make_run(commit="0" * 40, run_id="t-a4", num_processes=8, mode="gate:ici_bench")
    assert "--allow-oracle" not in launch.preflight_command(run, 1)
    run["preflight"]["allow_oracle"] = True
    assert "--allow-oracle" in launch.preflight_command(run, 1)
