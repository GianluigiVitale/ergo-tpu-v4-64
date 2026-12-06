"""CC0 (PLAN §2): compile-cache dir keyed on versions + flags + mesh (not the commit), legacy `jax-cache` migrated by
renaming (idempotent), 2 newest keys kept, presence/size/boot_id reported, run.json rewritten with the resolved dir,
`dump_hlo` = cache off. Fake runners only (never ssh); the remote cache-prepare script runs locally on a tmp root."""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
import time

import pytest

from ergo_tpu.launcher import hosts as hs
from ergo_tpu.launcher import launch

SHA = "0123456789abcdef0123456789abcdef01234567"
SHA2 = "fedcba9876543210fedcba9876543210fedcba98"
LEGACY_V = {"jax": "0.11.2", "jaxlib": "0.11.2", "libtpu": "0.0.48.1"}


def _inner(start_cmd: str) -> str:
    """The tmux session's shell command (unquoted once)."""
    return shlex.split(start_cmd.split("tmux new-session -d -s ", 1)[1].split("; echo STARTED")[0])[1]


def _key(run, v=LEGACY_V):
    return launch.compile_cache_key(launch.cache_key_inputs(run, v))


def test_default_mesh_matches_runtime_config():
    from ergo_tpu.config import RuntimeConfig
    assert tuple(launch.DEFAULT_MESH) == tuple(RuntimeConfig().mesh_shape)
    assert launch.LEGACY_CACHE_PROFILE["mesh"] == list(RuntimeConfig().mesh_shape)


def test_key_depends_on_versions_flags_mesh_not_commit():
    base = launch.make_run(commit=SHA, run_id="a")
    k0 = _key(base)
    assert len(k0) == 12 and k0 == _key(launch.make_run(commit=SHA2, run_id="b"))          # commit NOT in the key
    assert k0 == _key(launch.make_run(commit=SHA, run_id="a", runtime={"mesh_shape": (8, 4)}))
    variants = [dict(v=dict(LEGACY_V, jax="0.11.3")), dict(v=dict(LEGACY_V, jaxlib="0.11.3")),
                dict(v=dict(LEGACY_V, libtpu="0.0.49")), dict(rt={"xla_flags": ("--xla_foo=1",)}),
                dict(rt={"libtpu_init_args": ("--xla_tpu_bar=true",)}), dict(rt={"mesh_shape": (32, 1)})]
    keys = {_key(launch.make_run(commit=SHA, run_id="a", runtime=x.get("rt")), x.get("v", LEGACY_V)) for x in variants}
    assert len(keys) == len(variants) and k0 not in keys
    sweep_a = launch.make_run(commit=SHA, run_id="a", cache_key_commit=True)
    sweep_b = launch.make_run(commit=SHA2, run_id="a", cache_key_commit=True)
    assert _key(sweep_a) != _key(sweep_b) and _key(sweep_a) != k0                          # sweeps key the commit
    run = launch.make_run(commit=SHA, run_id="a", cache_versions=LEGACY_V)
    assert run["paths"]["compile_cache"] == f"/dev/shm/ergo/jax-cache-{k0}"
    assert run["compile_cache"]["key"] == k0 and run["compile_cache"]["migrate_legacy"] is True
    assert launch.worker_env(run, 0)["JAX_COMPILATION_CACHE_DIR"] == f"/dev/shm/ergo/jax-cache-{k0}"


def test_legacy_profile_only_for_the_attempt_1_3_settings():
    m = lambda **kw: launch.make_run(commit=SHA, run_id="a", **kw)["compile_cache"]["migrate_legacy"]  # noqa: E731
    assert m(cache_versions=LEGACY_V)
    assert not m(cache_versions=LEGACY_V, runtime={"xla_flags": ("--xla_foo=1",)})
    assert not m(cache_versions=LEGACY_V, runtime={"mesh_shape": (32, 1)})
    assert not m(cache_versions=dict(LEGACY_V, jax="0.12.0", jaxlib="0.12.0"))
    assert not m(cache_versions=LEGACY_V, cache_key_commit=True)


def test_dump_hlo_turns_the_cache_off():
    run = launch.make_run(commit=SHA, run_id="a", dump_hlo=True, cache_versions=LEGACY_V)
    assert run["paths"]["compile_cache"] == "" and run["compile_cache"]["key"] is None
    assert launch.worker_env(run, 0)["JAX_COMPILATION_CACHE_DIR"] == ""
    assert "JAX_COMPILATION_CACHE_DIR='' " in _inner(launch.start_command(run, 0))


def test_unresolved_cache_refuses_to_start_and_dry_run_shows_pending():
    run = launch.make_run(commit=SHA, run_id="a")
    assert run["paths"]["compile_cache"] is None
    with pytest.raises(launch.LaunchError, match="not resolved"):
        launch.start_command(run, 0)
    with pytest.raises(launch.LaunchError, match="not resolved"):
        launch.cache_prepare_command(run)
    lines = []
    launch.start(hs.parse_hosts(None), run, dry_run=True, out=lines.append)
    text = "\n".join(lines)
    assert "jax-cache-<pending" in text and text.count("cache     : ") == 8
    resolved = launch.make_run(commit=SHA, run_id="a", cache_versions=LEGACY_V)
    lines.clear()
    launch.start(hs.parse_hosts(None), resolved, dry_run=True, out=lines.append)
    assert f"--op cache-prepare --root /dev/shm/ergo --key {_key(resolved)} --migrate 1 --keep 2" in "\n".join(lines)


def test_cache_prepare_refuses_roots_outside_dev_shm_ergo():
    run = launch.make_run(commit=SHA, run_id="a", cache_versions=LEGACY_V, root="/home/u/ergo")
    with pytest.raises(launch.LaunchError, match="outside"):
        launch.cache_prepare_command(run)
    run = launch.make_run(commit=SHA, run_id="a", cache_versions=LEGACY_V, root="/dev/shm/ergo-evil")
    with pytest.raises(launch.LaunchError, match="outside"):
        launch.cache_prepare_command(run)


def _prep(root, key, *, migrate=1, keep=2, no_prune=0):
    r = subprocess.run([sys.executable, "-", "--op", "cache-prepare", "--root", str(root), "--key", key,
                        "--migrate", str(migrate), "--keep", str(keep), "--no-prune", str(no_prune)],
                       input=launch.CACHE_PREP_SRC, env={**os.environ, "TMUX_TMPDIR": tempfile.mkdtemp()},
                       capture_output=True, text=True, timeout=60)   # hermetic: no live ergo-* tmux sessions seen
    assert r.returncode == 0, r.stderr[-500:]                          # (a TPU host running a job would skip prune)
    return launch.parse_json_report(r.stdout)


def test_remote_cache_prepare_migrates_once_prunes_and_reports(tmp_path):
    root = tmp_path / "ergo"
    legacy = root / "jax-cache"
    legacy.mkdir(parents=True)
    (legacy / "jit_decode-abc").write_bytes(b"x" * 100)
    key = "0123456789ab"
    rep = _prep(root, key)
    kd = root / f"jax-cache-{key}"
    assert rep["ok"] and rep["migrated"].startswith("renamed") and not legacy.exists()
    assert (kd / "jit_decode-abc").read_bytes() == b"x" * 100 and rep["files"] == 1 and rep["bytes"] == 100
    assert rep["existed"] and "boot_id" in rep and rep["legacy_present"] is False
    rep2 = _prep(root, key)                                                    # idempotent
    assert rep2["migrated"] is None and rep2["files"] == 1 and rep2["existed"]
    legacy.mkdir()                                                             # an old worker recreated it
    (legacy / "y").write_bytes(b"y")
    rep3 = _prep(root, key)
    assert rep3["migrated"].startswith("skipped: key dir exists") and (legacy / "y").exists() and rep3["files"] == 1
    rep4 = _prep(root, "bbbbbbbbbbbb", migrate=0)
    assert rep4["migrated"].startswith("skipped: run differs") and not rep4["existed"] and legacy.exists()
    # prune: current + the newest other key survive; foreign / non-key dirs are never touched
    now = time.time()
    for i, k in enumerate(("cccccccccccc", "dddddddddddd", "eeeeeeeeeeee")):
        d = root / f"jax-cache-{k}"
        d.mkdir()
        os.utime(d, (now - 1000 + i * 100, now - 1000 + i * 100))
    os.utime(kd, (now - 5000, now - 5000))
    os.utime(root / "jax-cache-bbbbbbbbbbbb", (now - 6000, now - 6000))
    (root / "jax-cache-notakey").mkdir()
    (root / "runs").mkdir()
    rep5 = _prep(root, key)                                                    # current key: touched, kept
    assert sorted(rep5["pruned"]) == ["jax-cache-bbbbbbbbbbbb", "jax-cache-cccccccccccc", "jax-cache-dddddddddddd"]
    assert rep5["kept"] == [f"jax-cache-{key}", "jax-cache-eeeeeeeeeeee"]
    assert sorted(p.name for p in root.iterdir()) == ["jax-cache", f"jax-cache-{key}", f"jax-cache-{key}.PINNED",
                                                       "jax-cache-eeeeeeeeeeee", "jax-cache-notakey", "runs"]
    r = subprocess.run([sys.executable, "-", "--root", str(root), "--key", "../../etc"], input=launch.CACHE_PREP_SRC,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and not launch.parse_json_report(r.stdout)["ok"]


def test_migrated_legacy_cache_is_pinned_and_no_prune_keeps_everything(tmp_path):
    """review:1 MED 3: a flag sweep (new key per arm) must not prune the cache migrated from attempts 1-3, and
    skip_preflight (no accel-busy guard) never prunes."""
    root = tmp_path / "ergo"
    (root / "jax-cache").mkdir(parents=True)
    (root / "jax-cache" / "e").write_bytes(b"x")
    base = "0123456789ab"
    assert _prep(root, base)["migrated"].startswith("renamed")
    assert (root / f"jax-cache-{base}.PINNED").is_file()
    now = time.time()
    for i, k in enumerate(("aaaaaaaaaaa1", "aaaaaaaaaaa2", "aaaaaaaaaaa3")):      # three sweep arms, newest last
        rep = _prep(root, k, migrate=0)
        os.utime(root / f"jax-cache-{k}", (now + i, now + i))
    os.utime(root / f"jax-cache-{base}", (now - 9000, now - 9000))              # the oldest of all
    rep = _prep(root, "aaaaaaaaaaa4", migrate=0)
    assert (root / f"jax-cache-{base}" / "e").exists() and f"jax-cache-{base}" in rep["kept"]
    assert rep["pinned"] == [f"jax-cache-{base}"] and f"jax-cache-{base}" not in rep["pruned"]
    assert rep["pruned"] == ["jax-cache-aaaaaaaaaaa2"]                          # arm 1 went at arm 3's prepare
    assert sorted(p.name for p in root.iterdir() if p.is_dir()) == [
        f"jax-cache-{base}", "jax-cache-aaaaaaaaaaa3", "jax-cache-aaaaaaaaaaa4"]
    rep = _prep(root, "aaaaaaaaaaa5", migrate=0, no_prune=1)
    assert rep["pruned"] == [] and rep["prune_skipped"] == "skip_preflight"
    assert (root / "jax-cache-aaaaaaaaaaa3").is_dir() and (root / "jax-cache-aaaaaaaaaaa4").is_dir()
    run = {"paths": {"root": "/dev/shm/ergo"}, "compile_cache": {"key": "aaaaaaaaaaa5"}}
    assert launch.cache_prepare_command(run, prune=False).endswith("--no-prune 1")


class FakeRunner:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def __call__(self, argv, data, timeout):
        self.calls.append((argv, data))
        return self.reply(argv, data)


def _pf_report(v=LEGACY_V):
    return "ERGO_JSON " + json.dumps({"ok": True, "problems": [], "venv": dict(v, python="3.12.15"),
                                      "accel": {"pids": []}, "time": None})


def _make_reply(*, fail_prepare_on=None, v=LEGACY_V):
    def reply(argv, data):
        cmd, host = argv[-1], argv[-2]
        if "RUN_WRITTEN" in cmd:
            return 0, "RUN_WRITTEN\n", ""
        if "--op preflight" in cmd:
            return 0, _pf_report(v), ""
        if "--op cache-prepare" in cmd:
            assert data == launch.CACHE_PREP_SRC.encode("utf-8")
            if host == fail_prepare_on:
                return 1, "", "OSError: [Errno 30] Read-only file system"
            key = cmd.split("--key ")[1].split()[0]
            return 0, "ERGO_JSON " + json.dumps({"ok": True, "key_dir": f"/dev/shm/ergo/jax-cache-{key}",
                                                 "files": 3, "bytes": 30, "boot_id": "b-" + host,
                                                 "migrated": None, "pruned": []}), ""
        if "PF_WRITTEN" in cmd:
            return 0, "PF_WRITTEN\n", ""
        return 0, "STARTED\n", ""
    return reply


def test_start_resolves_key_after_preflight_prepares_and_rewrites_run_json():
    hosts = hs.parse_hosts("ssh:h0,h1")
    run = launch.make_run(commit=SHA, run_id="t1", num_processes=2)
    fr = FakeRunner(_make_reply())
    res = launch.start(hosts, run, runner=fr, out=lambda s: None)
    key = _key(run)
    want = f"/dev/shm/ergo/jax-cache-{key}"
    assert res["compile_cache"] == want and run["compile_cache"]["migrate_legacy"] is True
    kinds = []
    for argv, data in fr.calls:
        c = argv[-1]
        kinds.append("write" if "RUN_WRITTEN" in c else "pre" if "--op preflight" in c else
                     "cache" if "--op cache-prepare" in c else "pfw" if "PF_WRITTEN" in c else "start")
    order = [k for i, k in enumerate(kinds) if i == 0 or kinds[i - 1] != k]
    assert order == ["write", "pre", "cache", "pfw", "write", "start"], order
    writes = [json.loads(d) for (a, d), k in zip(fr.calls, kinds) if k == "write"]
    assert writes[0]["paths"]["compile_cache"] is None and writes[-1]["paths"]["compile_cache"] == want
    assert writes[-1]["compile_cache"]["inputs"]["libtpu"] == "0.0.48.1"
    pfw = [json.loads(d) for (a, d), k in zip(fr.calls, kinds) if k == "pfw"]
    assert {p["preflight"]["compile_cache"]["boot_id"] for p in pfw} == {"b-h0", "b-h1"}
    starts = [a[-1] for (a, d), k in zip(fr.calls, kinds) if k == "start"]
    assert all(f"JAX_COMPILATION_CACHE_DIR={want}" in c for c in starts)


def test_start_fails_closed_on_cache_problems():
    hosts = hs.parse_hosts("ssh:h0,h1")
    fr = FakeRunner(_make_reply(fail_prepare_on="h1"))
    with pytest.raises(launch.LaunchError, match="compile cache prepare failed"):
        launch.start(hosts, launch.make_run(commit=SHA, run_id="t1", num_processes=2), runner=fr, out=lambda s: None)
    assert not any("tmux new-session" in a[-1] for a, _ in fr.calls)
    with pytest.raises(launch.LaunchError, match="skip_preflight needs"):
        launch.start(hosts, launch.make_run(commit=SHA, run_id="t1", num_processes=2), runner=FakeRunner(_make_reply()),
                     skip_preflight=True, out=lambda s: None)
    run = launch.make_run(commit=SHA, run_id="t1", num_processes=2, cache_versions=dict(LEGACY_V, libtpu="9"))
    with pytest.raises(launch.LaunchError, match="disagree with preflight"):
        launch.start(hosts, run, runner=FakeRunner(_make_reply()), out=lambda s: None)
    ok = launch.make_run(commit=SHA, run_id="t1", num_processes=2, cache_versions=LEGACY_V)
    res = launch.start(hosts, ok, runner=FakeRunner(_make_reply()), skip_preflight=True, out=lambda s: None)
    assert res["compile_cache"].endswith(_key(ok))


def test_start_with_dump_hlo_skips_the_cache():
    hosts = hs.parse_hosts("ssh:h0,h1")
    fr = FakeRunner(_make_reply())
    res = launch.start(hosts, launch.make_run(commit=SHA, run_id="t1", num_processes=2, dump_hlo=True), runner=fr,
                       out=lambda s: None)
    assert res["compile_cache"] == "" and not any("cache-prepare" in a[-1] for a, _ in fr.calls)
    starts = [_inner(a[-1]) for a, _ in fr.calls if "tmux new-session" in a[-1]]
    assert len(starts) == 2 and all("JAX_COMPILATION_CACHE_DIR='' " in c for c in starts)


def test_versions_from_reports_must_agree():
    rep = lambda v: {"venv": v}  # noqa: E731
    assert launch.cache_versions_from_reports({0: rep(LEGACY_V), 1: rep(LEGACY_V)}) == LEGACY_V
    nightly = {"jax": "0.11.2", "jaxlib": "0.11.2", "libtpu": None, "libtpu-nightly": "0.1.dev1"}
    assert launch.cache_versions_from_reports({0: rep(nightly)})["libtpu"] == "0.1.dev1"
    with pytest.raises(launch.LaunchError):
        launch.cache_versions_from_reports({0: rep(LEGACY_V), 1: rep(dict(LEGACY_V, libtpu="x"))})
    with pytest.raises(launch.LaunchError):
        launch.cache_versions_from_reports({0: {"ok": False}})
