"""PLAN §2 R (`ergo collect`) and R0 (`ergo shm-clean`): fake gcloud (dict-backed objects) and a fake ssh runner
that runs the remote script locally against a temp `.../ergo` tree. Never touches GCS or the pod."""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ergo_tpu.launcher import collect as C
from ergo_tpu.launcher.hosts import Host
from ergo_tpu.launcher.launch import ARTIFACTS_PREFIX

RID = "r20261203-120000"


class FakeGcs:
    """`storage cp <object> <local>` against a dict; records every argv."""

    def __init__(self, objects: dict[str, object]):
        self.objects = {k: (v if isinstance(v, (bytes, str)) else json.dumps(v)) for k, v in objects.items()}
        self.calls: list[list[str]] = []

    def __call__(self, argv):
        self.calls.append(list(argv))
        assert argv[:2] == ["storage", "cp"] and len(argv) == 4, argv
        src, dst = argv[2], argv[3]
        if src not in self.objects:
            return 1, "", f"ERROR: {src} not found (404)"
        v = self.objects[src]
        Path(dst).write_bytes(v if isinstance(v, bytes) else v.encode("utf-8"))
        return 0, "", ""


def _receipt(rank, *, commit="c0ffee" * 7, gate="prefill_parity", env=None, load_s=600.0, extra=None):
    r = {"run_id": RID, "rank": rank, "mode": f"gate:{gate}" if gate else "serve",
         "run": {"run_id": RID, "commit": commit, "num_processes": 8, "mode": f"gate:{gate}" if gate else "serve",
                 "gate": {"_sha_all": "feedbeef" * 8, "steps": ["prefill_parity_a", "decode_b"]}},
         "env": {"ERGO_PROCESS_ID": str(rank), "ERGO_COMMIT": commit, "XLA_FLAGS": "", "_names": "HOME,PATH"},
         "timings": {"load": load_s + rank, "compile_startup": 50.0 - rank},
         "programs": {"decode_b1": {"cache": {"hits": 2, "misses": 0}}, "prefill": {"cache": {"hits": 1, "misses": 1}}},
         "load": {"gb_per_s": 0.15 + rank / 100, "knobs": {"verify": "standard"},
                  "hbm_after_load": {"bytes_limit": 32_000_000_000, "bytes_in_use": 20_000_000_000,
                                     "peak_bytes_in_use": 21_000_000_000 + rank,
                                     "largest_free_block_bytes": 9_000_000_000}}}
    if env:
        r["env"].update(env)
    if extra:
        r.update(extra)
    return r


def _objects(n=8, gate="prefill_parity", status="PASS", skip=(), **kw):
    base = f"{ARTIFACTS_PREFIX}{RID}/"
    objs = {}
    for r in range(n):
        if ("receipt", r) not in skip:
            objs[f"{base}rank{r}/receipt.rank{r}.json"] = _receipt(r, gate=gate, **kw)
        if gate and ("gate", r) not in skip:
            objs[f"{base}rank{r}/gate-{gate}.rank{r}.json"] = {"status": status, "contract_sha": "abcd" * 10}
    if gate:
        objs[f"{base}rank0/gate-prefill_parity_a.rank0.json"] = {"status": "PASS"}
        objs[f"{base}rank0/gate-decode_b.rank0.json"] = {"status": "FAIL", "ok": False}
    objs[f"{base}rank0/xprof_manifest.json"] = {"traces": []}
    return objs


def _collect(tmp_path, objs, **kw):
    fake = FakeGcs(objs)
    res = C.collect(RID, "L3", out_root=tmp_path, date="2026-12-03", runner=fake, **kw)
    return res, fake


def test_cp_argv_bucket_guard(tmp_path):
    ok = f"{ARTIFACTS_PREFIX}{RID}/rank0/receipt.rank0.json"
    assert C.cp_argv(ok, tmp_path / "x") == ["storage", "cp", ok, str(tmp_path / "x")]
    for bad in ("gs://other-bucket/x.json", f"{ARTIFACTS_PREFIX}{RID}/rank0/", f"{ARTIFACTS_PREFIX}{RID}/*",
                f"{ARTIFACTS_PREFIX}{RID}/../x", "gs://YOUR_BUCKET/models/Ergo-mxfp4/config.json"):
        with pytest.raises(C.CollectError):
            C.cp_argv(bad, tmp_path / "x")
    with pytest.raises(C.CollectError):
        C.cp_argv(ok, "gs://YOUR_BUCKET/ergo-tpu/x")
    with pytest.raises(C.CollectError):
        C.collect(RID, "L3", prefix="gs://YOUR_BUCKET/models/", runner=FakeGcs({}), out_root=tmp_path)
    for rid, rung in (("../x", "L3"), (RID, "a/b"), (RID, "")):
        with pytest.raises(C.CollectError):
            C.collect(rid, rung, runner=FakeGcs({}), out_root=tmp_path)


def test_collect_full_run(tmp_path):
    res, fake = _collect(tmp_path, _objects())
    dest = tmp_path / "2026-12-03-L3"
    assert res["dest"] == str(dest) and not res["missing"]
    # 8 receipts + 8 gate JSONs + 2 ladder steps + 1 xprof manifest
    assert res["copied"] == 19 and (dest / "rank3" / "receipt.rank3.json").is_file()
    assert (dest / "rank0" / "gate-decode_b.rank0.json").is_file()
    assert len(res["optional_missing"]) == 7                       # xprof manifests of ranks 1-7
    for argv in fake.calls:                                         # per-file cp only: no ls, no recursion, no upload
        assert argv[:2] == ["storage", "cp"] and argv[2].startswith(ARTIFACTS_PREFIX + RID + "/rank")
        assert not argv[3].startswith("gs://") and "--recursive" not in argv and "-r" not in argv
    s = json.loads((dest / "summary.json").read_text(encoding="utf-8"))
    assert s["verdict"] == "PASS" and s["diffs"] == [] and s["commit"] == ["c0ffee" * 7]
    assert s["contract_sha"] == ["abcd" * 10] and s["prompt_sha"] == "feedbeef" * 8
    assert s["load_s"]["min"] == 600.0 and s["load_s"]["max_rank"] == 7
    assert s["compile_startup_s"]["min"] == 43.0 and s["compile_cache"] == {
        "hits": 24, "misses": 8, "hits_per_rank": {str(r): 3 for r in range(8)}}
    assert s["hbm_min_free_bytes"]["min"] == 32_000_000_000 - 21_000_000_007
    assert s["ladder_steps"] == {"prefill_parity_a": "PASS", "decode_b": "FAIL"}
    assert s["load_gb_per_s"]["min_rank"] == 0 and s["ranks_missing_receipt"] == []
    md = (dest / "summary.md").read_text(encoding="utf-8")
    assert RID in md and "**PASS**" in md and "none (env_fingerprint" in md and "decode_b: FAIL" in md
    assert "[M]" in md and "not merged into R1" in md


def test_collect_diffs_across_ranks(tmp_path):
    objs = _objects()
    base = f"{ARTIFACTS_PREFIX}{RID}/"
    objs[f"{base}rank3/receipt.rank3.json"] = _receipt(3, env={"XLA_FLAGS": "--leak", "TPU_VISIBLE_DEVICES": "0"})
    objs[f"{base}rank5/receipt.rank5.json"] = _receipt(5, commit="deadbeef" * 5)
    objs[f"{base}rank6/gate-prefill_parity.rank6.json"] = {"status": "PASS", "contract_sha": "ffff" * 10}
    objs[f"{base}rank7/receipt.rank7.json"] = dict(_receipt(7), run_id="r-other")
    res, _ = _collect(tmp_path, objs)
    fields = {d["field"] for d in res["summary"]["diffs"]}
    assert {"env.XLA_FLAGS", "env.TPU_VISIBLE_DEVICES", "env.ERGO_COMMIT", "commit", "contract_sha", "run_id",
            "run_id_mismatch"} <= fields
    assert "env.ERGO_PROCESS_ID" not in fields                     # differs by design
    md = (tmp_path / "2026-12-03-L3" / "summary.md").read_text(encoding="utf-8")
    assert "env.XLA_FLAGS" in md and "none (env_fingerprint" not in md


def test_collect_missing_files_and_verdict(tmp_path):
    res, _ = _collect(tmp_path, _objects(skip={("receipt", 5), ("gate", 0)}))
    s = res["summary"]
    assert s["ranks_missing_receipt"] == [5] and s["verdict"].startswith("MISSING")
    missing = {m["file"] for m in res["missing"]}
    assert missing == {"rank5/receipt.rank5.json", "rank0/gate-prefill_parity.rank0.json"}
    assert "rank5/gate-prefill_parity.rank5.json" in res["files"]  # follower gate JSONs are optional extras
    md = (tmp_path / "2026-12-03-L3" / "summary.md").read_text(encoding="utf-8")
    assert "Missing (required)" in md and "missing [5]" in md


def test_collect_nothing_found(tmp_path):
    res, fake = _collect(tmp_path, {})
    assert res["copied"] == 0 and res["summary"]["verdict"] == "n/a (not a gate run)"
    assert res["summary"]["ranks_missing_receipt"] == list(range(8))
    assert len(fake.calls) == 8 + 8                                  # receipts + xprof, nothing else


def test_collect_refuses_other_run_in_same_dir(tmp_path):
    _collect(tmp_path, _objects())
    _collect(tmp_path, _objects())                                   # same run again: fine (refresh)
    d = tmp_path / "2026-12-03-L3" / "summary.json"
    d.write_text(json.dumps({"run_id": "r-other"}), encoding="utf-8")
    with pytest.raises(C.CollectError):
        _collect(tmp_path, _objects())


def test_collect_serve_run_and_no_xprof(tmp_path):
    res, fake = _collect(tmp_path, _objects(gate=None), xprof=False)
    assert res["copied"] == 8 and res["summary"]["verdict"].startswith("n/a") and res["summary"]["gate"] is None
    assert all("xprof" not in a[2] for a in fake.calls)


def test_collect_load_check_sweep(tmp_path):
    base = f"{ARTIFACTS_PREFIX}{RID}/"
    objs = {}
    for r in range(8):
        rec = _receipt(r, gate="load_check")
        rec["run"]["gate"] = {"sweep": [{"reads_only": True}, {"threads": 64}]}
        rec["load_sweep"] = [{"config": i, "knobs": {"threads": 32 * (i + 1)}, "gb_per_s": 1.0 + i - r / 10,
                              "wall_s": 100.0 + r * 10, "read_bytes": 10e9,
                              "hbm_in_load_max_bytes": int(1e9) * (r + 1)} for i in range(2)]
        objs[f"{base}rank{r}/receipt.rank{r}.json"] = rec
        objs[f"{base}rank{r}/gate-load_check.rank{r}.json"] = {"status": "PASS", "ok": True}
        for i in range(2):
            objs[f"{base}rank{r}/load_report.rank{r}.{i}.json"] = {"config": i}
    res, fake = _collect(tmp_path, objs, load_reports=True)
    dest = tmp_path / "2026-12-03-L3"
    assert (dest / "rank7" / "load_report.rank7.1.json").is_file() and res["summary"]["verdict"] == "PASS"
    sw = res["summary"]["load_sweep"]
    assert [r["config"] for r in sw] == [0, 1] and sw[0]["gb_per_s"]["min_rank"] == 7
    assert sw[1]["wall_s"]["max"] == 170.0 and sw[1]["slowest_over_median"] == pytest.approx(170.0 / 135.0)
    assert sw[0]["gb_per_s_sum"] == pytest.approx(sum(1.0 - r / 10 for r in range(8)))   # informational only
    assert sw[0]["gb_per_s_agg"] == pytest.approx(80e9 / 170.0 / 1e9) and sw[0]["n_ranks_agg"] == 8   # LD1 number
    assert sw[1]["hbm_in_load_max_bytes"] == int(8e9)
    md = (dest / "summary.md").read_text(encoding="utf-8")
    assert "Load sweep" in md and "GB/s sum over ranks" in md and f"{sw[0]['gb_per_s_sum']:.3f}" in md
    assert "GB/s aggregate" in md and f"{sw[0]['gb_per_s_agg']:.3f}" in md and "| 8.00 |" in md
    res2, fake2 = _collect(tmp_path, objs)                          # default: no per-config reports
    assert not any("load_report" in a[2] for a in fake2.calls)


def test_hbm_min_free():
    assert C.hbm_min_free({"x": 1}) is None
    r = {"a": {"bytes_limit": 100, "bytes_in_use": 30, "peak_bytes_in_use": 60, "largest_free_block_bytes": 7},
         "b": [{"hbm": {"bytes_limit": 100, "bytes_in_use": 80}}]}
    assert C.hbm_min_free(r) == {"min_free_bytes": 20, "min_largest_free_block_bytes": 7}


# ------------------------------------------------------------------------------------------------ R0 shm-clean
def _inv_run(name, mtime, **kw):
    return {"name": name, "mtime": mtime, "live": False, "uploaded": True, "src": None, "bytes": 10, **kw}


def test_plan_cleanup_rules():
    root = "/dev/shm/ergo"
    inv = {"src_current": "s5", "src": [{"name": n, "mtime": t, "link": False} for n, t in
                                        (("s1", 1), ("s2", 2), ("s3", 3), ("s4", 4), ("s5", 5), ("s6", 6))]
           + [{"name": "current", "mtime": 9, "link": True}],
           "runs": [_inv_run("r1", 10, src="s1"), _inv_run("r2", 20, uploaded=False, src="s2"),
                    _inv_run("r3", 30, live=True, src="s3"), _inv_run("r4", 40), _inv_run("r5", 50),
                    _inv_run("r6", 60), _inv_run("r0", 5)],
           "tpu_logs": [{"name": "old.log", "mtime": 1}, {"name": "new.log", "mtime": 35}],
           "cwd_src": [], "oracle_running": False}
    pl = C.plan_cleanup(inv, keep_runs=2, keep_src=1, keep=["r0"], root=root)
    d = set(pl["delete"])
    assert {f"{root}/runs/r1", f"{root}/runs/r4"} == {p for p in d if "/runs/" in p}
    kept = dict(pl["kept"])
    assert kept[f"{root}/runs/r6"] == "newest" and kept[f"{root}/runs/r5"] == "newest"
    assert kept[f"{root}/runs/r3"] == "live" and kept[f"{root}/runs/r0"] == "keep-list"
    assert [p for p, _ in pl["skipped"]] == [f"{root}/runs/r2"]       # old but upload not verified: kept
    # src: s6 newest, s5 current, s3 (live run) + s2 (unverified run) used, s1's run is deleted -> s1 deleted, s4 too
    assert {p for p in d if "/src/" in p} == {f"{root}/src/s1", f"{root}/src/s4"}
    assert f"{root}/src/current" not in d
    # tpu_logs older than the oldest kept run (r0, mtime 5): old.log only
    assert {p for p in d if "/tpu_logs/" in p} == {f"{root}/tpu_logs/old.log"}
    assert not any("jax-cache" in p for p in d)


def _mk(p: Path, text="x", mtime=None):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    if mtime is not None:
        os.utime(p, (mtime, mtime))


def _tree(tmp_path) -> Path:
    root = tmp_path / "ergo"
    now = time.time()
    for i, n in enumerate(("aaa", "bbb", "ccc", "ddd")):
        _mk(root / "src" / n / "ergo_tpu" / "__init__.py")
        os.utime(root / "src" / n, (now - 1000 + i, now - 1000 + i))
    up = json.dumps({"event": "artifacts_upload", "uploaded": True, "by": "wrapper"}, separators=(",", ":"))
    no = json.dumps({"event": "artifacts_upload", "uploaded": False}, separators=(",", ":"))
    spec = {"r1": (now - 900, up, "aaa"), "r2": (now - 800, no, "bbb"), "r3": (now - 700, up, "ccc"),
            "r4": (now - 600, up, "ddd"), "r5": (now - 500, up, "ddd")}
    for n, (t, ev, src) in spec.items():
        d = root / "runs" / n
        _mk(d / "rank0.jsonl", '{"event":"start"}\n' + ev + "\n")
        _mk(d / "xprof" / "trace.pb", "y" * 1000)
        _mk(d / "run.json", json.dumps({"paths": {"src": f"/dev/shm/ergo/src/{src}"}}), mtime=t)
    _mk(root / "runs" / "r3" / "rank0.pid.json", "{not json")          # unreadable pid record -> treated live
    _mk(root / "tpu_logs" / "old.log", "z", mtime=now - 950)
    _mk(root / "tpu_logs" / "new.log", "z", mtime=now - 10)
    _mk(root / "jax-cache-abc" / "entry", "c" * 50)
    (tmp_path / "proc").mkdir(exist_ok=True)          # empty fake process table (no live process of ours)
    return root


def _local_runner(calls):
    def run(argv, data, timeout):
        cmd = shlex.split(argv[-1])
        assert cmd[:2] == ["python3", "-"], cmd
        calls.append(cmd)
        p = subprocess.run([sys.executable, *cmd[1:]], input=data, capture_output=True, timeout=timeout)
        return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")
    return run


def test_shm_clean_dry_run_then_execute(tmp_path):
    root = _tree(tmp_path)
    rootp = root.as_posix()
    hosts = [Host(0, "ssh", "fake-w0")]
    calls = []
    proc = (tmp_path / "proc").as_posix()
    res = C.shm_clean(hosts, keep_runs=2, keep_src=1, runner=_local_runner(calls), root=rootp, proc_root=proc)
    assert res["ok"], res["lines"]
    pl = res["hosts"][0]["plan"]
    assert set(pl["delete"]) == {f"{rootp}/runs/r1", f"{rootp}/src/aaa", f"{rootp}/tpu_logs/old.log"}
    assert dict(pl["kept"])[f"{rootp}/runs/r3"] == "live"
    assert [p for p, _ in pl["skipped"]] == [f"{rootp}/runs/r2"]
    assert len(calls) == 1 and (root / "runs" / "r1").exists()        # dry run: nothing removed
    assert any("dry run" in ln for ln in res["lines"])
    res = C.shm_clean(hosts, keep_runs=2, keep_src=1, runner=_local_runner(calls), root=rootp, execute=True,
                      proc_root=proc)
    assert res["ok"], res["lines"]
    assert sorted(res["hosts"][0]["deleted"]) == sorted(pl["delete"]) and res["hosts"][0]["refused"] == []
    assert not (root / "runs" / "r1").exists() and not (root / "src" / "aaa").exists()
    assert not (root / "tpu_logs" / "old.log").exists() and (root / "tpu_logs" / "new.log").exists()
    for keep in ("runs/r2", "runs/r3", "runs/r4", "runs/r5", "src/bbb", "src/ccc", "src/ddd", "jax-cache-abc"):
        assert (root / keep).exists(), keep


def test_remote_delete_revalidates_paths(tmp_path):
    root = _tree(tmp_path)
    rootp = root.as_posix()
    outside = tmp_path / "outside.txt"
    _mk(outside)
    bad = [outside.as_posix(), f"{rootp}/runs/r1/../../outside.txt", f"{rootp}/runs", f"{rootp}/src/current",
           f"{rootp}/jax-cache-abc", f"{rootp}/runs/r3", f"{rootp}/runs/r2", f"{rootp}/runs/nope",
           f"{rootp}/runs/r1/xprof"]
    p = subprocess.run([sys.executable, "-", "--op", "delete", "--root", rootp, "--paths-json", json.dumps(bad),
                        "--proc-root", (tmp_path / "proc").as_posix()],
                       input=C.SHM_SCRIPT.encode(), capture_output=True, timeout=60)
    rep = json.loads(p.stdout.decode().strip().splitlines()[-1])
    assert rep["deleted"] == [] and len(rep["refused"]) == len(bad)
    why = dict(rep["refused"])
    assert why[f"{rootp}/runs/r3"] == "live run" and why[f"{rootp}/runs/r2"] == "no verified upload"
    assert outside.exists() and (root / "jax-cache-abc").exists() and (root / "runs" / "r1" / "xprof").exists()
    p = subprocess.run([sys.executable, "-", "--op", "inventory", "--root", (tmp_path / "notergo").as_posix()],
                       input=C.SHM_SCRIPT.encode(), capture_output=True, timeout=60)
    assert p.returncode == 2                                             # root must be .../ergo


def test_shm_clean_guards_and_inventory_failure(tmp_path):
    with pytest.raises(C.CollectError):
        C.shm_clean([Host(0, "ssh", "x")], root="/", runner=lambda *a: (0, "", ""))
    with pytest.raises(C.CollectError):
        C.shm_clean([Host(0, "ssh", "x")], keep_runs=0, runner=lambda *a: (0, "", ""))
    res = C.shm_clean([Host(0, "ssh", "x"), Host(1, "ssh", "y")], runner=lambda argv, d, t: (255, "", "refused"))
    assert not res["ok"] and all("inventory FAILED" in ln for ln in res["lines"][:2])


def test_gate_status_unsealed_is_invalid():
    """review:0 #6: an unsealed result (no status) is INVALID whatever its ok; only a declared measurement goes by ok
    (same rule as worker.gate_exit_code and ladder status_of)."""
    from ergo_tpu.launcher import collect as CO
    assert CO._gate_status({"ok": True}) == "INVALID" and CO._gate_status({"ok": False}) == "INVALID"
    assert CO._gate_status({"kind": "measurement", "ok": True}) == "PASS"
    assert CO._gate_status({"status": "FAIL", "ok": False}) == "FAIL" and CO._gate_status(None) is None


def test_shm_clean_oracle_leftovers_and_cwd_protection(tmp_path):
    """review:1 MED 1: oracle-ckpt/* goes only when no oracle process runs, oracle-cache entries only with a verified
    upload marker; MED-LOW 4: a src dir that a live process uses as cwd is kept (plan AND remote re-check); an
    unreadable process table keeps both (fail safe)."""
    root = _tree(tmp_path)
    rootp = root.as_posix()
    _mk(root / "oracle-ckpt" / "k1" / "L3.npy", "h" * 100)
    _mk(root / "oracle-ckpt" / "check-k2" / "progress.json", "{}")
    _mk(root / "oracle-cache" / "a.npz", "a" * 10)
    _mk(root / "oracle-cache" / "a.npz.uploaded", "gs://YOUR_BUCKET/ergo-tpu/oracle-cache/a.npz")
    _mk(root / "oracle-cache" / "b.npz", "b" * 10)
    proc = tmp_path / "proc"
    _mk(proc / "4242" / "cmdline", "python3\0-m\0pytest\0")
    _mk(proc / "4242" / "cwd", (root / "src" / "aaa").as_posix())       # a live single-host job runs from src/aaa
    _mk(proc / "4343" / "cmdline", "python3\0scripts/oracle_precompute.py\0--prompts\0p.json\0")
    hosts = [Host(0, "ssh", "fake-w0")]
    res = C.shm_clean(hosts, keep_runs=2, keep_src=1, runner=_local_runner([]), root=rootp, proc_root=proc.as_posix())
    pl = res["hosts"][0]["plan"]
    kept = dict(pl["kept"])
    assert kept[f"{rootp}/src/aaa"] == "cwd of a live process" and f"{rootp}/src/aaa" not in pl["delete"]
    assert kept[f"{rootp}/oracle-ckpt/k1"] == "oracle process running"
    assert f"{rootp}/oracle-cache/a.npz" in pl["delete"]
    assert dict(pl["skipped"])[f"{rootp}/oracle-cache/b.npz"] == "no verified upload marker"
    # the remote delete re-checks: forced paths are refused while the oracle runs / the job lives
    forced = [f"{rootp}/src/aaa", f"{rootp}/oracle-ckpt/k1", f"{rootp}/oracle-cache/b.npz"]
    p = subprocess.run([sys.executable, "-", "--op", "delete", "--root", rootp, "--paths-json", json.dumps(forced),
                        "--proc-root", proc.as_posix()], input=C.SHM_SCRIPT.encode(), capture_output=True,
                       timeout=60)
    why = dict(json.loads(p.stdout.decode().strip().splitlines()[-1])["refused"])
    assert why == {forced[0]: "cwd of a live process", forced[1]: "oracle process running",
                   forced[2]: "no verified upload marker"}
    # oracle finished: its checkpoints and the uploaded cache entry (+ marker) go
    (proc / "4343" / "cmdline").unlink()
    res = C.shm_clean(hosts, keep_runs=2, keep_src=1, runner=_local_runner([]), root=rootp, proc_root=proc.as_posix(),
                      execute=True)
    assert res["ok"], res["lines"]
    assert not (root / "oracle-ckpt" / "k1").exists() and not (root / "oracle-ckpt" / "check-k2").exists()
    assert not (root / "oracle-cache" / "a.npz").exists() and not (root / "oracle-cache" / "a.npz.uploaded").exists()
    assert (root / "oracle-cache" / "b.npz").exists() and (root / "src" / "aaa").exists()
    # no readable process table: nothing in src/ or oracle-ckpt/ is deleted
    _mk(root / "oracle-ckpt" / "k3" / "x", "x")
    res = C.shm_clean(hosts, keep_runs=2, keep_src=1, runner=_local_runner([]), root=rootp,
                      proc_root=(tmp_path / "noproc").as_posix())
    pl = res["hosts"][0]["plan"]
    assert not any("/src/" in p or "/oracle-ckpt/" in p for p in pl["delete"])
    assert dict(pl["kept"])[f"{rootp}/oracle-ckpt/k3"] == "process table unreadable"


def test_collect_router_files_and_per_gate_manifests(tmp_path):
    """requests-px2 #1: rank 0's router_idx.npz + router_summary.json are copied (exact paths, optional) for a
    router_stats run; per-gate xprof manifests (decode_bench / spec_verify_cost) are fetched too (review L1)."""
    objs = _objects(gate="router_stats")
    base = f"{ARTIFACTS_PREFIX}{RID}/"
    objs[f"{base}rank0/router_idx.npz"] = {"npz": 1}
    objs[f"{base}rank0/router_summary.json"] = {"tokens": 10}
    res, _ = _collect(tmp_path, objs)
    files = set(res["files"])
    assert {"rank0/router_idx.npz", "rank0/router_summary.json"} <= files
    assert not any("router_idx" in f for f in res["optional_missing"])
    objs = _objects(gate="decode_bench")
    objs[f"{base}rank0/xprof_manifest-decode_bench.json"] = {"traces": []}
    res, _ = _collect(tmp_path / "b", objs)
    assert "rank0/xprof_manifest-decode_bench.json" in set(res["files"])
    assert not any(f.startswith("rank0/router_") for f in res["files"] + res["optional_missing"])


def test_sweep_aggregate_is_bytes_over_slowest_wall():
    """audit #6 review: two hosts under a shared 2 GB/s cap, 10 GB each, split 1.5/0.5 at first -> walls 6.67 s and
    10 s. The per-rank sum (1.5 + 1.0 = 2.5) overstates what they drew together; bytes / max wall = 2.0 does not."""
    from ergo_tpu.launcher.collect import _sweep_table
    rows = {0: [{"gb_per_s": 1.5, "wall_s": 10 / 1.5, "read_bytes": 10e9}],
            1: [{"gb_per_s": 1.0, "wall_s": 10.0, "read_bytes": 10e9}]}
    t = _sweep_table(rows)[0]
    assert t["gb_per_s_sum"] == pytest.approx(2.5) and t["gb_per_s_agg"] == pytest.approx(2.0)
    assert t["hbm_in_load_max_bytes"] is None
    rows[1][0]["read_bytes"] = None                       # a rank without bytes is left out of the aggregate
    assert _sweep_table(rows)[0]["n_ranks_agg"] == 1
