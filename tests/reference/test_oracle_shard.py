"""Audit #10: the sharded CPU oracle (scripts/oracle_precompute.py --shard i/n, --merge-shards, --priority/--waves).

The claim under test: a seal (or a B6 precompute) split over N hosts by sequence and merged is BITWISE the unsharded
one (logits, cache entries, gate verdicts), with unchanged cache keys. Every check of the merge has a must-FAIL
mutant (missing shard, corrupt file, edited file with a forged sha, another todo, other key params, other
provenance, a conflicting duplicate)."""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from ergo_tpu.reference import cache as C
from ergo_tpu.reference import shard as SH

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.filterwarnings("ignore:Mismatch dtype between input and weight")


def _script():
    spec = importlib.util.spec_from_file_location("oracle_precompute_shard", ROOT / "scripts" / "oracle_precompute.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OP = _script()


@pytest.fixture(autouse=True)
def _cpu_platform(monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")


def _hygiene(tmp_path) -> list[str]:
    (tmp_path / "proc").mkdir(exist_ok=True)
    (tmp_path / "self").mkdir(exist_ok=True)
    mi = tmp_path / "meminfo"
    mi.write_text("MemTotal: 400000000 kB\nMemAvailable: 390000000 kB\n", encoding="utf-8")
    return ["--proc-root", str(tmp_path / "proc"), "--proc-self", str(tmp_path / "self"), "--meminfo", str(mi),
            "--cgroup", str(tmp_path / "nocg"), "--nice", "0", "--ckpt-root", str(tmp_path / "ck")]


# ------------------------------------------------------------------------------------------------ plan (fast)
def test_parse_shard():
    assert SH.parse_shard("") is None and SH.parse_shard(None) is None
    assert SH.parse_shard("0/1") == (0, 1) and SH.parse_shard("3/4") == (3, 4)
    for bad in ("4/4", "-1/4", "1/0", "1", "a/b", "1/2/3"):
        with pytest.raises(ValueError):
            SH.parse_shard(bad)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 8, 20])
def test_assign_covers_every_item_once_deterministic_and_balanced(n):
    lens = [65, 987, 1030, 2100, 70, 129, 150, 88, 300, 96, 112, 140, 77]       # the L4 seal shape (13 sequences)
    a = SH.assign(lens, n)
    assert a == SH.assign(list(lens), n)                         # deterministic
    assert sorted(set(a)) == list(range(min(n, len(lens))))      # every shard used when there is work for it
    assert all(0 <= k < n for k in a) and len(a) == len(lens)    # each item exactly one shard
    load = [sum(SH.cost(t) for t, k in zip(lens, a) if k == s) for s in range(n)]
    assert max(load) - min(load) <= max(SH.cost(t) for t in lens) + 1e-9      # LPT bound
    # must-FAIL mutant of the balance check: everything on shard 0
    bad = [0] * len(lens)
    bl = [sum(SH.cost(t) for t, k in zip(lens, bad) if k == s) for s in range(n)]
    assert n == 1 or max(bl) - min(bl) > max(SH.cost(t) for t in lens)


def test_waves_and_priority_order():
    gates = [{"prefill_parity"}, {"decode_parity"}, {"prefill_parity", "decode_parity"}, {"decode_parity"}]
    assert SH.priority_waves(gates, ["decode_parity"], 1) == [0, 0, 0, 0]
    assert SH.priority_waves(gates, ["decode_parity"], 2) == [1, 0, 0, 0]
    assert SH.priority_order(gates, ["decode_parity"]) == [1, 2, 3, 0]
    assert SH.priority_order(gates, []) == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        SH.priority_waves(gates, [], 3)
    seqs = [tuple(range(n)) for n in (40, 70, 33, 34)]
    plan = SH.make_plan(seqs, gates, 2, waves=2, priority=["decode_parity"])
    assert [p["wave"] for p in plan] == [1, 0, 0, 0]
    w0 = [p["shard"] for p in plan if p["wave"] == 0]
    assert sorted(set(w0)) == [0, 1]             # the first wave is spread over both shards
    assert plan == SH.make_plan(seqs, gates, 2, waves=2, priority=["decode_parity"])


def test_provenance_diff_ignores_host_only():
    p = SH.provenance(code_sha="c" * 64)
    assert {"torch", "torch_threads", "numpy", "cpu_model", "cpu_flags_sha", "code_sha", "python",
            "torch_cpu_capability", "env"} <= set(p)
    q = dict(p, host="other", pid=1, argv=["x"])
    assert SH.provenance_diff(p, q) == []
    assert SH.provenance_diff(p, dict(p, torch_threads=(p["torch_threads"] or 1) + 1))      # must-FAIL
    assert SH.provenance_diff(p, dict(p, cpu_flags_sha="0" * 16))
    # review 2026-12-03: kernel dispatch level, math-lib env vars and the oracle's job_threads / store_f32 are strict;
    # dequant_cache_gb is informational (a cache of the same values)
    assert SH.provenance_diff(p, dict(p, torch_cpu_capability="NO AVX"))
    assert SH.provenance_diff(p, dict(p, env={"OMP_NUM_THREADS": "3"}))
    q = SH.provenance(code_sha="c", extra={"job_threads": 7, "store_f32": True, "dequant_cache_gb": 80.0})
    assert SH.provenance_diff(q, dict(q, job_threads=1)) and SH.provenance_diff(q, dict(q, store_f32=False))
    assert SH.provenance_diff(q, dict(q, dequant_cache_gb=40.0)) == []


def test_tables_bitwise_equal_catches_one_ulp():
    rng = np.random.default_rng(0)
    a = {"x": rng.standard_normal((5, 7)).astype(np.float32)}
    b = {"x": a["x"].copy()}
    assert SH.tables_bitwise_equal(a, b) == []
    b["x"][2, 3] = np.nextafter(b["x"][2, 3], np.float32(np.inf))      # must-FAIL mutant: 1 ulp
    assert SH.tables_bitwise_equal(a, b)
    assert SH.tables_bitwise_equal(a, {})
    neg0 = {"x": np.zeros((1, 1), np.float32)}
    assert SH.tables_bitwise_equal(neg0, {"x": -neg0["x"]})       # -0.0 != +0.0 bitwise


# ------------------------------------------------------------------------------------------------ writer / merge (fast)
def _shards(tmp_path, n=2, seqs=None, kp=None, prov=None):
    seqs = seqs or [tuple(range(1, k + 1)) for k in (5, 9, 3, 7)]
    gates = [{"g"}] * len(seqs)
    kp = kp or {"index_sha": "i", "code_sha": "c", "mode": "engine"}
    todo = {"run_id": "r", "items": [{"gate": "g", "kind": "prefill_rows", "ids": list(s)} for s in seqs]}
    plan = SH.make_plan(seqs, gates, n)
    prov = prov or SH.provenance(code_sha="c")
    rng = np.random.default_rng(1)
    full = {SH.ids_sha(s): rng.standard_normal((len(s), 11)).astype(np.float32) for s in seqs}
    dirs = []
    for i in range(n):
        d = tmp_path / f"shard-{i}of{n}"
        w = SH.ShardWriter(d, {"todo_sha": SH.todo_sha(todo), "run_id": "r", "shard": i, "n_shards": n, "waves": 1,
                               "priority": [], "plan": plan, "key_params": kp, "provenance": dict(prov, host=f"h{i}")})
        for s, p in zip(seqs, plan):
            if p["shard"] == i:
                w.put(s, full[SH.ids_sha(s)], wave=0, source="computed")
        w.finish()
        dirs.append(d)
    return todo, plan, kp, dirs, full


def test_writer_and_merge_roundtrip_and_every_must_fail(tmp_path):
    todo, plan, kp, dirs, full = _shards(tmp_path)
    ok = SH.load_shards(dirs, todo_digest=SH.todo_sha(todo), key_params=kp, plan=plan)
    assert ok["problems"] == [] and ok["missing"] == [] and SH.tables_bitwise_equal(ok["table"], full) == []
    assert all(isinstance(x, np.memmap) for x in ok["table"].values())      # default: no heap copy (review LOW)
    del ok
    # one shard missing -> refused; --partial -> accepted with the missing sequences listed
    one = SH.load_shards(dirs[:1], todo_digest=SH.todo_sha(todo), key_params=kp, plan=plan, mmap=False)
    assert any("not given" in p for p in one["problems"]) and any("missing" in p for p in one["problems"])
    part = SH.load_shards(dirs[:1], todo_digest=SH.todo_sha(todo), key_params=kp, plan=plan, partial=True,
                          mmap=False)
    assert part["problems"] == [] and part["missing"]
    # another todo / other key params / another plan
    assert SH.load_shards(dirs, todo_digest="0" * 64, key_params=kp, plan=plan)["problems"]
    assert SH.load_shards(dirs, todo_digest=SH.todo_sha(todo), key_params=dict(kp, code_sha="x"),
                          plan=plan)["problems"]
    assert SH.load_shards(dirs, todo_digest=SH.todo_sha(todo), key_params=kp,
                          plan=SH.make_plan([tuple(range(1, 6))], [{"g"}], 2))["problems"]
    # the same shard twice
    assert any("twice" in p for p in SH.load_shards([dirs[0], dirs[0], dirs[1]], todo_digest=SH.todo_sha(todo),
                                                     key_params=kp, plan=plan)["problems"])
    # a corrupt logits file (sha256 no longer matches)
    m = json.loads((dirs[1] / SH.MANIFEST).read_text(encoding="utf-8"))
    f = dirs[1] / next(iter(m["sequences"].values()))["file"]
    a = np.load(f)
    a.flat[0] = np.nextafter(a.flat[0], np.float32(np.inf))
    np.save(f, a)
    bad = SH.load_shards(dirs, todo_digest=SH.todo_sha(todo), key_params=kp, plan=plan)
    assert any("sha256" in p for p in bad["problems"])
    # ... with a forged manifest sha the merge accepts it, and only the bitwise comparison sees it (must-FAIL of
    # the sharded == unsharded check)
    sha = next(iter(m["sequences"]))
    m["sequences"][sha]["sha256"] = SH.file_sha256(f)
    (dirs[1] / SH.MANIFEST).write_text(json.dumps(m), encoding="utf-8")
    forged = SH.load_shards(dirs, todo_digest=SH.todo_sha(todo), key_params=kp, plan=plan, mmap=False)
    assert forged["problems"] == [] and SH.tables_bitwise_equal(forged["table"], full)
    # must-FAIL of the dtype / shape check: an f64 file (sha forged to match) is refused
    np.save(f, a.astype(np.float64))
    m["sequences"][sha]["sha256"] = SH.file_sha256(f)
    (dirs[1] / SH.MANIFEST).write_text(json.dumps(m), encoding="utf-8")
    assert any("expected f32" in p for p in SH.load_shards(dirs, todo_digest=SH.todo_sha(todo), key_params=kp,
                                                            plan=plan, mmap=False)["problems"])
    np.save(f, a[:1])                                     # f32 but the wrong number of rows
    m["sequences"][sha]["sha256"] = SH.file_sha256(f)
    (dirs[1] / SH.MANIFEST).write_text(json.dumps(m), encoding="utf-8")
    assert any("expected f32" in p for p in SH.load_shards(dirs, todo_digest=SH.todo_sha(todo), key_params=kp,
                                                            plan=plan, mmap=False)["problems"])


def test_merge_refuses_other_provenance_and_incomplete_and_conflicts(tmp_path):
    todo, plan, kp, dirs, full = _shards(tmp_path / "a")
    m = json.loads((dirs[1] / SH.MANIFEST).read_text(encoding="utf-8"))
    m["provenance"]["torch_threads"] = 999
    (dirs[1] / SH.MANIFEST).write_text(json.dumps(m), encoding="utf-8")
    got = SH.load_shards(dirs, todo_digest=SH.todo_sha(todo), key_params=kp, plan=plan)
    assert any("provenance" in p and "torch_threads" in p for p in got["problems"])
    # an incomplete shard (killed / still running) is refused unless --partial
    todo, plan, kp, dirs, full = _shards(tmp_path / "b")
    m = json.loads((dirs[0] / SH.MANIFEST).read_text(encoding="utf-8"))
    m["complete"] = False
    (dirs[0] / SH.MANIFEST).write_text(json.dumps(m), encoding="utf-8")
    assert any("not complete" in p for p in SH.load_shards(dirs, todo_digest=SH.todo_sha(todo), key_params=kp,
                                                            plan=plan)["problems"])
    # the same sequence in two shards with different bits
    todo, plan, kp, dirs, full = _shards(tmp_path / "c")
    m0 = json.loads((dirs[0] / SH.MANIFEST).read_text(encoding="utf-8"))
    sha, e = next(iter(m0["sequences"].items()))
    other = np.load(dirs[0] / e["file"]) * np.float32(2)
    (dirs[1] / e["file"]).parent.mkdir(parents=True, exist_ok=True)
    np.save(dirs[1] / e["file"], other)
    m1 = json.loads((dirs[1] / SH.MANIFEST).read_text(encoding="utf-8"))
    m1["sequences"][sha] = dict(e, sha256=SH.file_sha256(dirs[1] / e["file"]))
    (dirs[1] / SH.MANIFEST).write_text(json.dumps(m1), encoding="utf-8")
    assert any("differs bitwise" in p for p in SH.load_shards(dirs, todo_digest=SH.todo_sha(todo), key_params=kp,
                                                               plan=plan)["problems"])


def test_head_check_without_a_plan(tmp_path):
    """Must-FAIL of the head comparison: shards that disagree on waves / priority (plan=None, so only the head
    comparison can see it) are refused."""
    todo, plan, kp, dirs, full = _shards(tmp_path)
    assert SH.load_shards(dirs, todo_digest=SH.todo_sha(todo), key_params=kp, plan=None, mmap=False)["problems"] == []
    for field, val in (("priority", ["decode_parity"]), ("waves", 2), ("n_shards", 3)):
        m = json.loads((dirs[1] / SH.MANIFEST).read_text(encoding="utf-8"))
        keep = m[field]
        m[field] = val
        (dirs[1] / SH.MANIFEST).write_text(json.dumps(m), encoding="utf-8")
        got = SH.load_shards(dirs, todo_digest=SH.todo_sha(todo), key_params=kp, plan=None, mmap=False)
        assert any("differ from the first shard" in p for p in got["problems"]), field
        m[field] = keep
        (dirs[1] / SH.MANIFEST).write_text(json.dumps(m), encoding="utf-8")


def test_run_merge_checks_the_shards_plan_against_the_todo(tmp_path):
    """Must-FAIL of run_merge's own plan: shards that all carry the same stale plan (another assign()) are refused,
    and the coverage is the todo's, not the shards' plan."""
    import argparse
    todo, plan, kp, dirs, full = _shards(tmp_path / "s")
    todo["key_params"] = kp
    for d in dirs:
        m = json.loads((d / SH.MANIFEST).read_text(encoding="utf-8"))
        m["todo_sha"] = SH.todo_sha(todo)
        (d / SH.MANIFEST).write_text(json.dumps(m), encoding="utf-8")
    a = argparse.Namespace(shard_out=str(tmp_path / "so"), merge_shards=[str(d) for d in dirs], partial=False,
                           todo=str(tmp_path / "todo.json"), result=None)
    good = SH.load_shards(dirs, todo_digest=SH.todo_sha(todo), key_params=kp, plan=plan, mmap=False)
    assert good["problems"] == []
    stale = [dict(p, shard=1 - p["shard"]) for p in plan]          # every shard agrees, the todo's plan does not
    for d in dirs:
        m = json.loads((d / SH.MANIFEST).read_text(encoding="utf-8"))
        m["plan"] = stale
        (d / SH.MANIFEST).write_text(json.dumps(m), encoding="utf-8")
    r = OP.run_merge(a, todo)
    assert r["ok"] is False and any("plan differs" in p for p in r["refused"])


def test_fetch_redownloads_a_corrupt_local_copy(tmp_path):
    pre = "gs://YOUR_BUCKET/ergo-tpu/oracle-shards/r/"
    up, down = _fake_bucket(tmp_path / "bucket", pre)
    seqs = [tuple(range(1, 6))]
    head = {"todo_sha": "t", "run_id": "r", "shard": 0, "n_shards": 1, "waves": 1, "priority": [],
            "plan": SH.make_plan(seqs, [{"g"}], 1), "key_params": {"a": 1}, "provenance": {}}
    w = SH.ShardWriter(tmp_path / "l" / "shard-0of1", head, remote=pre + "shard-0of1/", upload=up)
    w.put(seqs[0], np.ones((5, 4), np.float32), wave=0, source="computed")
    w.finish()
    d = SH.fetch_shard(pre + "shard-0of1", tmp_path / "m", download=down)
    f = next((d / SH.LOGITS_DIR).glob("*.npy"))
    good = f.read_bytes()
    f.write_bytes(good[:-4] + b"\0\0\0\1")                     # a stale / corrupt local copy from an earlier merge
    SH.fetch_shard(pre + "shard-0of1", tmp_path / "m", download=down)
    assert f.read_bytes() == good


def test_entry_dirs_bitwise_equal(tmp_path):
    k = C.OracleKey.make(ids=[1, 2, 3], index_sha="i", code_sha="c", mode="engine", mxfp8_act=True,
                         shared_layout="in_out", round_route_bf16=False)
    lg = np.random.default_rng(0).standard_normal((3, 9)).astype(np.float32)
    for d, meta in (("a", {"job": "p"}), ("b", {"job": "q", "provenance": {"host": "w5"}})):
        C.OracleCache(tmp_path / d).put(k, C.build_entry(k, [1, 2, 3], lg, k=4, extra_meta=meta), upload=False)
    r = SH.entry_dirs_bitwise_equal(tmp_path / "a", tmp_path / "b")
    assert r["compared"] == [k.filename] and r["diffs"] == [] and r["only_in_a"] == []      # meta is not compared
    lg2 = lg.copy()
    lg2[1, 2] = np.nextafter(lg2[1, 2], np.float32(np.inf))                                # must-FAIL: 1 ulp
    C.OracleCache(tmp_path / "b").put(k, C.build_entry(k, [1, 2, 3], lg2, k=4), upload=False)
    assert SH.entry_dirs_bitwise_equal(tmp_path / "a", tmp_path / "b")["diffs"]


def test_entry_provenance_mixed_strict_and_closes(monkeypatch):
    from types import SimpleNamespace as NS

    class E:
        def __init__(self, meta):
            self.meta, self.closed = meta, False

        def close(self):
            self.closed = True
    p0 = {"torch_threads": 4, "host": "w6"}
    store = {"a": E({"provenance": p0}), "b": E({"provenance": dict(p0, host="w5")}), "c": E({})}
    cache = NS(get=lambda key: store.get(key))
    monkeypatch.setattr(OP, "job_key", lambda job, kp: job.name)
    pl = [(NS(name=n), "engine") for n in ("a", "b")]
    assert OP.entry_provenance_mixed(cache, pl, {}, strict=True) == []          # host differs only
    pl3 = pl + [(NS(name="c"), "engine")]
    assert OP.entry_provenance_mixed(cache, pl3, {}) == []                       # default: unrecorded skipped
    assert OP.entry_provenance_mixed(cache, pl3, {}, strict=True)               # must-FAIL: shard + unknown origin
    assert all(e.closed for e in store.values())
    store["b"] = E({"provenance": dict(p0, torch_threads=8)})
    assert OP.entry_provenance_mixed(cache, pl, {})


def test_writer_resumes_only_intact_files_of_the_same_header(tmp_path):
    todo, plan, kp, dirs, full = _shards(tmp_path)
    m = json.loads((dirs[0] / SH.MANIFEST).read_text(encoding="utf-8"))
    head = {k: m[k] for k in ("todo_sha", "run_id", "shard", "n_shards", "waves", "priority", "plan", "key_params",
                              "provenance")}
    w = SH.ShardWriter(dirs[0], head)
    assert all(w.done(s) for s in m["sequences"])
    f = dirs[0] / next(iter(m["sequences"].values()))["file"]
    f.write_bytes(b"truncated")
    w = SH.ShardWriter(dirs[0], head)
    assert sum(w.done(s) for s in m["sequences"]) == len(m["sequences"]) - 1
    w = SH.ShardWriter(dirs[0], dict(head, todo_sha="0" * 64))        # another todo: nothing is reused
    assert not any(w.done(s) for s in m["sequences"])
    # must-FAIL (review 2026-12-03): a rerun under another provenance (e.g. another --torch-threads) must not stamp
    # its provenance on logits computed under the old one
    _, _, _, dirs, _ = _shards(tmp_path / "p")
    m = json.loads((dirs[0] / SH.MANIFEST).read_text(encoding="utf-8"))
    head = {k: m[k] for k in ("todo_sha", "run_id", "shard", "n_shards", "waves", "priority", "plan", "key_params",
                              "provenance")}
    assert all(SH.ShardWriter(dirs[0], head).done(s) for s in m["sequences"])
    other = dict(head["provenance"], torch_threads=(head["provenance"]["torch_threads"] or 1) + 1)
    w = SH.ShardWriter(dirs[0], dict(head, provenance=other))
    assert not any(w.done(s) for s in m["sequences"])


def test_gs_mirror_and_fetch(tmp_path):
    bucket = tmp_path / "bucket"
    pre = "gs://YOUR_BUCKET/ergo-tpu/oracle-shards/r/"

    def up(local, url):
        assert url.startswith(pre), url
        p = bucket / url[len("gs://"):]
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(local, p)
        return True

    def down(url, local):
        p = bucket / url[len("gs://"):]
        if not p.exists():
            return False
        shutil.copy(p, local)
        return True
    seqs = [tuple(range(1, 6)), tuple(range(1, 4))]
    head = {"todo_sha": "t", "run_id": "r", "shard": 0, "n_shards": 1, "waves": 1, "priority": [],
            "plan": SH.make_plan(seqs, [{"g"}, {"g"}], 1), "key_params": {"a": 1}, "provenance": {}}
    w = SH.ShardWriter(tmp_path / "local" / "shard-0of1", head, remote=pre + "shard-0of1/", upload=up)
    for s in seqs:
        w.put(s, np.ones((len(s), 4), np.float32) * len(s), wave=0, source="computed")
    w.finish()
    assert w.errors == []
    d = SH.fetch_shard(pre + "shard-0of1", tmp_path / "merge", download=down)
    got = SH.load_shards([d], todo_digest="t", key_params={"a": 1}, plan=head["plan"])
    assert got["problems"] == [] and len(got["table"]) == 2
    with pytest.raises(FileNotFoundError):
        SH.fetch_shard(pre + "shard-9of9", tmp_path / "merge2", download=down)


def _fake_bucket(bucket: Path, pre: str, fail=lambda url: False):
    def up(local, url):
        assert url.startswith(pre), url
        if fail(url):
            return False
        p = bucket / url[len("gs://"):]
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(local, p)
        return True

    def down(url, local):
        p = bucket / url[len("gs://"):]
        if not p.exists():
            return False
        shutil.copy(p, local)
        return True
    return up, down


def test_rerun_repairs_a_failed_gs_upload(tmp_path):
    """Review 2026-12-03 HIGH: a logits upload that failed once must be re-pushed by the rerun (the runbook's fix
    for a failed shard); must-FAIL: without the re-push the rerun is 'ok' and the gs merge cannot download."""
    pre = "gs://YOUR_BUCKET/ergo-tpu/oracle-shards/r/"
    seqs = [tuple(range(1, 6)), tuple(range(1, 4))]
    head = {"todo_sha": "t", "run_id": "r", "shard": 0, "n_shards": 1, "waves": 1, "priority": [],
            "plan": SH.make_plan(seqs, [{"g"}, {"g"}], 1), "key_params": {"a": 1}, "provenance": {"x": 1}}
    up_bad, down = _fake_bucket(tmp_path / "bucket", pre, fail=lambda url: url.endswith(".npy"))
    d = tmp_path / "local" / "shard-0of1"
    w = SH.ShardWriter(d, head, remote=pre + "shard-0of1/", upload=up_bad)
    for s in seqs:
        w.put(s, np.ones((len(s), 4), np.float32) * len(s), wave=0, source="computed")
    w.finish()
    assert len(w.errors) == 2                                    # both logits uploads failed, also after finish()
    with pytest.raises(FileNotFoundError):
        SH.fetch_shard(pre + "shard-0of1", tmp_path / "m0", download=down)
    # rerun (same command, the network is back): nothing recomputed, the two files re-pushed, errors resolved
    up_ok, _ = _fake_bucket(tmp_path / "bucket", pre)
    w2 = SH.ShardWriter(d, head, remote=pre + "shard-0of1/", upload=up_ok)
    assert all(w2.done(SH.ids_sha(s)) for s in seqs) and w2.errors == []
    SH.fetch_shard(pre + "shard-0of1", tmp_path / "m05", download=down)        # repaired at resume, before any work
    w2.finish()
    got = SH.load_shards([SH.fetch_shard(pre + "shard-0of1", tmp_path / "m1", download=down)], todo_digest="t",
                         key_params={"a": 1}, plan=head["plan"], mmap=False)
    assert got["problems"] == [] and len(got["table"]) == 2
    # a transient failure is repaired by finish() in the same run
    flaky = {"n": 0}

    def once(url):              # the first logits upload fails, every other one succeeds
        flaky["n"] += url.endswith(".npy")
        return url.endswith(".npy") and flaky["n"] == 1
    up_flaky, _ = _fake_bucket(tmp_path / "bucket2", pre, fail=once)
    w3 = SH.ShardWriter(tmp_path / "l3" / "shard-0of1", head, remote=pre + "shard-0of1/", upload=up_flaky)
    for s in seqs:
        w3.put(s, np.ones((len(s), 4), np.float32), wave=0, source="computed")
    w3.finish()
    assert w3.errors == [] and [x["file"].endswith(".npy") for x in w3.push_log if not x["ok"]] == [True]
    m = json.loads((tmp_path / "l3" / "shard-0of1" / SH.MANIFEST).read_text(encoding="utf-8"))
    assert all(e["pushed"] == pre + "shard-0of1/" + e["file"] for e in m["sequences"].values())
    # another --shard-upload prefix on the rerun: everything is pushed there too
    pre2 = "gs://YOUR_BUCKET/ergo-tpu/oracle-shards/r2/"
    up2, down2 = _fake_bucket(tmp_path / "bucket3", pre2)
    w4 = SH.ShardWriter(d, head, remote=pre2 + "shard-0of1/", upload=up2)
    w4.finish()
    assert SH.load_shards([SH.fetch_shard(pre2 + "shard-0of1", tmp_path / "m4", download=down2)], todo_digest="t",
                          key_params={"a": 1}, plan=head["plan"], mmap=False)["problems"] == []


# ------------------------------------------------------------------------------------------------ CLI (fast)
def test_usage_and_preflight_guards(tmp_path):
    base = ["--out", str(tmp_path / "o.json")]
    for argv in (["--prompts", "p.json", "--shard", "4/4"], ["--prompts", "p.json", "--priority", "decode_parity"],
                 ["--todo", "t.json", "--waves", "2"], ["--todo", "t.json", "--partial"],
                 ["--prompts", "p.json", "--merge-shards", "a,b"],
                 ["--todo", "t.json", "--shard", "0/2", "--merge-shards", "a"],
                 ["--todo", "t.json", "--merge-shards", "a", "--priority", "decode_parity"],
                 ["--todo", "t.json", "--merge-shards", "a", "--waves", "2", "--priority", "x"],
                 ["--todo", "t.json", "--merge-only"], ["--prompts", "p.json", "--merge-only", "--shard", "0/2"]):
        assert OP.main(argv + base) == OP.EXIT_USAGE, argv
    a = OP.build_parser().parse_args(["--todo", "t.json", "--out", "o", "--shard", "0/2",
                                      "--shard-upload", "gs://elsewhere/x/"] + _hygiene(tmp_path))
    assert any("--shard-upload" in r for r in OP.preflight(a))
    a = OP.build_parser().parse_args(["--todo", "t.json", "--out", "o", "--merge-shards", "gs://other-bucket/s0"]
                                     + _hygiene(tmp_path))
    assert any("--merge-shards" in r for r in OP.preflight(a))
    a = OP.build_parser().parse_args(["--prompts", "p.json", "--out", "o", "--shard", "0/2"] + _hygiene(tmp_path))
    assert any("without --upload" in r for r in OP.preflight(a))
    a = OP.build_parser().parse_args(["--prompts", "p.json", "--out", "o", "--shard", "0/2", "--allow-local-shard"]
                                     + _hygiene(tmp_path))
    assert not any("without --upload" in r for r in OP.preflight(a))
    # defaults = the single-host behaviour
    d = OP.build_parser().parse_args(["--todo", "t.json", "--out", "o"])
    assert (d.shard, d.merge_shards, d.priority, d.waves, d.torch_threads, d.partial, d.merge_only) == \
        ("", [], [], 1, 0, False, False)


# ------------------------------------------------------------------------------------------------ B6 precompute (TINY)
def _fake_cache_gcs(remote: Path):
    def path(url):
        assert url.startswith(C.GCS_CACHE), url
        return remote / url.rsplit("/", 1)[1]

    def upload(local, url):
        remote.mkdir(parents=True, exist_ok=True)
        shutil.copy(local, path(url))
        return True

    def fetch(url, local):
        if not path(url).exists():
            return False
        shutil.copy(path(url), local)
        return True
    return dict(upload=upload, fetch=fetch, exists=lambda url: path(url).exists())


def _entry_arrays(p: Path) -> dict:
    with np.load(p) as z:
        return {k: np.array(z[k]) for k in z.files if k != "meta"}


def test_b6_precompute_sharded_equals_unsharded_bitwise(tiny_dir, prompt, tmp_path):
    spec = {"prefill_prompts": [prompt, prompt[:20]], "layer_prompts": [prompt], "decode_prompts": [prompt[:20]]}
    pj = tmp_path / "prompts.json"
    pj.write_text(json.dumps(spec), encoding="utf-8")
    common = ["--prompts", str(pj), "--pert-prompts", "24", "--ckpt", str(tiny_dir), "--threads", "2",
              "--upload", C.GCS_CACHE] + _hygiene(tmp_path)
    # unsharded reference run
    ref = C.OracleCache(tmp_path / "ref", C.GCS_CACHE, **_fake_cache_gcs(tmp_path / "gcs-ref"))
    assert OP.main(common + ["--cache-dir", str(tmp_path / "ref"), "--out", str(tmp_path / "ref.json")],
                   cache=ref) == 0
    r = json.loads((tmp_path / "ref.json").read_text(encoding="utf-8"))
    # two shards on "two hosts" (own local dirs, one shared bucket)
    fake = _fake_cache_gcs(tmp_path / "gcs-sh")
    jobs = []
    for i in range(2):
        c = C.OracleCache(tmp_path / f"h{i}", C.GCS_CACHE, **fake)
        out = tmp_path / f"s{i}.json"
        assert OP.main(common + ["--cache-dir", str(tmp_path / f"h{i}"), "--out", str(out), "--shard", f"{i}/2"],
                       cache=c) == 0
        s = json.loads(out.read_text(encoding="utf-8"))
        assert s["ok"] and s["floors"] is None and s["shard"]["missing"] == []
        jobs.append(set(s["shard"]["jobs"]))
    assert jobs[0] and jobs[1] and not jobs[0] & jobs[1]
    assert jobs[0] | jobs[1] == {p["job"] for p in r["planned"]}
    # merge = --merge-only on a third host: no oracle math, the floors are the same numbers
    m = C.OracleCache(tmp_path / "merge", C.GCS_CACHE, **fake)
    assert OP.main(common + ["--cache-dir", str(tmp_path / "merge"), "--out", str(tmp_path / "m.json"),
                             "--merge-only"], cache=m) == 0
    mr = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
    assert mr["computed"] == [] and mr["skipped_existing"] == len(r["planned"])
    assert json.dumps(mr["floors"], sort_keys=True) == json.dumps(r["floors"], sort_keys=True)
    # same keys (file names) and bitwise the same arrays in every entry
    names = sorted(p.name for p in (tmp_path / "gcs-ref").glob("*.npz"))
    assert names == sorted(p.name for p in (tmp_path / "gcs-sh").glob("*.npz")) and names
    for nm in names:
        a, b = _entry_arrays(tmp_path / "gcs-ref" / nm), _entry_arrays(tmp_path / "gcs-sh" / nm)
        assert sorted(a) == sorted(b)
        for k in a:
            assert a[k].dtype == b[k].dtype and a[k].tobytes() == b[k].tobytes(), (nm, k)


def test_b6_precompute_merge_only_refuses_missing_and_mixed_provenance(tiny_dir, prompt, tmp_path, monkeypatch):
    """Review 2026-12-03 MEDIUM, must-FAIL each: (1) --merge-only while a shard has not run refuses and computes
    nothing (the plain command would quietly compute the rest on the merge host); (2) one shard on a host with
    another torch thread count -> refused on provenance; (3) a shard whose upload failed is not ok (exit 1)."""
    spec = {"prefill_prompts": [prompt, prompt[:20]], "layer_prompts": [], "decode_prompts": []}
    pj = tmp_path / "prompts.json"
    pj.write_text(json.dumps(spec), encoding="utf-8")
    common = ["--prompts", str(pj), "--modes", "engine", "--mxfp8", "on", "--pert-prompts", "", "--ckpt",
              str(tiny_dir), "--threads", "2", "--upload", C.GCS_CACHE] + _hygiene(tmp_path)
    fake = _fake_cache_gcs(tmp_path / "gcs")

    def shard(i, cache_dir, **over):
        c = C.OracleCache(tmp_path / cache_dir, C.GCS_CACHE, **dict(fake, **over))
        rc = OP.main(common + ["--cache-dir", str(tmp_path / cache_dir), "--out", str(tmp_path / f"{cache_dir}.json"),
                               "--shard", f"{i}/2"], cache=c)
        return rc, json.loads((tmp_path / f"{cache_dir}.json").read_text(encoding="utf-8"))

    def merge(tag):
        m = C.OracleCache(tmp_path / tag, C.GCS_CACHE, **fake)
        rc = OP.main(common + ["--cache-dir", str(tmp_path / tag), "--out", str(tmp_path / f"{tag}.json"),
                               "--merge-only"], cache=m)
        return rc, json.loads((tmp_path / f"{tag}.json").read_text(encoding="utf-8"))
    assert shard(0, "h0")[0] == 0
    rc, mr = merge("m1")                                    # shard 1 never ran
    assert rc == OP.EXIT_FAIL and mr["computed"] == [] and mr["floors"] is None and len(mr["missing"]) == 1
    assert any("missing" in x for x in mr["refused"])
    # (3) shard 1 with a failing upload: not ok, and its entry is not in the bucket
    rc, sr = shard(1, "h1bad", upload=lambda local, url: False)
    assert rc == OP.EXIT_FAIL and sr["ok"] is False and sr["cache_errors"]
    assert merge("m2")[0] == OP.EXIT_FAIL
    # (2) shard 1 on a host with other provenance
    real = SH.provenance
    monkeypatch.setattr(SH, "provenance", lambda **kw: dict(real(**kw), torch_threads=999))
    assert shard(1, "h1")[0] == 0
    monkeypatch.setattr(SH, "provenance", real)
    rc, mr = merge("m3")
    assert rc == OP.EXIT_FAIL and mr["computed"] == [] and any("torch_threads" in x for x in mr["provenance_mixed"])


# ------------------------------------------------------------------------------------------------ L3/L4 seal (TINY, slow)
from tests.integration.test_gates import stack  # noqa: E402,F401  (module-scoped TINY engine fixture)


def _gate(name):
    from ergo_tpu.runtime.worker import load_gate
    return load_gate(name)


def _with_gate(ctx, **g):
    return dict(ctx, run=dict(ctx["run"], gate=dict(ctx["run"]["gate"], **g)))


def _canon(results: dict) -> str:
    return json.dumps({g: {k: v for k, v in r.items() if k not in ("own_oracle_s",)} for g, r in results.items()},
                      sort_keys=True, default=str)


@pytest.fixture(scope="module")
def seal_case(stack, tmp_path_factory):
    """One todo holding BOTH deferred gates (L3 prefill_parity + L4 decode_parity) and the unsharded seal of it."""
    ctx, ckpt = stack
    d = tmp_path_factory.mktemp("seal")
    todo = d / "run" / "oracle_todo.json"
    for gate in ("prefill_parity", "decode_parity"):
        res = _gate(gate).run_gate(_with_gate(ctx, oracle="defer", oracle_todo=str(todo)))
        assert res["status"] == "INVALID"
        (todo.parent / f"gate-{gate}.rank0.json").write_text(json.dumps(res, default=str), encoding="utf-8")
    t = json.loads(todo.read_text(encoding="utf-8"))
    assert {it["gate"] for it in t["items"]} == {"prefill_parity", "decode_parity"}
    out = d / "unsharded.json"
    rc = OP.main(["--todo", str(todo), "--ckpt", str(ckpt), "--cache-dir", str(d / "cache-u"), "--out", str(out),
                  "--threads", "2"] + _hygiene(d))
    v = json.loads(out.read_text(encoding="utf-8"))
    assert rc == 0 and v["ok"], v.get("status")
    seqs, _ = OP.todo_sequences(t)
    cu = C.OracleCache(d / "cache-u")
    ref = {}
    for s in seqs:          # TINY entries hold the full f32 logits the checker used
        e = cu.get(C.OracleKey.make(ids=list(s), **t["key_params"]))
        ref[SH.ids_sha(s)] = np.array(e["logits"])
    return dict(ctx=ctx, ckpt=ckpt, todo=todo, t=t, verdict=v, ref=ref, seqs=seqs)


def _run_shards(case, tmp, n, extra=(), **inject):
    outs = []
    for i in range(n):
        out = tmp / f"shard{i}.json"
        rc = OP.main(["--todo", str(case["todo"]), "--ckpt", str(case["ckpt"]), "--cache-dir", str(tmp / f"c{i}"),
                      "--shard-out", str(tmp / "so"), "--shard", f"{i}/{n}", "--out", str(out), "--threads", "2",
                      *extra] + _hygiene(tmp), **inject)
        rep = json.loads(out.read_text(encoding="utf-8"))
        assert rc == 0 and rep["ok"], rep
        outs.append(rep)
    return outs


def _merge(case, tmp, dirs, extra=(), **inject):
    out = tmp / "merged.json"
    rc = OP.main(["--todo", str(case["todo"]), "--merge-shards", ",".join(str(x) for x in dirs), "--out", str(out),
                  "--shard-out", str(tmp / "so"), *extra] + _hygiene(tmp), **inject)
    return rc, json.loads(out.read_text(encoding="utf-8"))


@pytest.mark.slow
def test_seal_sharded_equals_unsharded_bitwise(seal_case, tmp_path):
    reps = _run_shards(seal_case, tmp_path, 3)
    assert len(seal_case["seqs"]) >= 3 and all(r["shard"]["sequences"] > 0 for r in reps)
    assert sum(r["shard"]["sequences"] for r in reps) == len(seal_case["seqs"])
    dirs = [r["shard"]["dir"] for r in reps]
    got = SH.load_shards(dirs, todo_digest=SH.todo_sha(seal_case["t"]), key_params=seal_case["t"]["key_params"],
                         plan=None)
    assert got["problems"] == [] and SH.tables_bitwise_equal(got["table"], seal_case["ref"]) == []
    del got                                     # memory-mapped: release before the files are edited below
    rc, m = _merge(seal_case, tmp_path, dirs)
    assert rc == 0 and m["ok"] and len(m["merged_from"]) == 3
    assert m["status"] == seal_case["verdict"]["status"]
    assert _canon(m["results"]) == _canon(seal_case["verdict"]["results"])
    # the shards wrote the same cache entries (same keys) the unsharded seal wrote
    names = sorted(p.name for i in range(3) for p in (tmp_path / f"c{i}").glob("*.npz"))
    assert names == sorted(p.name for p in (Path(seal_case["todo"]).parents[1] / "cache-u").glob("*.npz"))
    # rerun of a finished shard: resumed, nothing computed
    again = _run_shards(seal_case, tmp_path, 3)
    assert all(r["shard"]["resumed"] == r["shard"]["sequences"] and r["shard"]["waves"] == [] for r in again)
    # must-FAIL: a shard missing -> refused; --partial seals only the covered gates
    rc, m = _merge(seal_case, tmp_path, dirs[:2])
    assert rc == 1 and any("not given" in p for p in m["refused"])
    rc, m = _merge(seal_case, tmp_path, dirs[:2], ["--partial"])
    assert rc == 1 and m["partial"] and m["pending"]
    for g in m.get("results") or {}:
        assert _canon({g: m["results"][g]}) == _canon({g: seal_case["verdict"]["results"][g]})
    # must-FAIL: a 1-ulp edit with a forged manifest sha passes the integrity checks but not the bitwise check
    d1 = Path(dirs[1])
    man = json.loads((d1 / SH.MANIFEST).read_text(encoding="utf-8"))
    sha, e = next(iter(man["sequences"].items()))
    a = np.load(d1 / e["file"])
    a.flat[0] = np.nextafter(a.flat[0], np.float32(np.inf))
    np.save(d1 / e["file"], a)
    rc, m = _merge(seal_case, tmp_path, dirs)
    assert rc == 1 and any("sha256" in p for p in m["refused"])
    man["sequences"][sha]["sha256"] = SH.file_sha256(d1 / e["file"])
    (d1 / SH.MANIFEST).write_text(json.dumps(man), encoding="utf-8")
    got = SH.load_shards(dirs, todo_digest=SH.todo_sha(seal_case["t"]), key_params=seal_case["t"]["key_params"],
                         plan=None)
    assert got["problems"] == [] and SH.tables_bitwise_equal(got["table"], seal_case["ref"])


@pytest.mark.slow
def test_seal_shards_with_waves_and_gs_mirror_equal_unsharded(seal_case, tmp_path):
    bucket = tmp_path / "bucket"
    pre = "gs://YOUR_BUCKET/ergo-tpu/oracle-shards/t/"

    def up(local, url):
        assert url.startswith(pre), url
        p = bucket / url[len("gs://"):]
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(local, p)
        return True

    def down(url, local):
        p = bucket / url[len("gs://"):]
        if not p.exists():
            return False
        shutil.copy(p, local)
        return True
    reps = _run_shards(seal_case, tmp_path, 2, ["--waves", "2", "--priority", "decode_parity", "--shard-upload", pre],
                       shard_upload=up)
    assert {w["wave"] for r in reps for w in r["shard"]["waves"]} == {0, 1}
    man = [json.loads((Path(r["shard"]["dir"]) / SH.MANIFEST).read_text(encoding="utf-8")) for r in reps]
    assert all(m["complete"] and m["waves"] == 2 for m in man)
    rc, m = _merge(seal_case, tmp_path, [pre + "shard-0of2", pre + "shard-1of2"], shard_download=down)
    assert rc == 0 and m["ok"] and _canon(m["results"]) == _canon(seal_case["verdict"]["results"])


@pytest.mark.slow
def test_unsharded_fast_path_wave0_verdict_then_full(seal_case, tmp_path):
    out = tmp_path / "v.json"
    rc = OP.main(["--todo", str(seal_case["todo"]), "--ckpt", str(seal_case["ckpt"]), "--cache-dir",
                  str(tmp_path / "c"), "--out", str(out), "--threads", "2", "--waves", "2", "--priority",
                  "decode_parity"] + _hygiene(tmp_path))
    v = json.loads(out.read_text(encoding="utf-8"))
    assert rc == 0 and [w["wave"] for w in v["waves"]] == [0, 1]
    assert _canon(v["results"]) == _canon(seal_case["verdict"]["results"])
    early = json.loads(out.with_suffix(".wave0.json").read_text(encoding="utf-8"))
    assert early["partial"] and "decode_parity" in early["results"] and early["pending"] == ["prefill_parity"]
    assert _canon({"decode_parity": early["results"]["decode_parity"]}) == \
        _canon({"decode_parity": seal_case["verdict"]["results"]["decode_parity"]})


def _shard_table(case, reps) -> dict:
    got = SH.load_shards([r["shard"]["dir"] for r in reps], todo_digest=SH.todo_sha(case["t"]),
                         key_params=case["t"]["key_params"], plan=None, mmap=False)
    assert got["problems"] == [], got["problems"]
    return got["table"]


@pytest.mark.slow
def test_seal_shard_cache_hit_copies_are_the_logits(seal_case, tmp_path):
    """Review 2026-12-03 MEDIUM: the cache-hit copy path of a shard (entries with full logits) feeds the merged
    verdict; must-FAIL: a copy that writes anything but the entry's logits breaks the bitwise check."""
    src = Path(seal_case["todo"]).parents[1] / "cache-u"
    for i in range(2):
        shutil.copytree(src, tmp_path / f"c{i}")
    reps = _run_shards(seal_case, tmp_path, 2)
    assert all(r["shard"]["waves"] == [] for r in reps)               # nothing computed: every sequence a cache hit
    man = [json.loads((Path(r["shard"]["dir"]) / SH.MANIFEST).read_text(encoding="utf-8")) for r in reps]
    assert {e["source"] for m in man for e in m["sequences"].values()} == {"cache"}
    assert SH.tables_bitwise_equal(_shard_table(seal_case, reps), seal_case["ref"]) == []
    rc, m = _merge(seal_case, tmp_path, [r["shard"]["dir"] for r in reps])
    assert rc == 0 and _canon(m["results"]) == _canon(seal_case["verdict"]["results"])


@pytest.mark.slow
def test_seal_shard_killed_in_the_head_phase_resumes_its_layer_checkpoint(seal_case, tmp_path, monkeypatch, capsys):
    """Review 2026-12-03 MEDIUM: a shard killed after the first sequence of a pass finished must resume the pass
    from its layer checkpoint (job names by ids_sha), not start the pass over; must-FAIL: index-named jobs shift
    when `need` shrinks and the checkpoint is discarded ("does not match this run")."""
    real = SH.ShardWriter.put
    calls = {"n": 0}

    class Killed(RuntimeError):
        pass

    def put_then_die(self, ids, logits, **kw):
        calls["n"] += 1
        if kw.get("source") == "computed" and calls["n"] == 2:
            raise Killed("RAM watchdog stand-in")
        return real(self, ids, logits, **kw)
    monkeypatch.setattr(SH.ShardWriter, "put", put_then_die)
    with pytest.raises(Killed):
        _run_shards(seal_case, tmp_path, 1)
    monkeypatch.setattr(SH.ShardWriter, "put", real)
    capsys.readouterr()
    reps = _run_shards(seal_case, tmp_path, 1)
    out = capsys.readouterr().out
    assert reps[0]["shard"]["resumed"] == 1
    assert "resuming after layer" in out and "does not match this run" not in out, out[-2000:]
    assert SH.tables_bitwise_equal(_shard_table(seal_case, reps), seal_case["ref"]) == []


@pytest.mark.slow
def test_seal_shard_not_ok_when_a_sequence_is_missing(seal_case, tmp_path, monkeypatch):
    """Must-FAIL of the shard's ok: a pass that delivers no logits leaves sequences missing -> exit 1."""
    monkeypatch.setattr(OP, "_check_pass", lambda *a, **k: None)
    out = tmp_path / "s.json"
    rc = OP.main(["--todo", str(seal_case["todo"]), "--ckpt", str(seal_case["ckpt"]),
                  "--cache-dir", str(tmp_path / "c"), "--shard-out", str(tmp_path / "so"), "--shard", "0/1", "--out", str(out)] + _hygiene(tmp_path))
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rc == OP.EXIT_FAIL and rep["ok"] is False and len(rep["shard"]["missing"]) == len(seal_case["seqs"])
    assert rep["errors"] == []


@pytest.mark.slow
def test_unsharded_priority_orders_the_jobs(seal_case, tmp_path, monkeypatch):
    """Must-FAIL of --priority on the unsharded path: the priority gate's sequences are the first jobs."""
    order = []

    def fake_pass(a, oracle, kp, cache, need, ck, on_logits, **kw):
        order.extend(need)
        for s in need:
            on_logits(s, seal_case["ref"][SH.ids_sha(s)])
    monkeypatch.setattr(OP, "_check_pass", fake_pass)
    _, sg = OP.todo_sequences(seal_case["t"])
    dec = [s for s, g in zip(seal_case["seqs"], sg) if "decode_parity" in g]
    assert dec and len(dec) < len(seal_case["seqs"])
    out = tmp_path / "v.json"
    rc = OP.main(["--todo", str(seal_case["todo"]), "--ckpt", str(seal_case["ckpt"]), "--cache-dir", "",
                  "--out", str(out), "--priority", "decode_parity"] + _hygiene(tmp_path))
    assert rc == 0 and set(order[:len(dec)]) == set(dec)
    assert _canon(json.loads(out.read_text(encoding="utf-8"))["results"]) == _canon(seal_case["verdict"]["results"])
    order.clear()
    rc = OP.main(["--todo", str(seal_case["todo"]), "--ckpt", str(seal_case["ckpt"]), "--cache-dir", "",
                  "--out", str(out)] + _hygiene(tmp_path))
    assert rc == 0 and order == list(seal_case["seqs"])          # default: todo order, unchanged
