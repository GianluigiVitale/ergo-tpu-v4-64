"""B4 / B4b / B6 (PLAN §2): oracle result cache (key, entry format, local + fake-GCS store), the gates' oracle access
(cache hit == inline bitwise, miss = INVALID, no inline rank-0 oracle on the real model unless asked, defer + check
== inline verdict), the independent float64 reference, and scripts/oracle_precompute.py (host hygiene, RAM guard,
resume, floors, GATES.md writer). CPU only; no ssh / gcloud / GCS (uploader, downloader, /proc trees are fakes)."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ergo_tpu.reference import cache as C
from ergo_tpu.reference import fp64
from ergo_tpu.reference.stream import LocalStateSource, StreamOracle
from ergo_tpu.runtime import gates as G

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.filterwarnings("ignore:Mismatch dtype between input and weight")


def _script():
    spec = importlib.util.spec_from_file_location("oracle_precompute", ROOT / "scripts" / "oracle_precompute.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OP = _script()


@pytest.fixture(autouse=True)
def _cpu_platform(monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")          # the B6 script refuses anything else


def _kp(**kw):
    base = dict(index_sha="i" * 64, mode="engine", mxfp8_act=True, shared_layout="in_out", round_route_bf16=False,
                code_sha="c" * 64)
    base.update(kw)
    return base


# ------------------------------------------------------------------------------------------------ key
def test_key_depends_on_every_field_and_is_normalized():
    ids = [5, 6, 7]
    k0 = C.OracleKey.make(ids=ids, **_kp())
    assert k0.digest == C.OracleKey.make(ids=list(ids), **_kp()).digest and k0.filename == k0.digest + ".npz"
    variants = [dict(ids=[5, 6, 8]), dict(index_sha="j" * 64), dict(mode="fp32"), dict(mxfp8_act=False),
                dict(shared_layout="out_in"), dict(round_route_bf16=True), dict(code_sha="d" * 64),
                dict(perturb_seed=1)]
    digests = {k0.digest}
    for v in variants:
        kw = _kp(**{k: x for k, x in v.items() if k != "ids"})
        digests.add(C.OracleKey.make(ids=v.get("ids", ids), **kw).digest)
    assert len(digests) == len(variants) + 1
    # MXFP8 / route rounding exist only in mode engine; a perturbation carries its version
    a = C.OracleKey.make(ids=ids, **_kp(mode="sglang", mxfp8_act=True, round_route_bf16=True))
    b = C.OracleKey.make(ids=ids, **_kp(mode="sglang", mxfp8_act=False))
    assert a == b and not a.mxfp8_act
    from ergo_tpu.reference.stream import PERTURB_VERSION
    assert C.OracleKey.make(ids=ids, perturb_seed=3, **_kp()).perturb_version == PERTURB_VERSION
    with pytest.raises(ValueError):
        C.OracleKey.make(ids=ids, **_kp(shared_layout="sideways"))


def test_code_sha_covers_the_oracle_math_and_ignores_line_endings(tmp_path):
    for nl, d in ((b"\n", tmp_path / "lf"), (b"\r\n", tmp_path / "crlf")):
        for rel in C.ORACLE_CODE_FILES:
            p = d / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x = 1" + nl + b"y = 2" + nl)
    assert C.oracle_code_sha(tmp_path / "lf") == C.oracle_code_sha(tmp_path / "crlf")
    (tmp_path / "lf" / "numerics.py").write_bytes(b"x = 1\ny = 3\n")
    assert C.oracle_code_sha(tmp_path / "lf") != C.oracle_code_sha(tmp_path / "crlf")
    assert len(C.oracle_code_sha()) == 64        # the real tree


def test_index_sha_same_for_dir_and_byte_source(tiny_dir):
    from ergo_tpu.loader.source import LocalFileSource
    assert C.index_sha(tiny_dir) == C.index_sha(LocalFileSource(tiny_dir))


# ------------------------------------------------------------------------------------------------ entry
def _logits(t=12, v=300, seed=0, scale=4.0):
    return (np.random.default_rng(seed).standard_normal((t, v)) * scale).astype(np.float32)


def test_log_softmax_and_topk_are_the_gate_formulas_bitwise():
    lg = _logits()
    assert np.array_equal(C.log_softmax(lg), G.log_softmax(lg))
    ids = list(range(12))
    rows = G.rows_from_logprobs(G.log_softmax(lg), ids, 20)
    ti, tl = C.topk_rows(G.log_softmax(lg)[:11], 20)
    assert np.array_equal(ti, rows["topk_ids"]) and np.array_equal(tl, rows["topk_logprob"])


@pytest.mark.parametrize("full", [True, False])
def test_entry_rows_equal_inline_rows(tmp_path, full):
    lg = _logits()
    ids = [int(x) for x in np.random.default_rng(1).integers(12, 300, 12)]
    key = C.OracleKey.make(ids=ids, **_kp())
    items = C.build_entry(key, ids, lg, k=20, special_ids=[0, 1, 7, 8, 9, 999],
                          full_rows_max_bytes=(1 << 30) if full else 0, row_chunk=5)
    p = C.write_npz(tmp_path / key.filename, items)
    e = C.Entry(p)
    assert e.meta["key"] == key.as_dict() and e.meta["full_rows"] is full and ("logits" in e) is full
    assert list(e["special_ids"]) == [0, 1, 7, 8, 9]
    want = G.rows_from_logprobs(G.log_softmax(lg), ids, 20)
    got = G.rows_from_entry(e, ids, 20)
    if not full:
        want.pop("lsm")
    assert set(got) == set(want)
    for k in want:
        assert np.array_equal(got[k], want[k]), k
    lsm = G.log_softmax(lg)
    assert np.array_equal(e["special_logprob"], lsm[:, [0, 1, 7, 8, 9]])
    assert np.array_equal(e["top2_gap"], np.sort(lsm, -1)[:, -1] - np.sort(lsm, -1)[:, -2])
    assert e["argmax"].shape == (12,) and e["target_logprob"].shape == (11,)


def test_entry_taps_roundtrip_and_bf16_compaction(tmp_path):
    import ml_dtypes
    rng = np.random.default_rng(0)
    h = [rng.standard_normal((5, 8)).astype(np.float32) for _ in range(4)]
    xf = [rng.standard_normal((5, 8)).astype(ml_dtypes.bfloat16).astype(np.float32) for _ in range(3)]
    taps = {i: {"h_in": h[i], "h_out": h[i + 1], "xf": xf[i]} for i in range(3)}
    taps[2]["idx"] = np.arange(10).reshape(5, 2)
    key = C.OracleKey.make(ids=[1, 2, 3, 4, 5], **_kp())
    p = C.write_npz(tmp_path / "e.npz", C.build_entry(key, [1, 2, 3, 4, 5], _logits(5, 40), taps=taps,
                                                       router_margin=np.ones((3, 5))))
    e = C.Entry(p)
    with np.load(p) as z:
        assert "tap_xf_L0__bf16" in z.files and "tap_h_out_L0" in z.files       # exact bf16 compacted, f32 kept
    got = e.taps([0, 2])
    assert np.array_equal(got[0]["h_in"], h[0]) and np.array_equal(got[2]["h_in"], h[2])
    assert np.array_equal(got[2]["xf"], xf[2]) and np.array_equal(got[2]["idx"], taps[2]["idx"])
    assert "idx" not in got[0] and e.taps([0, 3]) is None and e.taps([]) is None
    assert e["router_margin"].dtype == np.float32


# ------------------------------------------------------------------------------------------------ store
def _fake_gcs(remote: Path):
    calls = []

    def path(url):
        assert url.startswith("gs://YOUR_BUCKET/ergo-tpu/oracle-cache/"), url
        return remote / url.rsplit("/", 1)[1]

    def upload(local, url):
        calls.append(("up", url))
        remote.mkdir(parents=True, exist_ok=True)
        shutil.copy(local, path(url))
        return True

    def fetch(url, local):
        calls.append(("get", url))
        if not path(url).exists():
            return False
        shutil.copy(path(url), local)
        return True

    def exists(url):
        calls.append(("ls", url))
        return path(url).exists()
    return dict(upload=upload, fetch=fetch, exists=exists), calls


def test_cache_uploads_on_put_and_reader_fetches_by_key(tmp_path):
    fake, calls = _fake_gcs(tmp_path / "gcs")
    url = C.GCS_CACHE
    ids = [3, 4, 5, 6]
    key = C.OracleKey.make(ids=ids, **_kp())
    w = C.OracleCache(tmp_path / "w6", url, **fake)
    w.put(key, C.build_entry(key, ids, _logits(4, 50)))
    assert calls == [("up", url + key.filename)] and w.uploads[0]["ok"] and w.uploads[0]["bytes"] > 0
    r = C.OracleCache(tmp_path / "w0", url, **fake)
    assert r.has(key)
    e = C.GateStore(r, _kp()).entry(ids)
    assert e is not None and (tmp_path / "w0" / key.filename).exists()
    assert C.GateStore(r, _kp()).entry([3, 4, 5, 7]) is None                    # absent remotely: a miss
    # a file under another key's name (or a corrupt file) is a miss, never served
    other = C.OracleKey.make(ids=[9, 9], **_kp())
    shutil.copy(tmp_path / "w0" / key.filename, tmp_path / "w0" / other.filename)
    assert r.get(other) is None and "stored key" in r.errors[-1]
    bad = C.OracleKey.make(ids=[8], **_kp())
    (tmp_path / "w0" / bad.filename).write_bytes(b"not a zip")
    assert r.get(bad) is None and "unreadable" in r.errors[-1]
    # a failed upload is recorded (and the B6 report is then not ok)
    w2 = C.OracleCache(tmp_path / "w6b", url, upload=lambda a, b: False, fetch=fake["fetch"], exists=fake["exists"])
    w2.put(key, C.build_entry(key, ids, _logits(4, 50)))
    assert w2.uploads[0]["ok"] is False and w2.errors


def test_open_cache_local_and_gs(tmp_path):
    assert C.open_cache(str(tmp_path)).remote is None
    c = C.open_cache("gs://YOUR_BUCKET/ergo-tpu/oracle-cache", local_dir=str(tmp_path / "x"))
    assert c.remote == C.GCS_CACHE and c.local == tmp_path / "x"


# ---------------------------------------------------------------------------------------- gates: greedy from top-k
def _greedy_ctx(v):
    from ergo_tpu.config import CTRL
    sp = sorted(i for i in CTRL.values() if i < v and i != CTRL["ctrl2"])
    return G.todo_ctx({"vocab_size": v, "special_ids": sp, "gate_spec": {}, "contract_sha": None}), sp


@pytest.mark.parametrize("thinking", [False, True])
def test_greedy_check_from_topk_equals_the_full_row_check(tmp_path, thinking):
    from ergo_tpu.config import CTRL
    v, n_gen = 300, 14
    ctx, sp = _greedy_ctx(v)
    rng = np.random.default_rng(5)
    prompt = [int(x) for x in rng.integers(12, v, 6)] + ([CTRL["ctrl1"]] if thinking else [])
    lg = _logits(len(prompt) + n_gen - 1, v, seed=7)
    lg[len(prompt) - 1 + 3, CTRL["ctrl2"]] = 50.0            # thinking ends at step 3 when ctrl2 is emitted
    gen = []
    for k in range(n_gen):
        r = len(prompt) - 1 + k
        row = np.argsort(-lg[r], kind="stable")
        masked = set()
        if thinking and CTRL["ctrl2"] not in gen:
            masked = set(sp) | ({CTRL["ctrl2"]} if not gen else set())
        cands = [int(i) for i in row if int(i) not in masked]
        pick = {0: cands[0], 1: cands[1], 2: cands[40]}[k % 3]   # argmax, a runner-up, a clear mismatch
        if thinking and k == 3:
            pick = CTRL["ctrl2"]
        gen.append(pick)
    ids = prompt + gen[:-1]
    want = G.oracle_greedy_check(ctx, G._FixedLogits({tuple(ids): lg}), prompt, gen)
    key = C.OracleKey.make(ids=ids, **_kp())
    sp_all = OP.special_ids_for({"vocab_size": v})
    e = C.Entry(C.write_npz(tmp_path / "g.npz", C.build_entry(key, ids, lg, k=60, special_ids=sp_all,
                                                               full_rows_max_bytes=0)))
    got = G.greedy_check_from_topk(ctx, e, prompt, gen)
    assert got is not None
    for k in ("n", "agree", "excused", "n_bad", "ok"):
        assert got[k] == want[k], (k, got[k], want[k])
    assert got["control"]["bad"] == want["control"]["bad"] and got["control"]["ok"] == want["control"]["ok"]
    assert [m["k"] for m in got["mismatches"]] == [m["k"] for m in want["mismatches"]]
    assert want["n_bad"] > 0 and want["agree"] > 0


def test_greedy_check_from_topk_refuses_to_guess(tmp_path):
    v = 300
    ctx, _ = _greedy_ctx(v)
    prompt, gen = [20, 21, 22], [100, 290, 291]
    ids = prompt + gen[:-1]
    flat = np.zeros((len(ids), v), np.float32)                # a flat row: top-k cannot place token 290
    key = C.OracleKey.make(ids=ids, **_kp())
    sp_all = OP.special_ids_for({"vocab_size": v})
    e = C.Entry(C.write_npz(tmp_path / "f.npz", C.build_entry(key, ids, flat, k=20, special_ids=sp_all,
                                                               full_rows_max_bytes=0)))
    assert G.greedy_check_from_topk(ctx, e, prompt, gen) is None
    ctx2, _ = _greedy_ctx(v)
    ctx2["mask"][:] = True                                    # special ids not stored in the entry -> no verdict
    assert G.greedy_check_from_topk(ctx2, e, prompt, gen) is None


# ------------------------------------------------------------------------------------------------ gates: provider rule
def _pctx(gate=None, flavor="tiny"):
    cfg = {"model_flavor": flavor} if flavor else {"hidden_size": 8192}
    return {"run": {"gate": gate or {}, "model": {"config": cfg}}}


def test_oracle_provider_never_runs_inline_on_the_real_model_unless_asked():
    assert isinstance(G.oracle_provider(_pctx()), G.InlineOracle)                    # TINY: inline allowed
    real = G.oracle_provider(_pctx(flavor=None))
    assert real.source == "none"
    for call in (lambda: real.prefill_rows([1, 2]), lambda: real.greedy_check([1], [2]),
                 lambda: real.residual_taps([1, 2], [0])):
        with pytest.raises(G.OracleMiss, match="oracle_cache"):
            call()
    # review:0 #9: an explicit inline flag alone no longer runs the rank-0 oracle on the full real model
    assert isinstance(G.oracle_provider(_pctx({"oracle": "inline"}, flavor=None)), G.DeniedOracle)
    c = G.oracle_provider(_pctx({"oracle": "cache"}))
    assert isinstance(c, G.CacheOracle)
    with pytest.raises(G.OracleMiss, match="needs gate.oracle_cache"):
        c.prefill_rows([1, 2, 3])
    c = G.oracle_provider(_pctx({"oracle_cache": "gs://YOUR_BUCKET/ergo-tpu/oracle-cache/"}))
    with pytest.raises(G.OracleMiss, match="unavailable"):                           # no cfg/source: unusable
        c.prefill_rows([1, 2, 3])
    with pytest.raises(ValueError):
        G.oracle_provider(_pctx({"oracle": "maybe"}))


# ------------------------------------------------------------------------------------------------ gates on TINY (slow)
from tests.integration.test_gates import stack  # noqa: E402,F401  (module-scoped TINY engine fixture)


def _gate(name):
    from ergo_tpu.runtime.worker import load_gate
    return load_gate(name)


def _hygiene(tmp_path) -> list[str]:
    (tmp_path / "proc").mkdir(exist_ok=True)
    (tmp_path / "self").mkdir(exist_ok=True)
    mi = tmp_path / "meminfo"
    mi.write_text("MemTotal: 400000000 kB\nMemAvailable: 390000000 kB\n", encoding="utf-8")
    return ["--proc-root", str(tmp_path / "proc"), "--proc-self", str(tmp_path / "self"), "--meminfo", str(mi),
            "--cgroup", str(tmp_path / "nocg"), "--nice", "0", "--ckpt-root", str(tmp_path / "ck")]


def _with_gate(ctx, **g):
    return dict(ctx, run=dict(ctx["run"], gate=dict(ctx["run"]["gate"], **g)))


def _strip(r: dict) -> dict:
    return {k: v for k, v in r.items() if k not in ("oracle_source", "own_oracle_s")}   # own_oracle_s: wall times


@pytest.fixture(scope="module")
def tiny_cache(stack, tmp_path_factory):
    """B6 run (engine only) over the gate's own prompts -> a local cache dir; returns (dir, B6 report)."""
    ctx, ckpt = stack
    d = tmp_path_factory.mktemp("b6")
    spec = {"prefill_prompts": G.prompts_from_spec(ctx, "prefill_prompts", ctx["run"]["gate"]["prefill_lengths"]),
            "layer_prompts": G.prompts_from_spec(ctx, "layer_prompts", [ctx["run"]["gate"]["layer_prompt_len"]])}
    (d / "prompts.json").write_text(json.dumps(spec), encoding="utf-8")
    out = d / "out.json"
    old = os.environ.get("JAX_PLATFORMS")
    os.environ["JAX_PLATFORMS"] = "cpu"
    rc = OP.main(["--prompts", str(d / "prompts.json"), "--sets", "prefill_prompts,layer_prompts", "--modes",
                  "engine", "--mxfp8", "on", "--pert-prompts", "", "--ckpt", str(ckpt), "--cache-dir",
                  str(d / "cache"), "--out", str(out), "--threads", "4"] + _hygiene(d))
    if old is None:
        os.environ.pop("JAX_PLATFORMS", None)
    else:
        os.environ["JAX_PLATFORMS"] = old
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rc == 0, rep.get("refused") or rep.get("cache_errors")
    return d / "cache", rep


@pytest.mark.slow
def test_prefill_parity_cached_equals_inline_bitwise(stack, tiny_cache):
    ctx, _ = stack
    inline = _gate("prefill_parity").run_gate(ctx)
    cached = _gate("prefill_parity").run_gate(_with_gate(ctx, oracle_cache=str(tiny_cache[0])))
    assert inline["status"] == "PASS" and inline["oracle_source"] == "inline"
    assert cached["oracle_source"] == "cache"
    assert json.dumps(_strip(cached), sort_keys=True, default=str) == json.dumps(_strip(inline), sort_keys=True,
                                                                                default=str)
    # a cache without the entries: every prompt is a miss -> INVALID, never an inline fallback
    miss = _gate("prefill_parity").run_gate(_with_gate(ctx, oracle_cache=str(tiny_cache[0].parent / "empty")))
    assert miss["status"] == "INVALID" and miss["n_compared"] == 0 and miss["oracle_source"] == "cache"


@pytest.mark.slow
def test_layer_parity_cached_taps_equal_inline(stack, tiny_cache):
    ctx, _ = stack
    inline = _gate("layer_parity").run_gate(ctx)
    cached = _gate("layer_parity").run_gate(_with_gate(ctx, oracle_cache=str(tiny_cache[0])))
    assert cached["oracle_source"] == "cache" and cached["status"] == inline["status"] == "PASS"
    assert json.dumps(_strip(cached), sort_keys=True, default=str) == json.dumps(_strip(inline), sort_keys=True,
                                                                                default=str)
    deferred = _gate("layer_parity").run_gate(_with_gate(ctx, oracle="defer"))     # taps are never deferred
    assert deferred["status"] == "INVALID" and any("oracle_cache" in x for x in deferred["invalid_reasons"])


@pytest.mark.slow
@pytest.mark.parametrize("gate", ["prefill_parity", "decode_parity"])
def test_defer_then_check_equals_inline_verdict(stack, tmp_path, gate):
    ctx, ckpt = stack
    inline = _gate(gate).run_gate(ctx)
    todo = tmp_path / "run" / "oracle_todo.json"
    res = _gate(gate).run_gate(_with_gate(ctx, oracle="defer", oracle_todo=str(todo)))
    assert res["status"] == "INVALID" and res["oracle_source"] == "defer"
    assert any("deferred" in x for x in res["invalid_reasons"])
    t = json.loads(todo.read_text(encoding="utf-8"))
    assert {it["gate"] for it in t["items"]} == {gate} and t["contract_sha"] == res["contract_sha"]
    (todo.parent / f"gate-{gate}.rank0.json").write_text(json.dumps(res, default=str), encoding="utf-8")
    out = tmp_path / "verdict.json"
    rc = OP.main(["--todo", str(todo), "--ckpt", str(ckpt), "--cache-dir", str(tmp_path / "cache"), "--out", str(out),
                  "--threads", "2"] + _hygiene(tmp_path))
    v = json.loads(out.read_text(encoding="utf-8"))
    assert rc == 0, v.get("refused") or v.get("status")
    done = v["results"][gate]
    assert done["status"] == inline["status"] == "PASS" and done["oracle_source"] == "deferred:checker"
    keys = ("prompts", "control", "n_compared", "n_expected") if gate == "prefill_parity" else \
        ("oracle", "control", "n_compared", "n_expected")
    for k in keys:
        assert json.dumps(done[k], sort_keys=True, default=str) == json.dumps(inline[k], sort_keys=True,
                                                                             default=str), k
    # the checker wrote the sequences it computed into the cache: a re-check reads them back
    rc = OP.main(["--todo", str(todo), "--ckpt", str(ckpt), "--cache-dir", str(tmp_path / "cache"), "--out", str(out)]
                 + _hygiene(tmp_path))
    assert rc == 0 and json.loads(out.read_text())["results"][gate]["status"] == "PASS"
    if gate == "decode_parity":     # a cached greedy entry (full rows on TINY) also serves the gate directly
        hit = _gate(gate).run_gate(_with_gate(ctx, oracle_cache=str(tmp_path / "cache")))
        assert hit["status"] == "PASS" and hit["oracle_source"] == "cache"


def test_defer_checker_reads_the_runs_gs_cache_and_uploads_only_on_request():
    """requests-gates #2: the --todo pass opens the run's gate.oracle_cache (recorded in the todo header), not only the
    local --cache-dir; --upload / --cache-remote override it; a local oracle_cache path adds no remote."""
    gs = "gs://YOUR_BUCKET/ergo-tpu/oracle-cache/"
    todo = {"gate_spec": {"oracle_cache": gs}}
    a = OP.build_parser().parse_args(["--todo", "t.json", "--out", "o.json"])
    assert OP.check_cache_remote(a, todo) == gs and OP.check_cache_remote(a, {}) is None
    assert OP.check_cache_remote(a, {"gate_spec": {"oracle_cache": "/tmp/local-cache"}}) is None
    a = OP.build_parser().parse_args(["--todo", "t.json", "--out", "o.json", "--cache-remote", gs + "x/"])
    assert OP.check_cache_remote(a, todo) == gs + "x/"
    assert "oracle_cache" in G._TODO_SPEC_KEYS


@pytest.mark.slow
def test_defer_checker_refuses_another_oracle(stack, tmp_path):
    ctx, ckpt = stack
    todo = tmp_path / "oracle_todo.json"
    _gate("decode_parity").run_gate(_with_gate(ctx, oracle="defer", oracle_todo=str(todo)))
    t = json.loads(todo.read_text(encoding="utf-8"))
    t["key_params"]["code_sha"] = "0" * 64
    todo.write_text(json.dumps(t), encoding="utf-8")
    out = tmp_path / "v.json"
    assert OP.main(["--todo", str(todo), "--ckpt", str(ckpt), "--out", str(out)] + _hygiene(tmp_path)) == 1
    assert "code_sha" in json.loads(out.read_text())["refused"]


# ------------------------------------------------------------------------------------------------ B6 script
def test_plan_jobs_variants_and_taps():
    prompts = {"prefill_prompts": [[1] * 65, [2] * 70], "layer_prompts": [[3] * 987], "decode_prompts": [[1] * 65]}
    jobs = OP.plan_jobs(prompts, modes=["engine", "engine-pert", "sglang"], mxfp8=["on", "off"], pert_lens={65, 987},
                        drop_lens={70})
    names = sorted(v for _, v in jobs)
    assert names == sorted(["engine", "engine-mx8off", "engine-pert", "sglang"] * 2)     # 65 deduped, 70 dropped
    taps = {(len(j.ids), v) for j, v in jobs if j.taps}
    assert taps == {(987, "engine"), (987, "engine-mx8off"), (987, "engine-pert")}
    pert = [j for j, v in jobs if v == "engine-pert"]
    assert all(j.perturb_seed == OP.PERT_SEED and j.mxfp8_act for j in pert)
    assert all(not j.mxfp8_act for j, v in jobs if v == "engine-mx8off")


def test_busy_and_ram_checks_with_fake_proc_and_cgroup(tmp_path):
    proc = tmp_path / "proc"
    (proc / "101").mkdir(parents=True)
    (proc / "101" / "cmdline").write_bytes(b"python\0-u\0-m\0ergo_tpu.runtime.worker\0--run\0x\0")
    (proc / "202" / "fd").mkdir(parents=True)
    (proc / "202" / "cmdline").write_bytes(b"python\0other\0")
    (proc / "202" / "fd" / "3").write_text("/tmp/libtpu_lockfile", encoding="utf-8")
    (proc / "303" / "fd").mkdir(parents=True)
    (proc / "303" / "cmdline").write_bytes(b"bash\0")
    (proc / "self").mkdir()
    r = OP.busy_reasons(str(proc), self_pid=999)
    assert len(r) == 2 and any("ergo worker pid 101" in x for x in r)
    assert any("202 holds" in x for x in r)
    assert OP.busy_reasons(str(tmp_path / "none")) == []
    mi = tmp_path / "meminfo"
    mi.write_text("MemTotal: 400000000 kB\nMemAvailable: 100000000 kB\n", encoding="utf-8")
    cg = tmp_path / "cg" / "user.slice"
    cg.mkdir(parents=True)
    (cg / "memory.max").write_text(str(200 * 10 ** 9))
    (cg / "memory.current").write_text(str(150 * 10 ** 9))
    rr = OP.ram_reasons(120, 60, meminfo_path=str(mi), cgroup_base=str(tmp_path / "cg"))
    assert any("MemAvailable" in x for x in rr) and any("headroom" in x for x in rr)
    assert OP.ram_reasons(1, 1, meminfo_path=str(mi), cgroup_base=str(tmp_path / "cg")) == []
    assert OP.ram_reasons(1, 1, meminfo_path=str(tmp_path / "nope"), strict=True) != []
    assert OP.ram_reasons(1, 1, meminfo_path=str(tmp_path / "nope"), strict=False) == []


def test_script_refuses_without_cpu_platform_and_on_a_busy_host(tmp_path, monkeypatch):
    out = tmp_path / "o.json"
    (tmp_path / "p.json").write_text("{}", encoding="utf-8")
    base = ["--prompts", str(tmp_path / "p.json"), "--out", str(out)] + _hygiene(tmp_path)
    monkeypatch.setenv("JAX_PLATFORMS", "tpu")
    assert OP.main(base) == OP.EXIT_REFUSED and "JAX_PLATFORMS" in json.loads(out.read_text())["refused"][0]
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    assert OP.main(base + ["--upload", "gs://other-bucket/x/"]) == OP.EXIT_REFUSED
    w = tmp_path / "proc" / "77"
    w.mkdir(parents=True)
    (w / "cmdline").write_bytes(b"python\0-m\0ergo_tpu.runtime.worker\0")
    assert OP.main(base) == OP.EXIT_REFUSED and "ergo worker" in json.loads(out.read_text())["refused"][0]
    assert OP.main(["--out", str(out)]) == OP.EXIT_USAGE


def test_priority_and_watchdog(tmp_path):
    (tmp_path / "self").mkdir()
    rep = OP.apply_priority(0, 1000, str(tmp_path / "self"))
    assert rep["oom_score_adj"] == 1000
    import threading
    hit = threading.Event()
    dog = OP.RamWatchdog(lambda: ["MemAvailable 1 GB < 120 GB"], period_s=0.01, on_trip=lambda r: hit.set())
    dog.start()
    assert hit.wait(5) and dog.tripped


def _tiny_prompts(tmp_path, prompt):
    spec = {"prefill_prompts": [prompt, prompt[:20]], "layer_prompts": [prompt], "decode_prompts": [prompt[:20]]}
    p = tmp_path / "prompts.json"
    p.write_text(json.dumps(spec), encoding="utf-8")
    return p


def test_b6_end_to_end_floors_uploads_resume_and_skip(tiny_dir, prompt, tmp_path):
    fake, calls = _fake_gcs(tmp_path / "gcs")
    pj = _tiny_prompts(tmp_path, prompt)
    args = ["--prompts", str(pj), "--pert-prompts", "24", "--ckpt", str(tiny_dir), "--cache-dir",
            str(tmp_path / "cache"), "--upload", C.GCS_CACHE, "--threads", "4"] + _hygiene(tmp_path)

    class Killed(Exception):
        pass

    def kill(layer, info):
        if layer == 4:
            raise Killed

    cache = C.OracleCache(tmp_path / "cache", C.GCS_CACHE, **fake)
    with pytest.raises(Killed):
        OP.main(args + ["--out", str(tmp_path / "o1.json")], cache=cache, on_layer=kill)
    assert not list((tmp_path / "cache").glob("*.npz"))          # nothing written before the heads
    cache = C.OracleCache(tmp_path / "cache", C.GCS_CACHE, **fake)
    assert OP.main(args + ["--out", str(tmp_path / "o2.json")], cache=cache) == 0
    rep = json.loads((tmp_path / "o2.json").read_text(encoding="utf-8"))
    assert rep["stream"]["resumed_from"] == 4 and rep["ok"]
    assert rep["ckpt_removed"] and not Path(rep["ckpt_dir"]).exists()
    n = len(rep["planned"])
    assert n == 2 + 3 and len(rep["computed"]) == n            # engine x2 prompts + mx8off/pert/sglang on 24
    ups = [c for c in calls if c[0] == "up"]
    assert len(ups) == n and all(u["ok"] for u in rep["uploads"])
    fl = rep["floors"]
    assert fl["missing_entries"] == [] and fl["n_rows"]["F"] == len(prompt) - 1
    assert 0 < fl["F"] < 1e3 and fl["F_sglang"] > 0 and fl["mxfp8_delta"] > 0      # TINY random weights: no scale
    assert fl["l2_bars"]["dense"] > 0 and fl["l2_bars"]["moe"] > 0
    assert len(fl["per_layer"]) == 8 and rep["gates_md"]["F"] == fl["F"]
    # every entry is readable by key from the "GCS" copy alone, with the taps of the layer prompt
    reader = C.OracleCache(tmp_path / "reader", C.GCS_CACHE, **fake)
    st = C.GateStore(reader, rep["key_params"])
    assert st.entry(prompt) is not None and set(st.taps(prompt, [0, 7])) == {0, 7}
    # identical rerun: everything cached, nothing recomputed
    cache = C.OracleCache(tmp_path / "cache", C.GCS_CACHE, **fake)
    assert OP.main(args + ["--out", str(tmp_path / "o3.json")], cache=cache) == 0
    rep3 = json.loads((tmp_path / "o3.json").read_text(encoding="utf-8"))
    assert rep3["skipped_existing"] == n and rep3["computed"] == [] and rep3["floors"]["F"] == fl["F"]


def test_apply_floors_writes_section8_and_the_values_block(tmp_path):
    text = (ROOT / "docs" / "GATES.md").read_text(encoding="utf-8")
    floors = {"F": 0.0712, "F_sglang": 0.21, "mxfp8_delta": 0.33, "l2_bars": {"dense": 0.0031, "moe": 0.012}}
    out = OP.apply_floors(text, floors, "b6-r1")
    vals = G._contract_block(out)
    # requests-gates #1 (audit A6, GATES v2 §4): the L2 re-based bars are a report-only §8 row; the gating
    # added_bar_* values (own_rel_err bars) are never rewritten from the data
    before = G._contract_block(text)
    assert vals["F"] == 0.0712 and vals["added_bar_dense"] == before["added_bar_dense"] == 0.005
    assert vals["added_bar_moe"] == before["added_bar_moe"] == 0.02
    assert {k for k in vals if vals[k] != before[k]} <= {"F"}
    assert "| 0.0712 [M] | b6-r1 |" in out and "| 0.21 [M] | b6-r1 |" in out and "dense 0.0031, moe 0.012 [M]" in out
    assert out.count("\n") == text.count("\n")
    assert G.l3_bar(dict(G.CONTRACT_DEFAULTS, **vals)) == pytest.approx(max(0.1, 1.5 * 0.0712))
    p = tmp_path / "GATES.md"
    p.write_text(text, encoding="utf-8")
    rj = tmp_path / "b6.json"
    rj.write_text(json.dumps({"floors": floors}), encoding="utf-8")
    assert OP.main(["--apply-floors", str(rj), "--gates-md", str(p)]) == 0
    assert G.contract_info(path=p)["values"]["F"] == 0.0712
    with pytest.raises(ValueError):
        OP.apply_floors("no table here", floors, "x")


# ------------------------------------------------------------------------------------------------ B4b float64 reference
def test_fp64_imports_nothing_of_ergo_tpu_torch_or_jax():
    code = ("import sys, ergo_tpu.reference.fp64; "
            "ok = {'ergo_tpu', 'ergo_tpu.reference', 'ergo_tpu.reference.fp64'}; "
            "bad = [m for m in sys.modules if (m.startswith('ergo_tpu') and m not in ok) "
            "or m.split('.')[0] in ('torch', 'jax', 'jaxlib')]; print(bad); sys.exit(1 if bad else 0)")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert p.returncode == 0, (p.stdout[-300:], p.stderr[-300:])
    # also loadable stand-alone, from the file alone
    spec = importlib.util.spec_from_file_location("fp64_standalone", ROOT / "ergo_tpu" / "reference" / "fp64.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert callable(mod.layer_forward)
    src = (ROOT / "ergo_tpu" / "reference" / "fp64.py").read_text(encoding="utf-8")
    assert "from ergo_tpu" not in src.split("def main")[0] and "import torch" not in src


def test_fp64_mxfp4_decode_agrees_with_the_engine_reference():
    from ergo_tpu.reference.mxfp import dequant_mxfp4
    rng = np.random.default_rng(0)
    w = rng.integers(0, 256, (2, 6, 32), dtype=np.uint8)
    s = rng.integers(100, 150, (2, 6, 2), dtype=np.uint8)
    got = fp64.Weights({"layers.0.feed_forward.up_proj": w, "layers.0.feed_forward.up_proj_scale": s})
    for e in range(2):
        assert np.array_equal(got.expert(0, "up_proj", e), dequant_mxfp4(w[e:e + 1], s[e:e + 1])[0].astype(np.float64))


def test_fp64_agrees_with_the_fp32_oracle_within_the_bound(tiny_state, prompt):
    cfg, st = tiny_state
    layers = list(range(cfg["num_hidden_layers"]))
    taps = StreamOracle(LocalStateSource(st), cfg, mode="fp32").residual_taps(prompt, layers)
    r = fp64.compare_layers(cfg, st, prompt, taps)
    assert r["ok"], r
    assert all(v["rel_err"] < r["bound"] / 10 for v in r["layers"].values())
    assert all(v.get("route_flips", 0) == 0 for v in r["layers"].values())
    lg = StreamOracle(LocalStateSource(st), cfg, mode="fp32").prefill_logits(prompt).numpy()
    assert fp64.rel_err(lg, fp64.forward_logits(cfg, st, prompt)) < 1e-4


def test_fp64_catches_a_bug_shared_by_the_engine_numerics(tiny_state, prompt, monkeypatch):
    """MT G1: a wrong residual coefficient in ergo_tpu.numerics moves naive / StreamOracle (and the engine) together;
    the restatement does not share it and fails the comparison."""
    cfg, st = tiny_state
    from ergo_tpu import numerics
    real = numerics.residual_coefs
    monkeypatch.setattr(numerics, "residual_coefs", lambda s: (real(s)[0] * np.float32(1.01), real(s)[1]))
    taps = StreamOracle(LocalStateSource(st), cfg, mode="fp32").residual_taps(prompt, [0, 1])
    r = fp64.compare_layers(cfg, st, prompt, taps)
    assert not r["ok"] and all(v["rel_err"] > 10 * r["bound"] for v in r["layers"].values())


def test_fp64_cli_on_a_checkpoint_dir(tiny_dir, tmp_path):
    out = tmp_path / "fp64.json"
    assert fp64.main(["--ckpt", str(tiny_dir), "--layers", "0,1", "--prompt-len", "16", "--out", str(out)]) == 0
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["ok"] and set(r["layers"]) == {"0", "1"} and r["oracle_mode"] == "fp32"

