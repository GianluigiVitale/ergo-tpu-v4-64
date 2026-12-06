"""bucket_oracle (notes/bucket-oracle-handover.md): every batched lane of the bucket lane checks judged by the CPU
oracle through the deferred machinery of decode_parity (one oracle_todo item per lane, sharded checker, merge-time verdict
= decode_oracle_verdict with the run's contract values). Fast tests: the merge verdict on designed oracle logits (PASS,
pooled-BAD FAIL, must-FAIL control, oracle miss, stale todo). Slow tests (TINY engine on CPU): inline PASS, defer ->
todo with one item per lane -> unsharded and 2-shard merge == inline verdict; bucket_parity unchanged by the step."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ergo_tpu.runtime import gates as G

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.filterwarnings("ignore:Mismatch dtype between input and weight")


def _script():
    spec = importlib.util.spec_from_file_location("oracle_precompute_bko", ROOT / "scripts" / "oracle_precompute.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OP = _script()


@pytest.fixture(autouse=True)
def _cpu_platform(monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")          # the oracle script refuses anything else


def _hygiene(tmp_path) -> list[str]:
    (tmp_path / "proc").mkdir(exist_ok=True)
    (tmp_path / "self").mkdir(exist_ok=True)
    mi = tmp_path / "meminfo"
    mi.write_text("MemTotal: 400000000 kB\nMemAvailable: 390000000 kB\n", encoding="utf-8")
    return ["--proc-root", str(tmp_path / "proc"), "--proc-self", str(tmp_path / "self"), "--meminfo", str(mi),
            "--cgroup", str(tmp_path / "nocg"), "--nice", "0", "--ckpt-root", str(tmp_path / "ck")]


# ------------------------------------------------------------------------------------------------ merge verdict (fast)
V = 300
SPECIAL = [0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 248]
P0 = [20 + i for i in range(6)]
P1 = [40 + i for i in range(6)]
N = 10


def _gen(start):
    return list(range(start, start + N))


def _case(edit=None):
    """4 lanes (as (b, k) = (2, 2), (4, 2) would give): lanes 0 and 2 = same prompt AND same tokens (one shared oracle
    sequence); lane 3 = lane 1's prompt with other tokens (its own sequence). Oracle rows: argmax = the generated token
    (logit 10) except lane 0 row 2 (near tie, 0.05 nat) and lane 1 row 4 (fragile, 1 nat). `edit(lanes, rows)`
    changes the engine tokens / oracle rows before the todo, result and logits table are built."""
    lanes = [(P0, _gen(100)), (P1, _gen(120)), (P0, _gen(100)), (P1, _gen(140))]
    rows = {}           # (lane, k) -> (oracle argmax token, gap) for non-agreeing rows
    rows[(0, 2)] = (199, 0.05)
    rows[(2, 2)] = (199, 0.05)                      # lane 2 is the same sequence as lane 0: the same rows
    rows[(1, 4)] = (198, 1.0)
    if edit is not None:
        edit(lanes, rows)
    table = {}
    for j, (p, g) in enumerate(lanes):
        ids = tuple(p + g[:-1])
        lg = np.zeros((len(ids), V), np.float32)
        for k, tok in enumerate(g):
            r = len(p) - 1 + k
            lg[r, tok] = 10.0
            if (j, k) in rows:
                o, gap = rows[(j, k)]
                lg[r, o] = 10.0 + gap
        if ids in table:
            assert np.array_equal(table[ids], lg), "lanes sharing a sequence must share its rows"
        table[ids] = lg
    todo = {"version": 1, "run_id": "bko-test", "contract_sha": G.contract_info(None)["sha"], "gate_spec": {},
            "vocab_size": V, "special_ids": SPECIAL, "mxfp8_act": True, "round_route_weights_bf16": False,
            "shared_layout": "in_out", "key_params": {},
            "items": [{"gate": "bucket_oracle", "kind": "greedy_check", "prompt": p, "gen": g} for p, g in lanes]}
    res = {"run_id": "bko-test", "n_new": N, "health": True, "lane_prompt_lens": [len(p) for p, _ in lanes],
           "tokens": [g for _, g in lanes], "expected_tokens": [N] * len(lanes), "bars_overridden": [],
           "status": "INVALID", "ok": None, "invalid_reasons": ["deferred"]}
    return todo, res, table


def _merge(todo, res, table):
    ctx = G.todo_ctx(todo)
    provider = G.InlineOracle(ctx, oracle=G._FixedLogits(table))
    provider.source = "checker"
    return G.complete_deferred(todo, {"bucket_oracle": res}, provider, ctx)["bucket_oracle"]


def test_merge_pass_with_near_tie_and_fragile_and_shared_rows():
    todo, res, table = _case()
    assert len(table) == 3 and len(OP.todo_sequences(todo)[0]) == 3      # lanes 0 / 2 share one oracle sequence
    r = _merge(todo, res, table)
    assert r["status"] == "PASS", r["invalid_reasons"]
    assert r["gate"] == "bucket_oracle" and r["oracle_source"] == "deferred:checker"
    # lanes 0 / 2 are ONE sequence (GATES §6 bucket_oracle): judged once, m = 3 distinct sequences
    assert r["lane_sequence"] == [0, 1, 0, 2] and r["n_sequences"] == 3 and r["n_lanes"] == 4
    assert r["n_compared"] == r["n_expected"] == 3 * N and len(r["oracle"]) == 3
    assert [o["excused"] for o in r["oracle"]] == [1, 0, 0] and [o["n_bad"] for o in r["oracle"]] == [0, 1, 0]
    assert [o["off_allowed"] for o in r["oracle"]] == [G.seq_off_allowed(N, 3, 0.12, 0.99)] * 3
    pb = r["l4_pooled_bad"]
    assert pb["n_off_argmax"] == 1 and pb["n_bad"] == 0 and pb["ok"] and pb["unit"].startswith("distinct oracle row")
    vals = G.contract_values(None)[0]          # the same contract bars as decode_parity's L4 oracle part
    assert pb["bars"] == {k: vals[k] for k in ("decode_max_gap", "decode_bad_rate", "decode_bad_conf")}
    assert r["control"]["ok"] is False and r["control"]["per_prompt_ok"] == [False] * 3


def test_merge_fails_when_one_lane_is_corrupted_beyond_the_bar():
    def corrupt(lanes, rows):
        for k in (1, 3, 5):                      # lane 3: three BAD rows (oracle gap 10 nat >= decode_max_gap 3.8)
            rows[(3, k)] = (197, 10.0)
    todo, res, table = _case(corrupt)
    r = _merge(todo, res, table)
    pb = r["l4_pooled_bad"]
    assert pb["n_bad"] == 3 and pb["n_bad"] > pb["bad_allowed"] and not pb["ok"]
    assert r["status"] == "FAIL" and r["invalid_reasons"] == []
    # the same rows judged by decode_parity's verdict function directly: the same pooled count (one implementation)
    ctx = G.todo_ctx(todo)
    orc = G.InlineOracle(ctx, oracle=G._FixedLogits(table))
    chk = [orc.greedy_check(it["prompt"], it["gen"]) for it in todo["items"]]
    v = G.decode_oracle_verdict({"health": True}, [it["prompt"] for it in todo["items"]], chk, [N] * 4,
                                G.contract_values(ctx)[0], device_ok=True)
    keys = ("n_off_argmax", "n_bad", "bad_allowed", "bars")     # no BAD row shared by lanes: the same counts
    assert {k: v["l4_pooled_bad"][k] for k in keys} == {k: pb[k] for k in keys} and v["ok"] is False


def test_merge_device_health_false_is_a_fail():
    todo, res, table = _case()
    r = _merge(todo, dict(res, health=False), table)
    assert r["status"] == "FAIL"


def test_control_that_does_not_fail_makes_the_merge_invalid():
    def flat(lanes, rows):                        # lane 1 repeats one token: its shifted control cannot fail
        lanes[1] = (P1, [150] * N)
        rows.pop((1, 4))
    todo, res, table = _case(flat)
    r = _merge(todo, res, table)
    assert r["control"]["per_prompt_ok"][1] is True and r["control"]["ok"] is True
    assert r["status"] == "INVALID" and any("must-FAIL control" in x for x in r["invalid_reasons"])


def test_oracle_miss_is_never_pass():
    todo, res, table = _case()
    del table[tuple(P1 + _gen(140)[:-1])]
    r = _merge(todo, res, table)
    s3 = r["lane_sequence"][3]
    assert r["status"] == "INVALID" and r["oracle"][s3]["ok"] is None and r["oracle"][s3]["oracle"] == "miss"
    assert r["n_compared"] < r["n_expected"]


def test_shared_bad_row_counts_once_over_distinct_oracle_rows():
    """GATES v2.12: one BAD row in the common prefix of three lanes of P0 (lanes 0 / 2 identical, lane 3 diverging
    after row 5) is ONE distinct oracle row. Per-lane counting would count it three times and false-FAIL."""
    def shared(lanes, rows):
        rows.pop((1, 4))
        lanes[3] = (P0, _gen(100)[:5] + _gen(160)[5:])     # P0 again: the first 5 tokens of lane 0, then diverges
        for j in (0, 2, 3):                                 # rows 0-4 are the SAME oracle rows in lanes 0 / 2 / 3
            rows[(j, 2)] = (199, 0.05)                      # near tie
            rows[(j, 3)] = (196, 10.0)                      # BAD (>= decode_max_gap 3.8), shared prefix
        rows[(3, 5)] = (105, 0.05)                          # lane 3's divergence: a near tie at the same context
        for k in (2, 6):                                    # lane 1: two fragile rows (1 nat) of its own
            rows[(1, k)] = (195, 1.0)
    todo, res, table = _case(shared)
    r = _merge(todo, res, table)
    assert r["lane_sequence"] == [0, 1, 0, 2]
    pb = r["l4_pooled_bad"]
    assert pb["n_bad"] == 1 and pb["n_off_argmax"] == 3 and pb["bad_allowed"] >= 1 and pb["ok"]
    assert pb["per_sequence_sums"] == {"n_off_argmax": 4, "n_bad": 2}       # sequences 0 and 2 both hold row 3
    assert r["status"] == "PASS", r["invalid_reasons"]
    # the per-lane count (decode_parity's l4_pooled_bad over the 4 lanes) would FAIL on the same rows
    ctx = G.todo_ctx(todo)
    orc = G.InlineOracle(ctx, oracle=G._FixedLogits(table))
    chk = [orc.greedy_check(it["prompt"], it["gen"]) for it in todo["items"]]
    lane_pb = G.l4_pooled_bad(chk, G.contract_values(ctx)[0])
    assert lane_pb["n_bad"] == 3 and not lane_pb["ok"]


def test_oracle_entry_without_row_lists_is_invalid():
    todo, res, table = _case()
    ctx = G.todo_ctx(todo)
    inner = G.InlineOracle(ctx, oracle=G._FixedLogits(table))

    class Stripped:
        source = "checker"

        def greedy_check(self, prompt, gen):
            return {k: v for k, v in inner.greedy_check(prompt, gen).items() if k != "off_k"}
    r = G.complete_deferred(todo, {"bucket_oracle": res}, Stripped(), ctx)["bucket_oracle"]
    assert r["status"] == "INVALID" and r["l4_pooled_bad"]["counts_unknown"] == 3
    assert any("off_k / bad_k" in x for x in r["invalid_reasons"])


def test_stale_todo_tokens_are_invalid():
    todo, res, table = _case()
    res = dict(res, tokens=[list(g) for g in res["tokens"]])
    res["tokens"][2][0] += 1                     # the result is not the run the todo was written by
    r = _merge(todo, res, table)
    assert r["status"] == "INVALID" and any("lane_prompt_lens / tokens" in x for x in r["invalid_reasons"])


def test_defer_oracle_files_items_under_the_given_gate(tmp_path):
    """bucket_oracle's items never replace decode_parity's (DeferOracle keeps the other gates' items)."""
    from types import SimpleNamespace
    rt = SimpleNamespace(mxfp8_act=True, round_route_weights_bf16=False)
    gate = {"oracle": "defer", "oracle_todo": str(tmp_path / "t.json")}
    ctx = {"cfg": SimpleNamespace(model=SimpleNamespace(vocab_size=V), runtime=rt),
           "mask": np.isin(np.arange(V), SPECIAL), "run": {"run_id": "x", "gate": gate}}
    G.oracle_provider(ctx)._add({"gate": "decode_parity", "kind": "greedy_check", "prompt": [5], "gen": [6]})
    o = G.oracle_provider(ctx, gate="bucket_oracle")
    assert isinstance(o, G.DeferOracle) and o.gate == "bucket_oracle"
    for g in ([7, 8], [9, 10]):
        with pytest.raises(G.OracleDeferred):
            o.greedy_check(P0, g)
    t = json.loads((tmp_path / "t.json").read_text(encoding="utf-8"))
    assert [it["gate"] for it in t["items"]] == ["decode_parity", "bucket_oracle", "bucket_oracle"]
    assert G.oracle_provider(ctx).gate is None        # default: by request kind, as before


def test_gate_programs_and_config():
    from types import SimpleNamespace
    rt = SimpleNamespace(decode_lane_buckets=(1, 2, 5, 8, 16), prefill_chunks=(1024,), max_seq=8192)
    cfg = SimpleNamespace(runtime=rt)
    spec = json.loads((ROOT / "configs" / "ladder_bucket_oracle.json").read_text(encoding="utf-8"))
    assert spec["steps"] == ["bucket_oracle"] and spec["oracle"] == "defer"
    s = dict(spec, **spec["step_overrides"]["bucket_oracle"])
    checks = G.bucket_lane_checks(s, rt.decode_lane_buckets)
    assert checks == [(2, 2), (5, 2), (5, 3), (5, 5), (8, 6), (8, 8)]
    # every edge of both presets that serve b in {2, 5, 8} is a lane check (serve-buckets: 2 live lanes in b5)
    for preset in ("serve-buckets", "serve-spec-2lane"):
        from ergo_tpu.config import RUNTIME_PRESETS
        bks = RUNTIME_PRESETS[preset]["decode_lane_buckets"]
        mids = [b for b in bks if b in (2, 5, 8)]
        assert set(G.bucket_lane_checks({"buckets": mids}, bks)) <= set(checks), preset
    # sign-off prompts = the held-out decode set (GATES §6 audit #12), never the v2 set
    ho = json.loads((ROOT / "configs" / "ladder_heldout_v23.json").read_text(encoding="utf-8"))
    assert s["decode_prompts"] == ho["decode_prompts"] and s["_sha"] == ho["_sha"]
    assert s["_sha"]["decode_prompts"].startswith("959e9cd9") and "BUNDLE-1" not in s["_bundle"]
    assert [len(p) for p in s["decode_prompts"]] == [34, 480, 600, 1000, 1030, 1250, 2100, 35]
    progs = G.gate_programs(cfg, s, "bucket_oracle")
    assert {tuple(k) for k in progs if k[0] == "decode"} == {("decode", b) for b in (1, 2, 5, 8)}
    assert not [k for k in progs if k[0] == "score"]                  # no re-prefill judge programs


# ------------------------------------------------------------------------------------------------ TINY engine (slow)
from tests.integration.test_gates import stack  # noqa: E402,F401  (module-scoped TINY engine fixture)

CHECKS = [[2, 2], [4, 3], [4, 4]]


def _gate(name):
    from ergo_tpu.runtime.worker import load_gate
    return load_gate(name)


def _with_gate(ctx, **g):
    return dict(ctx, run=dict(ctx["run"], gate=dict(ctx["run"]["gate"], **g)))


def _canon(r: dict) -> str:
    return json.dumps({k: r[k] for k in ("oracle", "control", "n_compared", "n_expected", "l4_pooled_bad", "status")},
                      sort_keys=True, default=str)


@pytest.mark.slow
def test_bucket_oracle_on_tiny_inline_defer_merge_and_bucket_parity_unchanged(stack, tmp_path):
    ctx, ckpt = stack
    bp_before = _gate("bucket_parity").run_gate(_with_gate(ctx, buckets=[2, 4]))
    inline = _gate("bucket_oracle").run_gate(_with_gate(ctx, lane_checks=CHECKS))
    assert inline["status"] == "PASS", inline["invalid_reasons"]
    n_lanes = sum(k for _, k in CHECKS)
    assert len(inline["lanes"]) == len(inline["tokens"]) == len(inline["lane_sequence"]) == n_lanes
    assert len(inline["oracle"]) == inline["n_sequences"] == len({tuple(t) for t in inline["tokens"]}) <= n_lanes
    first = {s: i for i, s in reversed(list(enumerate(inline["lane_sequence"])))}     # sequence -> its first lane
    assert inline["n_compared"] == inline["n_expected"] == sum(inline["expected_tokens"][i] for i in first.values()) > 0
    assert inline["control"]["ok"] is False and inline["l4_pooled_bad"]["ok"]
    assert [(x["bucket"], x["live_lanes"]) for x in inline["checks"]] == [tuple(c) for c in CHECKS]

    todo = tmp_path / "run" / "oracle_todo.json"
    res = _gate("bucket_oracle").run_gate(_with_gate(ctx, lane_checks=CHECKS, oracle="defer", oracle_todo=str(todo)))
    assert res["status"] == "INVALID" and res["oracle_source"] == "defer"
    assert res["deferred"]["provisional_ok"] and res["deferred"]["n_deferred"] == n_lanes
    assert res["tokens"] == inline["tokens"]
    t = json.loads(todo.read_text(encoding="utf-8"))
    assert [it["gate"] for it in t["items"]] == ["bucket_oracle"] * n_lanes            # one item per lane
    assert [len(it["prompt"]) for it in t["items"]] == res["lane_prompt_lens"]
    assert [it["gen"] for it in t["items"]] == res["tokens"]
    seqs, _ = OP.todo_sequences(t)       # lanes share a sequence only when prompt AND tokens are identical
    assert len(seqs) == len({tuple(it["prompt"] + it["gen"][:-1]) for it in t["items"]}) <= n_lanes
    (todo.parent / "gate-bucket_oracle.rank0.json").write_text(json.dumps(res, default=str), encoding="utf-8")

    # bucket_parity is not touched by the step (same keys, same verdict, bitwise the same result)
    bp_after = _gate("bucket_parity").run_gate(_with_gate(ctx, buckets=[2, 4]))
    assert json.dumps(bp_after, sort_keys=True, default=str) == json.dumps(bp_before, sort_keys=True, default=str)
    assert "oracle" not in bp_after and bp_after["status"] == "PASS"

    out = tmp_path / "verdict.json"
    rc = OP.main(["--todo", str(todo), "--ckpt", str(ckpt), "--cache-dir", str(tmp_path / "cache"), "--out", str(out),
                  "--threads", "2"] + _hygiene(tmp_path))
    v = json.loads(out.read_text(encoding="utf-8"))
    assert rc == 0, v.get("refused") or v.get("status")
    done = v["results"]["bucket_oracle"]
    assert done["status"] == "PASS" and done["oracle_source"] == "deferred:checker"
    assert _canon(done) == _canon(inline)

    # sharded (2 shards) + merge == the unsharded seal
    dirs = []
    for i in range(2):
        so = tmp_path / f"shard{i}.json"
        rc = OP.main(["--todo", str(todo), "--ckpt", str(ckpt), "--cache-dir", str(tmp_path / f"c{i}"),
                      "--shard-out", str(tmp_path / "so"), "--shard", f"{i}/2", "--out", str(so), "--threads", "2"]
                     + _hygiene(tmp_path))
        rep = json.loads(so.read_text(encoding="utf-8"))
        assert rc == 0 and rep["ok"], rep
        dirs.append(rep["shard"]["dir"])
    mo = tmp_path / "merged.json"
    rc = OP.main(["--todo", str(todo), "--merge-shards", ",".join(dirs), "--out", str(mo),
                  "--shard-out", str(tmp_path / "so")] + _hygiene(tmp_path))
    m = json.loads(mo.read_text(encoding="utf-8"))
    assert rc == 0 and m["ok"] and m["status"] == {"bucket_oracle": "PASS"}, m.get("refused")
    assert _canon(m["results"]["bucket_oracle"]) == _canon(done)

    # a result whose lane tokens differ from the todo (stale / other attempt) is never sealed PASS
    bad = dict(res, tokens=[list(g) for g in res["tokens"]])
    bad["tokens"][-1][0] = (bad["tokens"][-1][0] + 1) % ctx["cfg"].model.vocab_size
    bp = tmp_path / "other" / "gate-bucket_oracle.rank0.json"
    bp.parent.mkdir()
    bp.write_text(json.dumps(bad, default=str), encoding="utf-8")
    rc = OP.main(["--todo", str(todo), "--merge-shards", ",".join(dirs), "--out", str(mo), "--result", str(bp),
                  "--shard-out", str(tmp_path / "so")] + _hygiene(tmp_path))
    m = json.loads(mo.read_text(encoding="utf-8"))
    assert rc != 0 and m["status"] == {"bucket_oracle": "INVALID"}


@pytest.mark.slow
def test_bucket_oracle_ladder_step_and_startup_programs(stack):
    """The step loads through the ladder, its programs are decode + prefill only, and a ladder spec without it has
    the same startup programs as before (bucket_parity's set is unchanged)."""
    ctx, _ = stack
    lad = importlib.util.spec_from_file_location("ladder_bko", ROOT / "scripts" / "tpu" / "ladder.py")
    L = importlib.util.module_from_spec(lad)
    lad.loader.exec_module(L)
    base = dict(ctx["run"]["gate"], buckets=[2, 4])
    without = L.startup_programs(ctx["cfg"], dict(base, steps=["bucket_parity"]))
    assert without == G.gate_programs(ctx["cfg"], base, "bucket_parity")
    progs = G.gate_programs(ctx["cfg"], dict(base, lane_checks=CHECKS), "bucket_oracle")
    assert progs == [["decode", 1], ["decode", 2], ["decode", 4], ["prefill", 32]]
    both = L.startup_programs(ctx["cfg"], dict(base, lane_checks=CHECKS, steps=["bucket_parity", "bucket_oracle"]))
    assert {tuple(k) for k in both} == {tuple(k) for k in without}       # a subset of bucket_parity's programs
    assert _gate("bucket_oracle").NEEDS_WEIGHTS is True


@pytest.mark.slow
def test_bucket_oracle_sends_the_batched_tokens_not_the_solo_tokens(stack, tmp_path, monkeypatch):
    """The oracle judges what the b > 1 decode produced: a batched decode whose tokens differ from the solo pass must
    reach res['tokens'] and the todo (and flag solo_equal False), never the solo tokens."""
    ctx, _ = stack
    orig = G.greedy_lanes
    b_solo = min(ctx["cfg"].runtime.decode_lane_buckets)
    V_ = ctx["cfg"].model.vocab_size
    batched = []

    def fake(c, prompts, n_new, b, **kw):
        t, h = orig(c, prompts, n_new, b, **kw)
        if b != b_solo:
            t = [[(int(x) + 1) % V_ for x in row] for row in t]
            batched.extend(t)
        return t, h
    monkeypatch.setattr(G, "greedy_lanes", fake)
    todo = tmp_path / "oracle_todo.json"
    res = _gate("bucket_oracle").run_gate(_with_gate(ctx, lane_checks=CHECKS, oracle="defer", oracle_todo=str(todo)))
    assert res["tokens"] == batched and len(batched) == sum(k for _, k in CHECKS)
    assert not any(x["solo_equal"] for x in res["lanes"])
    assert all(t not in res["solo_tokens"] for t in res["tokens"])
    t = json.loads(todo.read_text(encoding="utf-8"))
    assert [it["gen"] for it in t["items"]] == batched
