"""Track CP (prefill chunk buckets): the cost-minimal chunk planner (engine.plan_chunks / plan_prompt_chunks), the
default byte-identity (runtime.prefill_chunks (1024,) plans / startup sets / gate keys / lowered programs unchanged),
the serve startup set with extra buckets, and the engine (old scheduler and the LC3 interleaved one) with mixed
buckets on the exact stub model (tokens == reference, 0 compiles after the startup set).

Cost model under test = the pm0 pod fit (results/2026-12-04-pm0/m0.json): call ms = 79.12 + 0.4598 * Cp; measured
call times 198.51 / 312.01 / 550.80 ms at Cp 256 / 512 / 1024.
"""
from __future__ import annotations

import dataclasses
import itertools
import json
from types import SimpleNamespace

import pytest

from ergo_tpu.config import RuntimeConfig
from ergo_tpu.runtime import programs as pg
from ergo_tpu.runtime import worker
from ergo_tpu.runtime.engine import DEFAULT_PREFILL_CHUNK_COST_MS, plan_chunks, plan_prompt_chunks

MEASURED_MS = {256: 198.51, 512: 312.01, 1024: 550.80}       # pm0 call times (device + 10.6 ms overhead)
B2 = (1024, 256)
B3 = (1024, 256, 512)


def old_plan(n, chunks):
    """The pre-CP planner verbatim (largest chunk while it fits, then the smallest chunk >= the rest)."""
    cs = sorted(chunks)
    out, left = [], n
    while left > 0:
        if left >= cs[-1]:
            out.append((cs[-1], cs[-1]))
            left -= cs[-1]
        else:
            cp = next(c for c in cs if c >= left)
            out.append((cp, left))
            left = 0
    return out


def fit_ms(plan, cost=DEFAULT_PREFILL_CHUNK_COST_MS):
    return sum(cost[0] + cost[1] * c for c, _ in plan)


def check_invariants(n, chunks, plan):
    assert sum(nv for _, nv in plan) == n
    assert all(c in chunks for c, _ in plan)
    assert all(nv == c for c, nv in plan[:-1]), plan                  # every chunk but the last is full
    assert 0 < plan[-1][1] <= plan[-1][0]
    big = max(chunks)
    n_bulk = n // big
    assert plan[:n_bulk] == [(big, big)] * n_bulk                     # bulk chunks stay at the largest size
    tail = [c for c, _ in plan[n_bulk:]]
    assert tail == sorted(tail, reverse=True)                         # tail largest first


# ------------------------------------------------------------------------------------------------ planner
def test_default_buckets_byte_identical_to_old_planner():
    for n in itertools.chain(range(1, 3100), (8000, 8191, 30000, 32766)):
        assert plan_chunks(n, (1024,)) == old_plan(n, (1024,)), n
        assert plan_prompt_chunks(n, RuntimeConfig()) == old_plan(n, (1024,)), n


@pytest.mark.parametrize("chunks", [(32, 64), (16,), (32,), (64, 128), (512, 1024)])
def test_two_to_one_bucket_sets_keep_the_old_plan(chunks):
    """Sets whose sizes double (TINY (32, 64), ...): a split never beats the next size up under the pod cost (the fixed
    term dominates), so the plan is the old one: existing configs / tests are unchanged."""
    for n in range(1, 4 * max(chunks) + 3):
        assert plan_chunks(n, chunks) == old_plan(n, chunks), (chunks, n)


@pytest.mark.parametrize("n,want", [
    (1, [(256, 1)]), (106, [(256, 106)]), (255, [(256, 255)]), (256, [(256, 256)]),
    (257, [(256, 256), (256, 1)]), (480, [(256, 256), (256, 224)]), (512, [(256, 256), (256, 256)]),
    (513, [(1024, 513)]), (700, [(1024, 700)]), (1023, [(1024, 1023)]), (1024, [(1024, 1024)]),
    (1025, [(1024, 1024), (256, 1)]), (1280, [(1024, 1024), (256, 256)]), (1281, [(1024, 1024), (256, 256), (256, 1)]),
    (1537, [(1024, 1024), (1024, 513)]), (2048, [(1024, 1024)] * 2), (2049, [(1024, 1024)] * 2 + [(256, 1)]),
    (8000, [(1024, 1024)] * 7 + [(1024, 832)])])
def test_boundaries_256_1024(n, want):
    assert plan_chunks(n, B2) == want
    assert plan_chunks(n, tuple(reversed(B2))) == want                # order of the config list does not matter


@pytest.mark.parametrize("n,want", [
    (65, [(256, 65)]), (256, [(256, 256)]), (257, [(512, 257)]), (300, [(512, 300)]), (512, [(512, 512)]),
    (513, [(512, 512), (256, 1)]), (700, [(512, 512), (256, 188)]), (768, [(512, 512), (256, 256)]),
    (769, [(1024, 769)]), (1023, [(1024, 1023)]), (1024, [(1024, 1024)]), (1025, [(1024, 1024), (256, 1)]),
    (1300, [(1024, 1024), (512, 276)]), (1800, [(1024, 1024), (1024, 776)]),
    (2049, [(1024, 1024)] * 2 + [(256, 1)])])
def test_boundaries_256_512_1024(n, want):
    assert plan_chunks(n, B3) == want


@pytest.mark.parametrize("chunks", [B2, B3, (1024, 512), (96, 32), (96, 32, 64)])
def test_tail_plan_is_cost_minimal_brute_force(chunks):
    """Every tail r < max: the planner's cost == the minimum over ALL multisets of sizes covering r (brute force), and
    never above one chunk of the smallest size >= r (never split a tail when one bigger chunk is cheaper)."""
    cs = sorted(chunks)
    big = cs[-1]
    cost = DEFAULT_PREFILL_CHUNK_COST_MS
    for r in range(1, big):
        plan = plan_chunks(r, chunks)
        check_invariants(r, chunks, plan)
        best = min(fit_ms([(c, c) for c in combo])
                   for k in range(1, big // cs[0] + 2)
                   for combo in itertools.combinations_with_replacement(cs, k) if sum(combo) >= r)
        assert fit_ms(plan) == pytest.approx(best, abs=1e-6), (chunks, r, plan)
        one = next(c for c in cs if c >= r)
        assert fit_ms(plan) <= cost[0] + cost[1] * one + 1e-9


@pytest.mark.parametrize("chunks", [B2, B3])
def test_fit_decisions_equal_measured_decisions(chunks):
    """The affine pm0 fit picks the same tail plan as the measured per-size call times for every tail 1..1023."""
    for r in range(1, 1024):
        plan = plan_chunks(r, chunks)
        best = min(sum(MEASURED_MS[c] for c in combo)
                   for k in range(1, 5) for combo in itertools.combinations_with_replacement(sorted(chunks), k)
                   if sum(combo) >= r)
        assert sum(MEASURED_MS[c] for c, _ in plan) == pytest.approx(best, abs=1e-6), (chunks, r, plan)


def test_expected_cost_saving_by_prompt_length():
    """The A/B expectation of notes/cp256-handover.md (fit ms, one request, no queue)."""
    want = {65: (550.0, 196.8, 196.8), 106: (550.0, 196.8, 196.8), 300: (550.0, 393.7, 314.5),
            700: (550.0, 550.0, 511.4), 2000: (1099.9, 1099.9, 1099.9), 8000: (4399.6, 4399.6, 4399.6)}
    for n, (a, b, c) in want.items():
        got = tuple(round(fit_ms(plan_chunks(n, ch)), 1) for ch in ((1024,), B2, B3))
        assert got == (a, b, c), (n, got)


def test_cost_override_and_validation():
    rt = RuntimeConfig(prefill_chunks=(96, 32), prefill_chunk_cost_ms=(1.0, 1.0))
    assert plan_prompt_chunks(50, rt) == [(32, 32), (32, 18)]         # 66 < 97: split
    assert plan_prompt_chunks(70, rt) == [(96, 70)]                   # 99 > 97: one chunk
    assert plan_prompt_chunks(150, rt) == [(96, 96), (32, 32), (32, 22)]
    assert plan_prompt_chunks(50, dataclasses.replace(rt, prefill_chunk_cost_ms=DEFAULT_PREFILL_CHUNK_COST_MS)) \
        == [(96, 50)]
    assert plan_prompt_chunks(50, SimpleNamespace(prefill_chunks=(96, 32))) == [(96, 50)]   # no cost field: default
    back = RuntimeConfig.from_json(json.loads(json.dumps(rt.to_json())))
    assert back == rt and back.prefill_chunk_cost_ms == (1.0, 1.0)
    assert RuntimeConfig().prefill_chunk_cost_ms == DEFAULT_PREFILL_CHUNK_COST_MS
    import ergo_tpu.runtime.engine as eng                      # one definition (review nit): engine reads the config
    assert "(79.12, 0.4598)" not in open(eng.__file__, encoding="utf-8").read()
    for bad in ((0.0, 1.0), (-1.0, 0.5), (1.0, -0.1), (80.0, 0.0)):
        with pytest.raises(ValueError):
            plan_chunks(10, (32, 64), bad)
    with pytest.raises(ValueError):
        plan_chunks(10, ())


def test_config_validation(cfg):
    def with_rt(**rt):
        return dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, **rt))
    with_rt(prefill_chunks=(64, 32), prefill_chunk_cost_ms=(1.0, 0.01)).validate(device_count=32)
    with pytest.raises(ValueError, match="duplicate"):
        with_rt(prefill_chunks=(32, 64, 32)).validate(device_count=32)
    # ms_per_row 0 refused (review nit): every one-chunk cover would tie and the largest size would always win,
    # leaving a compiled small bucket silently unused
    for bad in ((0.0, 1.0), (1.0, -1.0), (1.0, 0.0), (1.0,)):
        with pytest.raises(ValueError, match="prefill_chunk_cost_ms"):
            with_rt(prefill_chunk_cost_ms=bad).validate(device_count=32)


# ------------------------------------------------------------------------------------------------ startup sets
HELD_OUT = [34, 480, 600, 1000, 1030, 1250, 2100, 35]                 # configs/ladder_heldout_v23.json lengths


def prod(**rt):
    return SimpleNamespace(runtime=RuntimeConfig(**rt))


def test_default_startup_and_gate_sets_unchanged():
    c = prod()
    assert pg.startup_program_keys(c) == [["decode", 1], ["decode", 16], ["prefill", 1024]]
    assert worker.serve_startup_keys(c) == []
    worker.check_serve_aot("serve", c, pg.startup_program_keys(c))
    from ergo_tpu.runtime.gates import gate_programs
    keys = gate_programs(c, {"decode_prompt_len": 64}, "decode_parity")
    assert keys == [["decode", 1], ["decode", 16], ["prefill", 1024], ["score", 1024]]


def test_bucket_startup_sets():
    """Production first ((1024, 256)): compile_startup is unchanged, serve adds prefill[256] before READY; a gate's
    keys follow its chunk plans (held-out decode set: prefill and score at 256 and 1024)."""
    from ergo_tpu.runtime.gates import gate_programs
    for chunks, extra in ((B2, [256]), (B3, [256, 512])):
        c = prod(prefill_chunks=chunks)
        assert pg.startup_program_keys(c)[-1] == ["prefill", 1024]
        assert worker.serve_startup_keys(c) == [["prefill", e] for e in extra]
        keys = pg.startup_program_keys(c) + worker.startup_extra_keys("serve", c, [])
        worker.check_serve_aot("serve", c, keys)
        with pytest.raises(ValueError, match="not compiled at startup"):
            worker.check_serve_aot("serve", c, pg.startup_program_keys(c))
        spec = {"decode_prompts": [[7] * n for n in HELD_OUT[:3]], "n_new": 4}
        got = gate_programs(c, spec, "decode_parity")
        plans = {cp for n in HELD_OUT[:3] for cp, _ in plan_chunks(n, chunks)}
        assert {a for k, a in got if k == "prefill"} == plans
    c = prod(prefill_chunks=B2)
    spec = {"decode_prompts": [[7] * n for n in HELD_OUT], "n_new": 4}
    got = gate_programs(c, spec, "decode_parity")
    assert {a for k, a in got if k == "prefill"} == {256, 1024} and {a for k, a in got if k == "score"} == {256, 1024}


def test_cp1_ladder_covers_every_tail_regime_and_split_after_bulk():
    """configs/ladder_cp256.json (cp1, pre-registered before data): L3 prefill_parity + L4 decode_parity (deferred
    oracle); prompts copied verbatim from the v2 / held-out sets (sha checked); under both arms the L3 set puts the
    new chunks at later starts (256 at 1024 / 2048) and runs split tails at start 0 AND after bulk 1024 chunks (review
    CP #1 / #2), the L4 set runs a split after bulk through the prefill program; the startup keys hold prefill AND
    score at every small size (the receipt check of the GO rule)."""
    import sys
    from pathlib import Path
    from ergo_tpu.runtime.gates import gate_programs
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "scripts"))
    import make_gate_prompts as mgp
    g = json.loads((root / "configs/ladder_cp256.json").read_text())
    l3 = json.loads((root / "configs/ladder_l3only.json").read_text())
    ho = json.loads((root / "configs/ladder_heldout_v23.json").read_text())
    assert g["steps"] == ["prefill_parity", "decode_parity"] and g["oracle"] == "defer" and g["n_new"] == 64
    assert "step_overrides" not in g and "bars" not in g                 # GATES bars unchanged (contract values)
    pre, dec = g["prefill_prompts"], g["decode_prompts"]
    assert pre[:5] == l3["prefill_prompts"] and pre[5:7] == ho["decode_prompts"][1:3]
    assert dec[:8] == ho["decode_prompts"] and dec[8:] == pre[7:9]
    assert g["_lengths"] == {"prefill_prompts": [65, 987, 1030, 2100, 70, 480, 600, 1300, 1650, 2400],
                             "decode_prompts": HELD_OUT + [1300, 1650]}
    assert g["_lengths"]["prefill_prompts"] == [len(p) for p in pre] and g["_lengths"]["decode_prompts"] ==         [len(p) for p in dec]
    assert g["_sha"] == {"prefill_prompts": mgp.ids_sha(pre), "decode_prompts": mgp.ids_sha(dec)}
    assert g["_sha_all"] == mgp.ids_sha(pre + dec)
    assert g["determinism"]["prompt"] in g["_lengths"]["prefill_prompts"] and g["determinism"]["repeats"] >= 2

    def splits_after_bulk(lens, chunks):
        return [n for n in lens if (lambda p: len(p) >= 3 and p[0] == 1024 and p[-2] < 1024)(
            [c for c, _ in plan_chunks(n, chunks)])]

    def small_starts(lens, chunks):
        out = set()
        for n in lens:
            s = 0
            for c, nv in plan_chunks(n, chunks):
                if c < 1024:
                    out.add((c, s))
                s += nv
        return out
    for chunks, small in ((B2, [256]), (B3, [256, 512])):
        c = prod(prefill_chunks=chunks)
        pl, dl = g["_lengths"]["prefill_prompts"], g["_lengths"]["decode_prompts"]
        assert splits_after_bulk(pl, chunks) and splits_after_bulk(dl, chunks), chunks
        st = small_starts(pl, chunks)
        assert {(256, 1024), (256, 2048)} <= st and any(s == 0 for _, s in st), (chunks, st)
        assert g["_chunks"][{B2: "B2", B3: "B3"}[chunks]] == {
            str(n): [list(x) for x in plan_chunks(n, chunks)] for n in sorted(set(pl + dl))}
        keys = {(k, a) for step in g["steps"] for k, a in gate_programs(c, g, step)}
        for cp in small:
            assert ("prefill", cp) in keys and ("score", cp) in keys, (chunks, cp)
    # B3's split tail 512+256 after a bulk chunk: L3 (1650) and L4 (1650) both run it
    assert [c for c, _ in plan_chunks(1650, B3)] == [1024, 512, 256]
    assert [c for c, _ in plan_chunks(1300, B2)] == [1024, 256, 256]


def test_knobs_leave_the_lowered_programs_identical(cfg, mesh):
    """The bucket list and the cost model are host-side: prefill[32] / decode lowerings are byte-identical."""
    from tests.runtime.test_prefill_interleave import with_rt
    for alt in (with_rt(cfg, prefill_chunks=(32,)), with_rt(cfg, prefill_chunks=(64, 32, 96)),
                with_rt(cfg, prefill_chunk_cost_ms=(1.0, 1.0))):
        for kind, arg in (("decode", 1), ("prefill", 32)):
            assert pg.lowered_program_text(cfg, mesh, kind, arg) == pg.lowered_program_text(alt, mesh, kind, arg)


# ------------------------------------------------------------------------------------------------ engine (stub model)
from tests.runtime.test_prefill_interleave import (collect, drive, make, prompt, ref_greedy, spy,  # noqa: E402,F401
                                                   submit)

MIXED = dict(prefill_chunks=(96, 32), prefill_chunk_cost_ms=(1.0, 1.0))   # TINY analog with tail splits
REQS = [(prompt(120, 3), 5), (prompt(10, 1), 40), (prompt(50, 9), 9), (prompt(70, 5), 13), (prompt(1, 2), 6),
        (prompt(33, 4), 8)]


def plans(log):
    out, cur = [], []
    for r in log:
        if r["op"] == "prefill":
            cur.append(r["cp"])
            if r["finalize"]:
                out.append(tuple(cur))
                cur = []
    return out


@pytest.mark.parametrize("interleave,pipelined", [(False, False), (True, False), (True, True)])
def test_engine_mixed_buckets_tokens_equal_reference(make, stub_weights, interleave, pipelined):
    """Sequential requests through the engine with chunks (96, 32) + a split-favouring cost: the dispatched chunk
    sizes are the plan's, and every greedy output == the stub reference and == the same engine at one bucket (96,)."""
    _, host = stub_weights
    outs = {}
    for name, rt in (("mixed", MIXED), ("one", dict(prefill_chunks=(96,)))):
        eng = make(interleave=interleave, pipelined=pipelined, **dict(rt))
        log, _ = spy(eng)
        got = []
        for i, (ids, n) in enumerate(REQS):
            h = submit(eng, f"{name}{i}", ids, n)
            drive(eng, [h])
            got.append(collect(h)[0])
        outs[name] = got
        want = [tuple(c for c, _ in plan_prompt_chunks(len(ids), eng.cfg.runtime)) for ids, _ in REQS]
        assert plans(log) == want
    assert plans_of_mixed_cover_all_sizes()
    assert outs["mixed"] == outs["one"]
    for (ids, n), toks in zip(REQS, outs["mixed"]):
        assert toks == ref_greedy(host, ids, min(n, 128 - len(ids)))[: len(toks)]


def plans_of_mixed_cover_all_sizes():
    rt = RuntimeConfig(**MIXED)
    ps = [plan_prompt_chunks(len(ids), rt) for ids, _ in REQS]
    return (any(len(p) > 1 and p[0][0] == 32 for p in ps)              # a split tail (50 -> 32 + 32)
            and any(p[0][0] == 96 and len(p) > 1 for p in ps)           # bulk + small tail (120 -> 96 + 32)
            and any(p == [(96, 70)] for p in ps))                       # one bigger chunk beats 3 small ones


@pytest.mark.parametrize("pipelined,budget", [(False, 1), (True, 1), (True, 2)])
def test_interleaved_concurrent_mixed_buckets_equal_solo(make, pipelined, budget):
    """LC3 interleave with mixed chunk sizes: 6 requests > 4 lanes, chunks of different sizes interleaved with decode
    calls; every output == its solo run (old scheduler, same buckets); fewest-remaining-chunks ordering counts the
    planned chunks; at most `budget` chunks between two decode calls of a live lane."""
    solo = []
    for i, (ids, n) in enumerate(REQS):
        eng = make(interleave=False, **dict(MIXED))
        h = submit(eng, f"x{i}", ids, n)
        drive(eng, [h])
        solo.append(collect(h)[0])
    eng = make(pipelined=pipelined, prefill_budget_chunks=budget, **dict(MIXED))
    log, _ = spy(eng)
    hs = [submit(eng, f"c{i}", ids, n) for i, (ids, n) in enumerate(REQS)]
    drive(eng, hs)
    assert [collect(h)[0] for h in hs] == solo
    assert {r["cp"] for r in log if r["op"] == "prefill"} == {32, 96}
    assert any(r["op"] == "prefill" and r["live"] for r in log)       # a chunk ran while a lane was live
    run = 0
    for r in log:
        if r["op"] == "prefill" and r["live"]:
            run += 1
            assert run <= budget
        elif r["op"] != "prefill":
            run = 0
    assert eng.health()["lanes_busy"] == 0 and eng.health()["prefilling"] == 0


def test_serve_mixed_buckets_zero_live_compiles(mesh, stub_weights):
    """Worker order (compile_startup + serve keys = every bucket, HBM sum, mark_ready fatal), then requests whose plans
    use every bucket, split tails included -> 0 live compiles, engine ready."""
    from ergo_tpu.runtime import compile as cmp
    from ergo_tpu.runtime.engine import Engine, Executor, SamplingParams
    from tests.runtime import stub_model as stub
    from tests.runtime.conftest import tiny_cfg
    w, host = stub_weights
    cfg = tiny_cfg(prefill_chunks=(96, 32, 64), prefill_chunk_cost_ms=(1.0, 1.0))
    progs = pg.build_programs(cfg, mesh, None, model=stub, kv=stub)
    cmp.install_compile_watch()
    try:
        state = progs.init_state()
        progs.compile_startup(w, state)
        keys = worker.serve_startup_keys(cfg)
        assert keys == [["prefill", 32], ["prefill", 64]]
        worker.compile_programs(progs, w, state, keys, cfg, mesh)
        cmp.hbm_sum_admission(progs.compiled_programs(), cfg)
        cmp.mark_ready(fail_on_live_compile=True, on_live_compile=worker.LiveCompileGuard())
        live0 = cmp.watch_state()["live_compiles"]
        ex = Executor(cfg, mesh, progs, w, state)
        del state
        eng = Engine(cfg, progs, w, None, mesh=mesh, executor=ex).start()
        try:
            used = set()
            for n in (10, 40, 70, 100, 120):
                used |= {c for c, _ in plan_prompt_chunks(n, cfg.runtime)}
                ids = prompt(n, n % 7)
                r = eng.generate(ids, SamplingParams(max_new_tokens=4, temperature=0.0))
                assert r.tokens == ref_greedy(host, ids, 4)[: len(r.tokens)]
            assert used == {32, 64, 96}
            assert cmp.watch_state()["live_compiles"] - live0 == 0, "serve made a live compile"
            assert cmp.live_compile_failure() is None and eng.health()["ready"]
        finally:
            eng.stop()
    finally:
        cmp._reset_watch_for_tests()
