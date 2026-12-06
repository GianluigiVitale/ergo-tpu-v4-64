"""Track multilane-spec (synthesis rank 5): spec lane bucket 2 at a lane-capped K (spec.k_by_lanes) + decode b2.

TINY target / TINY DSpark draft (tests/spec/spec_harness.py), launch K 4, spec.lane_buckets (1, 2), max_lanes 2,
k_by_lanes ((2, 3),): one live greedy lane runs spec_decode[1] at K4, two run spec_decode[2] at K3 (2 x 4 = 8 verify
rows). Asserted on CPU (32 fake devices):
- config: k_call / served_pairs / served_ks, () == the pre-track K choice, validate() mutants, the presets;
- tile preflight: round_up(b*(K+1), 8) of every served (K, b) is a required MXFP4 tile and validate() refuses an
  ungated one (real geometry);
- programs: only the served (K, b) pairs are startup programs; without k_by_lanes the startup set and the launch
  spec program text are the pre-track ones;
- 2-lane spec greedy tokens == solo decode[1] per lane, bitwise (oracle / random / always-wrong / real drafts);
- engine: lanes joining and leaving between calls (1 -> 2 -> 1 -> 2 live, K4 / K3 / K4 / K3), a new request on a
  reused lane (draft KV / ring isolation), pipelined and not: every request == its solo ordinary decode;
- G-S1 multi-lane gate (spec_greedy gs1_lanes 2) PASSes; spec_speed fallback arm config + the pre-registered
  MULTILANE_BARS GO rule; configs/ladder_spec_2lane.json preflights.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ergo_tpu.config import PRESET_MODES, RUNTIME_PRESETS, Config, ModelConfig, RuntimeConfig, SpecConfig, \
    apply_runtime_preset
from ergo_tpu.runtime import observe
from ergo_tpu.runtime import programs as pg
from ergo_tpu.runtime.engine import Engine
from ergo_tpu.runtime.engine_api import GenerationRequest
from tests.model.helpers import make_mesh
from tests.spec import spec_harness as H

ROOT = Path(__file__).resolve().parents[2]
FIX = Path(__file__).resolve().parents[1] / "fixtures" / "dspark"
ML = {"lane_buckets": (1, 2), "max_lanes": 2, "k_by_lanes": ((2, 3),)}
# (prompt length, offset, max_new): A runs to S_max (88 tokens), B / C are short and leave / join mid-generation
REQS = {"A": (41, 20, 128), "B": (30, 7, 40), "C": (12, 33, 24)}


def _ids(name):
    n, off, _ = REQS[name]
    return H.prompt(n, off=off, step=(off % 11) + 3)


@pytest.fixture(scope="module")
def M(tmp_path_factory):
    cfg = H.make_cfg(spec_extra=ML, decode_lane_buckets=(1, 2, 4))
    mesh = make_mesh(cfg)
    st = H.target_state(str(tmp_path_factory.mktemp("ml_t")))
    ds = H.draft_state(str(tmp_path_factory.mktemp("ml_d")))
    w = H.weights(cfg, mesh, st, ds)
    special = H.special_mask(cfg)
    hook = pg.build_programs(cfg, mesh, special, spec_draft_hook=H.table_hook, admit=False)
    prod = pg.build_programs(cfg, mesh, special, admit=False)
    refs = {}
    for name, (n, _, max_new) in REQS.items():     # solo ordinary decode[1], max_new capped as Engine._prefill
        refs[name] = H.run_request(hook, cfg, mesh, w, _ids(name), max_new=min(max_new, cfg.runtime.max_seq - n),
                                   spec=False)[0]
    assert refs["A"].reason == 2 and len(refs["B"].tokens) == 40 and len(refs["C"].tokens) == 24
    return dict(cfg=cfg, mesh=mesh, w=w, special=special, hook=hook, prod=prod, refs=refs)


# ------------------------------------------------------------------------------------------------ config
def test_k_by_lanes_config_and_served_pairs():
    sp = SpecConfig.from_json({"enabled": True, "k": 4, "lane_buckets": [1, 2], "max_lanes": 2,
                               "k_by_lanes": [[2, 3]]})
    assert sp.k_by_lanes == ((2, 3),) and SpecConfig.from_json(sp.to_json()) == sp
    assert sp.k_cap(1) is None and sp.k_cap(2) == 3
    assert sp.k_call(1, 10) == 4 and sp.k_call(2, 10) == 3
    assert sp.served_pairs() == ((3, 2), (4, 1)) and sp.served_ks() == (3, 4) and sp.all_ks() == (4,)
    # with K by context: the longest live lane picks the K row first, then the bucket cap
    kc = dataclasses.replace(sp, k=5, k_by_ctx=((50, 7), (64, 5), (88, 2)))
    assert [kc.k_call(1, c) for c in (40, 60, 80, 100)] == [7, 5, 2, 2]
    assert [kc.k_call(2, c) for c in (40, 60, 80, 100)] == [3, 3, 2, 2]
    assert kc.served_pairs() == ((2, 1), (2, 2), (3, 2), (5, 1), (7, 1))
    # () = the pre-track choice: every K of the table x every lane bucket
    pre = dataclasses.replace(kc, k_by_lanes=())
    assert pre.served_pairs() == tuple(sorted((k, b) for k in pre.all_ks() for b in pre.lane_buckets))
    assert pre.served_ks() == pre.all_ks() and all(pre.k_call(2, c) == pre.k_at(c) for c in (40, 60, 80, 100))
    assert SpecConfig().k_by_lanes == () and SpecConfig().served_pairs() == ((4, 1),)


@pytest.mark.parametrize("kw,msg", [
    ({"k_by_lanes": ((3, 3),)}, "k_by_lanes"),                         # b not a spec lane bucket
    ({"k_by_lanes": ((1, 3),)}, "k_by_lanes"),                         # the solo bucket keeps the K table
    ({"k_by_lanes": ((2, 0),)}, "k_by_lanes"),
    ({"k_by_lanes": ((2, 8),)}, "k_by_lanes"),                         # > SPEC_MAX_K
    ({"lane_buckets": (1, 2, 4), "max_lanes": 4, "k_by_lanes": ((4, 1), (2, 3))}, "k_by_lanes"),   # unsorted
    ({"collective_table": (("spec_round", (("all-gather", 6),)),)}, "collective_table"),
])
def test_k_by_lanes_validate_mutants(kw, msg):
    good = H.make_cfg(spec_extra=ML, decode_lane_buckets=(1, 2, 4))
    bad = dataclasses.replace(good, spec=dataclasses.replace(good.spec, **kw))
    with pytest.raises(ValueError, match=msg):
        bad.validate(device_count=32)


def test_presets_and_spec_2lane_file():
    assert RUNTIME_PRESETS["serve-spec-2lane"]["decode_lane_buckets"] == (1, 2, 5, 8, 16)
    assert RUNTIME_PRESETS["serve-buckets"]["decode_lane_buckets"] == (1, 5, 8, 16)       # default serving unchanged
    assert RuntimeConfig().decode_lane_buckets == (1, 16) and SpecConfig().lane_buckets == (1,)
    out = apply_runtime_preset({}, "serve-spec-2lane", "serve")
    assert out["decode_lane_buckets"] == [1, 2, 5, 8, 16]
    for mode in ("gate:ladder", "gate:spec_greedy"):
        assert mode not in PRESET_MODES["serve-spec-2lane"]
        with pytest.raises(ValueError):
            apply_runtime_preset({}, "serve-spec-2lane", mode)
    d = json.loads((ROOT / "configs" / "spec_2lane.json").read_text())
    kctx = json.loads((ROOT / "configs" / "spec_kctx.json").read_text())
    assert {k: v for k, v in d.items() if k in kctx} == kctx          # the GO'd K-by-context preset + the 2 lanes
    sp = SpecConfig.from_json(d)
    assert sp.lane_buckets == (1, 2) and sp.max_lanes == 2 and sp.k_by_lanes == ((2, 3),)
    assert sp.served_pairs() == ((3, 2), (4, 1), (5, 1))
    assert all(b * (k + 1) <= 8 for k, b in sp.served_pairs())         # every verify block in one m=8 row tile


def _real(hf, **spec):
    return Config.load(hf, spec={"enabled": True, **spec}, draft_hf_config=FIX / "config.json",
                       local_ring_slack=128, **apply_runtime_preset({}, "serve-spec-2lane", "serve"))


def test_tile_preflight_on_verify_rows(repo_root):
    from ergo_tpu.kernels.mxfp4.configs import missing_tiles, required_tile_keys
    mk = lambda **kw: Config(ModelConfig(), RuntimeConfig(), spec=SpecConfig(enabled=True, k=4, **kw))  # noqa: E731
    base = Config(ModelConfig(), RuntimeConfig())
    assert required_tile_keys(mk()) == required_tile_keys(base)        # b1 verify (5 rows) -> m=8, already there
    keys = {m for m, _, _ in required_tile_keys(mk(lane_buckets=(1, 4), max_lanes=4, k_by_lanes=((4, 4),)))}
    assert 24 in keys and 24 not in {m for m, _, _ in required_tile_keys(base)}      # 4 x 5 = 20 -> m=24
    assert {m for m, _, _ in missing_tiles(mk(lane_buckets=(1, 4), max_lanes=4, k_by_lanes=((4, 4),)))} == {24}
    assert missing_tiles(mk(lane_buckets=(1, 2), max_lanes=2, k_by_lanes=((2, 3),))) == []
    # validate() (real geometry, pallas MoE): the 2-lane preset passes, an ungated verify block is refused
    p = repo_root / "fixtures" / "tokenizer" / "config.json"
    if not p.is_file():
        pytest.skip("fixtures/tokenizer/config.json (gitignored real Ergo config) not present")
    d = json.loads((ROOT / "configs" / "spec_2lane.json").read_text())
    _real(p, **{k: v for k, v in d.items() if k != "enabled"}).validate(device_count=32)
    with pytest.raises(ValueError, match=r"verify rows round_up\(b\*\(K\+1\), 8\) = \[24\]"):
        _real(p, k=4, lane_buckets=[1, 4], max_lanes=4, k_by_lanes=[[4, 4]]).validate(device_count=32)


# ------------------------------------------------------------------------------------------------ programs
def test_startup_set_is_the_served_pairs(M):
    cfg, mesh, w = M["cfg"], M["mesh"], M["w"]
    progs = pg.build_programs(cfg, mesh, M["special"], admit=False)
    assert set(progs.spec_decode_k) == {3} and set(progs.spec_decode_k[3]) == {2}
    st = progs.init_state()
    progs.compile_startup(w, st)
    names = {n for n in progs.compiled_programs() if n.startswith("spec_decode")}
    assert names == {"spec_decode_b1_k4", "spec_decode_b2_k3"}, names                 # no dead b2 K4 program
    assert {"decode_b1", "decode_b2", "decode_b4"} <= set(progs.compiled_programs())
    with pytest.raises(ValueError, match="not a served K"):
        progs.spec_program(5, 2)
    # without k_by_lanes: the pre-track startup set (every K x every bucket) and the same launch program text
    cfg0 = dataclasses.replace(cfg, spec=dataclasses.replace(cfg.spec, k_by_lanes=()))
    cfg0.validate(device_count=32)
    p0 = pg.build_programs(cfg0, mesh, M["special"], admit=False)
    assert p0.spec_decode_k == {}
    p0.compile_startup(w, p0.init_state())
    assert {n for n in p0.compiled_programs() if n.startswith("spec_decode")} == {"spec_decode_b1_k4",
                                                                                   "spec_decode_b2_k4"}
    t = lambda p, c: p.spec_decode[1].lower(w, st, pg.abstract_spec_input(c, mesh, 1)).as_text()  # noqa: E731
    assert t(p0, cfg0) == t(progs, cfg)


def _run2(M, reqs, k, arg=None, progs=None):
    """reqs [(lane, ids, max_new)] live together in spec_decode[2] at K = k until every lane finished."""
    cfg, mesh, w = M["cfg"], M["mesh"], M["w"]
    progs = progs or M["hook"]
    st = progs.init_state()
    res, fin = {}, {}
    for lane, ids, max_new in reqs:
        st, tok, f, reason = H.prefill(progs, cfg, mesh, w, st, ids, lane, max_new=max_new)
        res[lane], fin[lane] = H.Result([tok], reason), f
    lanes = [lane for lane, _, _ in reqs]
    for _ in range(200):
        if all(fin.values()):
            break
        inp = pg.make_spec_decode_input(mesh, cfg, lanes=lanes, n_rounds=cfg.spec.rounds_per_call)
        st, o = progs.spec_program(k, 2)(*((w, st, inp) if arg is None else (w, st, inp, arg)))
        assert bool(pg.read_replicated(o.health))
        stats = pg.read_replicated(o.spec_stats)
        assert stats.shape == (cfg.runtime.batch_lanes, k + 1)
        counts, rows = pg.read_replicated(o.counts), pg.read_replicated(o.tokens)
        fins, reasons = pg.read_replicated(o.finished), pg.read_replicated(o.finish_reason)
        for lane in lanes:
            c = int(counts[lane])
            if fin[lane]:
                assert c == 0
                continue
            res[lane].tokens += [int(t) for t in rows[lane][:c]]
            res[lane].stats = stats[lane] + (0 if res[lane].stats is None else res[lane].stats)
            fin[lane], res[lane].reason = bool(fins[lane]), int(reasons[lane])
    assert all(fin.values())
    return res


@pytest.mark.parametrize("mode", ["oracle", "random", "wrong", "real"])
def test_two_lane_spec_k3_equals_solo_decode_bitwise(M, mode):
    cfg, mesh, refs = M["cfg"], M["mesh"], M["refs"]
    a, b = _ids("A"), _ids("B")
    seqs = {0: a + refs["A"].tokens, 1: b + refs["B"].tokens}
    arg = {"oracle": lambda: H.hook_arg(cfg, mesh, 1, H.oracle_table(cfg, seqs)),
           "wrong": lambda: H.hook_arg(cfg, mesh, 1, H.oracle_table(cfg, seqs, shift=1)),
           "random": lambda: H.hook_arg(cfg, mesh, 1, H.oracle_table(cfg, {}, rand_seed=11)),
           "real": lambda: H.hook_arg(cfg, mesh, 0)}[mode]()
    S_max = cfg.runtime.max_seq
    got = _run2(M, [(0, a, min(128, S_max - len(a))), (1, b, 40)], 3, arg)       # the refs' (engine-capped) max_new
    assert got[0].tokens == refs["A"].tokens and got[0].reason == refs["A"].reason
    assert got[1].tokens == refs["B"].tokens and got[1].reason == refs["B"].reason      # B leaves mid-run
    if mode == "oracle":
        assert got[0].stats[3] >= got[0].stats.sum() - 1                 # tau = K = 3 but the S_max cut round
    if mode == "wrong":
        assert got[0].stats[0] == got[0].stats.sum() and got[1].stats[0] == got[1].stats.sum()


# ------------------------------------------------------------------------------------------------ engine
def _engine(M, cfg=None, pipelined=False, rand_seed=None):
    cfg = cfg or M["cfg"]
    progs = M["hook"] if rand_seed is not None else M["prod"]
    eng = Engine(cfg, progs, M["w"], None, mesh=M["mesh"], pipelined=pipelined, metrics=observe.Metrics())
    cmds = []
    run = eng.executor.run
    arg = H.hook_arg(cfg, M["mesh"], 1, H.oracle_table(cfg, {}, rand_seed=rand_seed)) if rand_seed is not None \
        else None

    def spy(cmd):
        cmds.append(dict(cmd, live=sum(h is not None for h in eng.lanes)))
        if arg is None or cmd["op"] != "spec_decode":
            return run(cmd)
        ex = eng.executor
        inp = pg.make_spec_decode_input(ex.mesh, ex.cfg, lanes=cmd["lanes"], n_rounds=int(cmd["n_rounds"]),
                                        cancel=cmd.get("cancel") or ())
        ex.state, out = ex.programs.spec_program(cmd.get("k"), int(cmd["b"]))(ex.weights, ex.state, inp, arg)
        return out
    eng.executor.run = spy
    return eng, cmds


def _collect(h):
    toks, last = [], None
    while not h._q.empty():
        ev = h._q.get()
        toks.extend(ev.token_ids)
        last = ev
    assert last is not None and last.finished and last.error is None
    return toks


def _lane_of(eng, h):
    return next(i for i, x in enumerate(eng.lanes) if x is h)


@pytest.mark.parametrize("mode,pipelined", [("prod", False), ("prod", True), ("random", False)])
def test_engine_lanes_join_and_leave(M, mode, pipelined):
    """A alone (spec b1 K4) -> B joins (spec b2 K3) -> B leaves (b1 K4) -> C joins on B's freed lane (b2 K3, lane
    reuse: draft KV / ring rows of B must not leak into C) -> C leaves -> A to S_max. Every request == solo decode."""
    eng, cmds = _engine(M, pipelined=pipelined, rand_seed=None if mode == "prod" else 5)
    ha = eng.submit(GenerationRequest("A", tuple(_ids("A")), REQS["A"][2], temperature=0.0))
    for _ in range(2):
        eng.step()
    hb = eng.submit(GenerationRequest("B", tuple(_ids("B")), REQS["B"][2], temperature=0.0))
    eng.step()
    lane_b = _lane_of(eng, hb)
    for _ in range(100):
        if hb.done.is_set():
            break
        eng.step()
    assert hb.done.is_set() and not ha.done.is_set()
    eng.step()                                         # B's lane is freed (pipelined: read one call late)
    eng.step()
    hc = eng.submit(GenerationRequest("C", tuple(_ids("C")), REQS["C"][2], temperature=0.0))
    eng.step()
    assert _lane_of(eng, hc) == lane_b                 # C reuses B's lane
    for _ in range(200):
        if ha.done.is_set() and hc.done.is_set():
            break
        eng.step()
    assert ha.done.is_set() and hc.done.is_set()
    for name, h in (("A", ha), ("B", hb), ("C", hc)):
        assert _collect(h) == M["refs"][name].tokens, name
    spec = [c for c in cmds if c["op"] == "spec_decode"]
    assert not [c for c in cmds if c["op"] == "decode"]                # <= max_lanes greedy lanes: always spec
    assert all(c["k"] == (3 if c["b"] == 2 else 4) for c in spec)
    seq = [c["b"] for i, c in enumerate(spec) if i == 0 or spec[i - 1]["b"] != c["b"]]
    assert seq[:4] == [1, 2, 1, 2], seq                                 # join, leave, join again
    assert all(c["b"] == 2 and len(c["lanes"]) == 2 for c in spec if c["live"] == 2)
    assert eng.metrics.get("ergo_spec_calls_by_k_total", k=3) == sum(c["b"] == 2 for c in spec) > 0
    assert eng.bucket_calls.get(2, [0])[0] > 0


def test_engine_three_lanes_fall_back_to_decode_b4_and_sampling_to_decode_b2(M):
    """> max_lanes live -> ordinary decode (bucket 4); a sampling lane among 2 -> decode[2] (the preset's b2)."""
    eng, cmds = _engine(M)
    hs = [eng.submit(GenerationRequest(n, tuple(_ids(n)), REQS[n][2], temperature=0.0)) for n in ("A", "B", "C")]
    for _ in range(3):
        eng.step()
    assert cmds[-1]["op"] == "decode" and cmds[-1]["b"] == 4
    for _ in range(300):
        if all(h.done.is_set() for h in hs):
            break
        eng.step()
    for n, h in zip(("A", "B", "C"), hs):
        assert _collect(h) == M["refs"][n].tokens, n
    eng2, cmds2 = _engine(M)
    eng2.submit(GenerationRequest("A", tuple(_ids("A")), 128, temperature=0.0))
    eng2.submit(GenerationRequest("S", tuple(_ids("B")), 40, temperature=0.8, top_p=0.9, seed=3))
    for _ in range(3):
        eng2.step()
    assert cmds2[-1]["op"] == "decode" and cmds2[-1]["b"] == 2


def _interleave_cfg(M):
    rt = M["cfg"].runtime
    return dataclasses.replace(M["cfg"], runtime=dataclasses.replace(rt, prefill_interleave=True,
                                                                    prefill_aging_s=1e9))


D_IDS = H.prompt(80, off=5, step=6)        # 80 tokens = 2 prefill chunks (64 + 16) with prefill_chunks (32, 64)


def _lane_hash(eng, lane):
    """sha256 of lane `lane` of every target KV + DSpark draft-context leaf (lane axis 1: [C, B, ...])."""
    import hashlib

    import jax
    st = eng.executor.state
    hs = hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves((st.kv, st.dkv)):
        hs.update(np.ascontiguousarray(np.asarray(leaf)[:, lane]).tobytes())
    return hs.hexdigest()


def _guard_reserved_lanes(eng):
    """Wrap the executor: around every decode / spec_decode call made while a lane is mid-prefill (reserved, live=False
    on device), hash that lane's KV + draft context before and after; returns the list of (op, lane, same) checks.
    This is the production write mask under test (forward.py write = live, verify valid = live & pos < S,
    context_update_decode / write_rows masked by live), on the real TINY programs."""
    checks = []
    run = eng.executor.run

    def f(cmd):
        if cmd["op"] == "prefill" or not eng._jobs:
            return run(cmd)
        lanes = sorted(eng._jobs)
        before = {i: _lane_hash(eng, i) for i in lanes}
        out = run(cmd)
        checks.extend((cmd["op"], i, _lane_hash(eng, i) == before[i]) for i in lanes)
        return out
    eng.executor.run = f
    return checks


@pytest.mark.parametrize("pipelined", [False, True])
def test_engine_interleaved_prefill_with_spec_lane(M, pipelined):
    """LC3+ (runtime.prefill_interleave) on the real TINY target + DSpark draft: A spec-decodes (b1) while D's 2-chunk
    prompt is admitted one chunk per call, a spec_decode call between D's chunks (D's lane reserved, live=False on
    device: no verify-KV / draft-context write). A and D == solo ordinary decode, bitwise."""
    eng, cmds = _engine(M, cfg=_interleave_cfg(M), pipelined=pipelined)
    checks = _guard_reserved_lanes(eng)
    d_ref = H.run_request(M["hook"], M["cfg"], M["mesh"], M["w"], D_IDS, max_new=16, spec=False)[0]
    ha = eng.submit(GenerationRequest("A", tuple(_ids("A")), REQS["A"][2], temperature=0.0))
    eng.step()
    hd = eng.submit(GenerationRequest("D", tuple(D_IDS), 16, temperature=0.0))
    for _ in range(300):
        if ha.done.is_set() and hd.done.is_set():
            break
        eng.step()
    assert _collect(ha) == M["refs"]["A"].tokens and _collect(hd) == d_ref.tokens
    ops = [(c["op"], c.get("b"), c["input"]["finalize"] if c["op"] == "prefill" else None) for c in cmds]
    i = ops.index(("prefill", None, False), 1)                      # D's first chunk (after A's prefill)
    assert ops[i + 1] == ("spec_decode", 1, None) and ops[i + 2] == ("prefill", None, True), ops[: i + 4]
    assert ops[i + 3] == ("spec_decode", 2, None)                    # D joins: 2 lanes x K3
    # review fix: the spec_decode call between D's chunks left D's partial KV / draft context bit-identical
    assert checks and all(same for _, _, same in checks) and {op for op, _, _ in checks} == {"spec_decode"}, checks


def test_engine_interleaved_prefill_reserved_lane_rides_decode_b4(M):
    """LC3+: A, B, C live (decode[4], over max_lanes) while D's 2-chunk prompt is admitted on lane 3: the decode[4]
    call between D's chunks carries lane 3 as a padding lane with live=False on device (KV write = live, DSpark
    context_update_decode masked by live). Every request == solo ordinary decode, bitwise."""
    eng, cmds = _engine(M, cfg=_interleave_cfg(M))
    jobs_at = []
    run = eng.executor.run

    def spy(cmd):
        jobs_at.append(sorted(eng._jobs))
        return run(cmd)
    eng.executor.run = spy
    # review fix: first a round on all 4 lanes (W3, a 41-token prompt, on lane 3), so D's lane later holds a stale
    # device pos (45) inside D's prompt positions: a decode call must still leave D's partial KV untouched
    ws = [eng.submit(GenerationRequest(f"W{i}", tuple(_ids(n)), 4, temperature=0.0))
          for i, n in enumerate(("C", "B", "C", "A"))]
    for _ in range(100):
        if all(h.done.is_set() for h in ws):
            break
        eng.step()
    assert all(h.done.is_set() for h in ws) and all(x is None for x in eng.lanes) and not eng._jobs
    st_pos = np.asarray(eng.executor.state.pos)
    assert int(st_pos[3]) > 0                                        # stale pos of W3 on lane 3
    checks = _guard_reserved_lanes(eng)
    del cmds[:], jobs_at[:]
    d_ref = H.run_request(M["hook"], M["cfg"], M["mesh"], M["w"], D_IDS, max_new=16, spec=False)[0]
    hs = {n: eng.submit(GenerationRequest(n, tuple(_ids(n)), REQS[n][2], temperature=0.0)) for n in ("A", "B", "C")}
    for _ in range(3):                                               # one 1-chunk prompt per step (budget 1)
        eng.step()
    assert cmds[-1]["op"] == "decode" and cmds[-1]["b"] == 4 and cmds[-1]["live"] == 3
    hs["D"] = eng.submit(GenerationRequest("D", tuple(D_IDS), 16, temperature=0.0))
    for _ in range(300):
        if all(h.done.is_set() for h in hs.values()):
            break
        eng.step()
    for n in ("A", "B", "C"):
        assert _collect(hs[n]) == M["refs"][n].tokens, n
    assert _collect(hs["D"]) == d_ref.tokens
    padded = [c for c, j in zip(cmds, jobs_at) if c["op"] == "decode" and set(j) & set(c["lanes"])]
    assert padded and all(c["b"] == 4 for c in padded)
    assert checks and all(same for _, _, same in checks), checks    # lane 3 KV + draft context untouched


# ------------------------------------------------------------------------------------------------ gates
def test_gs1_multilane_gate_passes(M):
    from ergo_tpu.runtime.engine import Executor
    from ergo_tpu.runtime.worker import load_gate
    cfg, mesh, w = M["cfg"], M["mesh"], M["w"]
    progs = pg.build_programs(cfg, mesh, M["special"], admit=False)
    ex = Executor(cfg, mesh, progs, w)
    progs.compile_startup(w, ex.state)
    prompts = [H.prompt(20, off=3, step=5), H.prompt(33, off=12, step=7), H.prompt(41, off=29, step=4)]
    gate = {"spec_prompts": prompts, "n_new": 40, "gs3_every": 9, "gs3_count": 3, "gs1_lanes": 2}
    ctx = dict(cfg=cfg, mesh=mesh, weights=w, programs=progs, executor=ex, rank=0, num_processes=1,
               run={"run_id": "t", "gate": gate, "spec": {"enabled": True}}, receipt=None, mask=M["special"],
               channel=None)
    r = load_gate("spec_greedy").run_gate(ctx)
    assert r["status"] == "PASS", (r.get("invalid_reasons"), r.get("gs1"))
    assert r["spec_lanes"] == 2 and set(r["k_calls"]) == {"3"}           # 2 lanes x K3 (the last prompt alone in b2)
    assert [e["n_gen"] for e in r["per_prompt"]] == [40, 40, 40] and r["gs1"]["pooled"]["bad"] == 0
    fr = [e["free_running"] for e in r["per_prompt"]]      # report-only in the gate (DR#14); the S3 test's criterion
    assert all(f["identical"] or f["class_at_divergence"] in ("agree", "near_tie") for f in fr), fr
    with pytest.raises(ValueError, match="gs1_lanes"):
        load_gate("spec_greedy").run_gate(dict(ctx, run=dict(ctx["run"], gate=dict(gate, gs1_lanes=4))))


def _speed_mod():
    spec = importlib.util.spec_from_file_location("spec_speed_ml", ROOT / "scripts" / "tpu" / "spec_speed.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_spec_speed_2lane_config_and_go_rule():
    m = _speed_mod()
    raw = json.loads((ROOT / "configs" / "ladder_spec_2lane.json").read_text())
    assert raw["steps"] == ["spec_greedy", "spec_speed"] and raw["gs1_lanes"] == 2 and raw["spec_lanes"] == [2]
    sc = SpecConfig.from_json(json.loads((ROOT / "configs" / "spec_2lane.json").read_text()))
    rt = RuntimeConfig(decode_lane_buckets=(1, 2, 5, 8, 16))
    sp = m.resolve(raw, rt, sc)
    assert sp["fallback_b"] == 5 and sp["spec_lanes"] == [2] and sp["ks"] == [5]
    assert sc.k_call(2, max(len(p) for p in raw["speed_prompts"]["2k"])) == 3
    cfg = Config(ModelConfig(), rt, spec=sc)
    keys = m.startup_programs(cfg, raw)
    assert ["decode", 2] in keys and ["decode", 5] in keys
    for bad in (2, 4, 3):                    # <= b, not a decode bucket, not a decode bucket
        with pytest.raises(ValueError, match="fallback_b"):
            m.resolve(dict(raw, fallback_b=bad), rt, sc)
    # the pre-registered GO rule (report only)
    assert m.MULTILANE_BARS == {"vs_decode_b": 1.2, "vs_fallback": 1.5, "decode_b_vs_fallback": 1.05}
    row = {"K": 3, "speedup": 1.9, "speedup_paired_q25": 1.7, "speedup_vs_fallback": 2.3, "A_vs_fallback": 1.2,
           "B_tok_s": 150.0, "A_tok_s": 79.0, "F_tok_s": 65.0, "L": 2.7, "break_even_L_wall": 1.5}
    g = {"b": 2, "status": "PASS", "prompts": raw["speed_prompts"]["2k"]}
    e = m.multilane_go(g, {"rows": [row]}, sc)
    assert e["go"] is True and e["g1"] and e["g2"] and e["g3"] and e["decode_b_keep"] is True
    assert m.multilane_go(g, {"rows": [dict(row, speedup_vs_fallback=1.4)]}, sc)["go"] is False
    assert m.multilane_go(g, {"rows": [dict(row, speedup=1.19)]}, sc)["go"] is False
    assert m.multilane_go(g, {"rows": [dict(row, speedup_paired_q25=0.98)]}, sc)["g1"] is False
    assert m.multilane_go(g, {"rows": [dict(row, A_vs_fallback=1.01)]}, sc)["decode_b_keep"] is False
    assert m.multilane_go(dict(g, status="FAIL"), {"rows": [row]}, sc)["go"] is None
    assert m.multilane_go(g, {"rows": [dict(row, speedup_vs_fallback=None)]}, sc)["go"] is None


# ------------------------------------------------------------------------------------------------ review fixes
# (multilane-spec-review-fixes) 1. the ml2 TPU launch must start the serve-spec-2lane decode set, so the GO rule's
# HBM SUM item (5 decode + 3 spec) is observable; 2. a b2 spec call backs off against a per-bucket break-even
# (spec.break_even_by_lanes), never silently against the b1 table, and the GO rule checks that table (G3).
def _launch_buckets(text):
    import re
    found = re.findall(r'\\?"decode_lane_buckets\\?":\s*\[([0-9,\s]+)\]', text)
    assert found, "no decode_lane_buckets in the launch text"
    return {tuple(int(x) for x in f.split(",")) for f in found}


def test_ml2_launch_starts_the_serve_preset_decode_set():
    want = tuple(RUNTIME_PRESETS["serve-spec-2lane"]["decode_lane_buckets"])
    doc = json.loads((ROOT / "configs" / "ladder_spec_2lane.json").read_text())["_doc"]
    assert _launch_buckets(doc) == {want}          # (the handover note with the launch line is unpublished)
    # the resident set the GO rule names: every preset decode bucket + every served spec pair is a startup program
    sc = SpecConfig.from_json(json.loads((ROOT / "configs" / "spec_2lane.json").read_text()))
    keys = pg.startup_program_keys(Config(ModelConfig(), RuntimeConfig(decode_lane_buckets=want), spec=sc))
    assert [b for k, b in keys if k == "decode"] == list(want) and len(sc.served_pairs()) == 3


def test_break_even_by_lanes_config():
    d = json.loads((ROOT / "configs" / "spec_2lane.json").read_text())
    sp = SpecConfig.from_json(dict(d, break_even_by_lanes=[[2, [[4096, 1.9], [32768, 2.1]]]]))
    assert sp.break_even_by_lanes == ((2, ((4096, 1.9), (32768, 2.1))),)
    assert SpecConfig.from_json(json.loads(json.dumps(sp.to_json()))) == sp
    assert sp.break_even_at(2000) == sp.break_even_at(2000, 1) == 1.649          # b1: the measured b1 table
    assert sp.break_even_at(2000, 2) == 1.9 and sp.break_even_at(9000, 2) == 2.1
    assert sp.break_even_at(1 << 20, 2) == 2.1
    assert SpecConfig().break_even_by_lanes == () and SpecConfig(break_even=((10, 1.5),)).break_even_at(5, 2) == 1.5
    shipped = SpecConfig.from_json(d)                  # the preset records the b2 table explicitly
    assert dict(shipped.break_even_by_lanes)[2] and shipped.break_even_at(2000, 2) >= shipped.break_even_at(2000, 1)


@pytest.mark.parametrize("kw,msg", [
    ({"break_even": ((1 << 20, 1.6),)}, "break_even_by_lanes"),                 # b2 auto-off off the b1 table
    ({"break_even_by_lanes": ((1, ((100, 1.0),)),)}, "break_even_by_lanes"),    # solo bucket: use break_even
    ({"break_even_by_lanes": ((3, ((100, 1.0),)),)}, "break_even_by_lanes"),    # not a lane bucket
    ({"break_even_by_lanes": ((2, ()),)}, "break_even_by_lanes"),               # empty table
    ({"break_even_by_lanes": ((2, ((100, -1.0),)),)}, "break_even_by_lanes"),
    ({"break_even_by_lanes": ((2, ((100, 1.0), (50, 1.0))),)}, "break_even_by_lanes"),
])
def test_break_even_by_lanes_validate_mutants(kw, msg):
    good = H.make_cfg(spec_extra=ML, decode_lane_buckets=(1, 2, 4))
    good.validate(device_count=32)                    # no auto-off at all: no per-bucket table needed
    ok = dataclasses.replace(good, spec=dataclasses.replace(
        good.spec, break_even=((1 << 20, 1.6),), break_even_by_lanes=((2, ((1 << 20, 2.0),)),)))
    ok.validate(device_count=32)
    bad = dataclasses.replace(good, spec=dataclasses.replace(good.spec, **kw))
    with pytest.raises(ValueError, match=msg):
        bad.validate(device_count=32)


def test_engine_b2_backoff_uses_the_bucket_table(M):
    """Per-lane EMA of L 2.0 (K3 rows, 4 rounds of tau 1): above the b1 break-even 1.649, below a b2 table 2.5. A b2
    call backs the lanes off; the same stats in a b1 call do not (pre-fix: the b2 call used the b1 table)."""
    from ergo_tpu.runtime.engine import _Pending
    sp = dataclasses.replace(M["cfg"].spec, break_even=((1 << 20, 1.649),), backoff_calls=3, ema_alpha=1.0,
                             break_even_by_lanes=((2, ((1 << 20, 2.5),)),))
    cfg = dataclasses.replace(M["cfg"], spec=sp)
    cfg.validate(device_count=32)
    eng, _ = _engine(M, cfg)
    st = np.zeros((cfg.runtime.batch_lanes, 4), np.int32)
    st[0, 1] = st[1, 1] = 4
    counts = np.zeros(cfg.runtime.batch_lanes, np.int32)
    counts[:2] = 8
    assert observe.spec_stats_summary(st[0])["L"] == pytest.approx(2.0)
    p1 = _Pending(out=None, snapshot={0: object()}, t_dispatch=0.0, b=1, op="spec_decode", ctx={0: 50}, k=3)
    eng._spec_account(p1, counts, st, 4)
    assert eng._spec_backoff[0] == 0 and not eng.metrics.get("ergo_spec_backoff_total")
    p2 = _Pending(out=None, snapshot={0: object(), 1: object()}, t_dispatch=0.0, b=2, op="spec_decode",
                  ctx={0: 50, 1: 40}, k=3)
    eng._spec_account(p2, counts, st, 4)
    assert eng._spec_backoff[0] == 3 and eng._spec_backoff[1] == 3 and eng.metrics.get("ergo_spec_backoff_total") == 2


def test_spec_speed_b2_break_even_is_per_lane_and_g3():
    """break_even_L_wall of a b-lane group = B ms per round / (A aggregate ms per token x b): decode[2] step 20 ms
    (2 tokens: 10 ms per token), spec_decode[2] round 30 ms -> per-lane break-even 1.5 (pre-fix: 3.0). G3 = measured
    <= spec.break_even_at(ctx, b); a miss gives the pre-registered record value (rounded UP to 3 dp)."""
    m = _speed_mod()
    hist = np.array([0, 8, 0, 0])                    # 2 lanes x 4 rounds of tau 1 -> L 2.0 per lane
    sa = [{"rep": r, "wall_ms": 20.0 * 8, "tokens": 16, "calls": 1, "loop_ms": 0.0, "rounds": 0} for r in range(3)]
    sb = [{"rep": r, "wall_ms": 30.0 * 4, "tokens": 16, "calls": 1, "loop_ms": 0.0, "rounds": 4, "hist": hist}
          for r in range(3)]
    group = {"name": "2k/b2", "b": 2, "prompts": [[1] * 2000],
             "arms": [{"name": "A", "kind": "A", "K": None, "lanes": [0, 1], "samples": sa, "divergence": []},
                      {"name": "B3", "kind": "B", "K": 3, "lanes": [2, 3], "samples": sb, "divergence": []}]}
    tab = m.group_table(group, {"slope_rounds": [], "slope_steps": [], "spec_off_ref_ms": 22.27,
                                 "prefix_rule": m.DEFAULTS["prefix_rule"]})
    row = next(r for r in tab["rows"] if r["K"] == 3)
    assert row["L"] == pytest.approx(2.0) and row["speedup"] == pytest.approx(10.0 / 7.5)
    assert row["break_even_L_wall"] == pytest.approx(1.5)
    shipped = json.loads((ROOT / "configs" / "spec_2lane.json").read_text())
    assert dict(SpecConfig.from_json(shipped).break_even_by_lanes)[2][0] == (4096, 1.786)   # ml2p G3 miss clause
    # the G3 logic below is pinned against the pre-ml2p b2 table (1.649), independent of the shipped value
    sc = SpecConfig.from_json(dict(shipped, break_even_by_lanes=[[2, [[4096, 1.649], [32768, 1.648]]]]))
    good = {"K": 3, "speedup": 1.9, "speedup_paired_q25": 1.7, "speedup_vs_fallback": 2.3, "A_vs_fallback": 1.2,
            "break_even_L_wall": 1.5}
    g = dict(group, status="PASS")
    e = m.multilane_go(g, {"rows": [good]}, sc)
    assert e["break_even_cfg"] == 1.649 and e["g3"] is True and e["go"] is True
    e = m.multilane_go(g, {"rows": [dict(good, break_even_L_wall=1.7012)]}, sc)
    assert e["g3"] is False and e["go"] is False and e["break_even_record"] == 1.702 and "G3" in e["why"]
    assert m.multilane_go(g, {"rows": [good]}, None)["go"] is None              # no auto-off config: no verdict


def test_spec_speed_b2_group_on_thinking_prompts_times_every_rep(M, tmp_path, monkeypatch):
    """ml2-20261204-152720 (2k/b2 INVALID: 4 re-prefills in a row, a lane stopped at prefill) on the TINY model through
    the real programs: speed prompts that end with ctrl1 (thinking on, like configs/ladder_spec_2lane.json), 2 lanes
    over 3 prompts, so most b2 lane-setups prefill a CONTINUED window (it ends in generated text). Each window is
    prefilled with its text's strict-thinking state, so no stop id appears mid-reasoning (as in serving) and the group
    times all its reps with distinct segments. Same bars, reps and quality checks (only the b2 harness windows
    changed)."""
    from ergo_tpu.config import CTRL, STOP_IDS
    from ergo_tpu.runtime import gates
    from ergo_tpu.runtime.engine import Executor
    m = _speed_mod()
    cfg, mesh, w = M["cfg"], M["mesh"], M["w"]
    progs = pg.build_programs(cfg, mesh, M["special"], admit=False)
    ex = Executor(cfg, mesh, progs, w)
    progs.compile_startup(w, ex.state)
    prompts = [H.prompt(n, off=off, step=st) + [CTRL["ctrl1"]] for n, off, st in ((27, 5, 9), (29, 17, 5), (31, 40, 7))]
    gate = {"speed_prompts": {"2k": prompts}, "ks": [4], "n_gen": {"2k": 16}, "reps": {"2k": 8},
            "reps_per_setup": {"2k": 2}, "rounds_per_call": 2, "slope_steps": [2, 8], "slope_rounds": [1, 2],
            "max_aa_spread": None, "max_rel_iqr": None, "max_loadavg": None, "warmups": 1, "spec_lanes": [2]}
    ctx = dict(cfg=cfg, mesh=mesh, weights=w, programs=progs, executor=ex, rank=0, num_processes=1,
               run={"run_id": "t", "gate": gate, "spec": {"enabled": True, "k": 4},
                    "paths": {"run_dir": str(tmp_path)}}, receipt=None, mask=M["special"], channel=None)
    seen = []
    orig = gates._prefill

    def rec(c, ids, lane, max_new, sampling=None, **kw):
        out = orig(c, ids, lane, max_new, sampling, **kw)
        seen.append((int(ids[-1]), kw.get("thinking_open"), int(pg.read_replicated(out.token))))
        return out
    monkeypatch.setattr(gates, "_prefill", rec)
    res = m.spec_speed(ctx)
    g = next(x for x in res["groups"] if x["name"] == "2k/b2")
    assert g.get("error") is None, (g.get("error"), res["retry_reasons"])
    assert {a: len(s) for a, s in g["samples"].items()} == {"A": 8, "B3": 8}, res["invalid_reasons"]
    assert res["timed_segments"]["2k/b2"]["distinct"] == 8
    assert not any(r.startswith("2k/b2") for r in res["retry_reasons"]), res["retry_reasons"]
    # b2 windows carry the tracked state: continued windows (not ending with ctrl1) inside the reasoning were prefilled
    # with thinking open (the serving rule would say closed); a window right after a generated ctrl2 is closed; a lane
    # prefilled with thinking open never stops at prefill
    cont = [s for s in seen if s[1] is not None and s[0] != CTRL["ctrl1"]]
    assert any(s[1] is True for s in cont), seen
    assert all(s[1] is False for s in cont if s[0] == CTRL["ctrl2"]), seen
    assert not any(s[2] in STOP_IDS for s in seen if s[1] is True), seen


def test_spec_speed_b2_group_uses_speed_prompts_lanes(M, tmp_path, monkeypatch):
    """ml2p wiring through the real programs: gate.speed_prompts_lanes {"2": {"2k": 4 prompts}} is the 2k/b2 group's
    rotation (all 4 prompts prefilled on its lanes, recorded in result prompts_lanes), the b1 group keeps the 3
    speed_prompts (the 4th never reaches a b1 lane), and the result carries retry_detail (report only)."""
    from ergo_tpu.config import CTRL
    from ergo_tpu.runtime import gates
    from ergo_tpu.runtime.engine import Executor
    m = _speed_mod()
    cfg, mesh, w = M["cfg"], M["mesh"], M["w"]
    progs = pg.build_programs(cfg, mesh, M["special"], admit=False)
    ex = Executor(cfg, mesh, progs, w)
    progs.compile_startup(w, ex.state)
    prompts = [H.prompt(n, off=off, step=st) + [CTRL["ctrl1"]] for n, off, st in ((27, 5, 9), (29, 17, 5), (31, 40, 7))]
    extra = H.prompt(28, off=61, step=11) + [CTRL["ctrl1"]]
    lanes = prompts + [extra]
    gate = {"speed_prompts": {"2k": prompts}, "speed_prompts_lanes": {"2": {"2k": lanes}}, "ks": [4],
            "n_gen": {"2k": 16}, "reps": {"2k": 8}, "reps_per_setup": {"2k": 2}, "rounds_per_call": 2,
            "slope_steps": [2, 8], "slope_rounds": [1, 2], "max_aa_spread": None, "max_rel_iqr": None,
            "max_loadavg": None, "warmups": 1, "spec_lanes": [2]}
    ctx = dict(cfg=cfg, mesh=mesh, weights=w, programs=progs, executor=ex, rank=0, num_processes=1,
               run={"run_id": "t", "gate": gate, "spec": {"enabled": True, "k": 4},
                    "paths": {"run_dir": str(tmp_path)}}, receipt=None, mask=M["special"], channel=None)
    seen = []
    orig = gates._prefill

    def rec(c, ids, lane, max_new, sampling=None, **kw):
        seen.append(([int(t) for t in ids], kw.get("thinking_open")))
        return orig(c, ids, lane, max_new, sampling, **kw)
    monkeypatch.setattr(gates, "_prefill", rec)
    res = m.spec_speed(ctx)
    assert res["prompts_lanes"] == {"b2/2k": {"lens": [len(p) for p in lanes], "sha": m._db().prompts_sha(lanes)}}
    assert res["prompts"]["2k"]["lens"] == [len(p) for p in prompts]
    assert res["spec"]["lane_prompt_lens"] == {2: {"2k": [len(p) for p in lanes]}}
    assert isinstance(res["retry_detail"], list) and isinstance(res["retry_detail_total"], dict)
    g = next(x for x in res["groups"] if x["name"] == "2k/b2")
    assert g.get("error") is None, (g.get("error"), res["retry_reasons"])
    assert {a: len(s) for a, s in g["samples"].items()} == {"A": 8, "B3": 8}
    b2 = [ids for ids, th in seen if th is not None]         # b2 lanes pass the tracked thinking state, b1 never
    b1 = [ids for ids, th in seen if th is None]
    assert extra in b2 and extra not in b1
    assert all(p in b2 for p in prompts) and all(p in b1 for p in prompts)
