"""Track hot-expert-rep: hot-expert replication (placement v2 "replicas"; ergo_tpu/placement.py, moe.decode_slots).

- A replica slot holds the SAME packed MXFP4 bytes as its primary (loader reads the same source ranges; the copy check
  compares them: sha256 host-side, device digests over all chips). Decode (route_psum) sends every route of a
  replicated expert to one copy per step; the copy runs the same kernel on the same bytes for the same token, and the
  route_psum combine is bitwise for any owner row, so outputs are BITWISE equal to the same placement without
  replicas (and to the identity layout): MoE sublayer at b = 1/5/8/16 + dead lanes, whole-model prefill + decode,
  and the spec verify path (spec_decode programs, KV cache bitwise).
- The in-graph copy choice equals placement_sim.replicate_counts (both policies) and does move routes.
- Must-FAIL mutants: a replica routed to the wrong slot; a loader that stores another expert in the replica slot
  (copy check raises; without the check, decode differs).
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P

from ergo_tpu import placement as xplace
from ergo_tpu.cache import kv as kvc
from ergo_tpu.config import CHIP
from ergo_tpu.model import moe as M
from ergo_tpu.model.weights import local_view, weight_specs
from tests.model.helpers import build_weights, make_mesh, prefill_chunks, run_decode, run_prefill, tiny_config
from tests.model.test_expert_placement import _bits, _moe_layers, _xf, perm_slots, BS, T

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]


def _sim():
    spec = importlib.util.spec_from_file_location("ergo_placement_sim", ROOT / "scripts" / "perf" / "placement_sim.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("ergo_placement_sim", mod)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def rep_plan(slots: dict, E: int, rows: int, n_rep: int, *, seed: int) -> dict:
    """{layer: {expert: [extra rows]}}: n_rep random experts, one extra row each (round-robin over the other rows,
    so X = ceil(n_rep / rows)); one expert gets 2 extra rows when n_rep >= 2 (multi-copy path)."""
    rng = np.random.default_rng(seed)
    epr = E // rows
    out = {}
    for x, se in slots.items():
        row_of = np.empty(E, np.int64)
        row_of[np.asarray(se)] = np.arange(E) // epr
        reps, k = {}, 0
        for e in rng.permutation(E)[:n_rep]:
            r = (int(row_of[e]) + 1 + k % (rows - 1)) % rows
            reps[int(e)] = [r]
            k += 1
        first = next(iter(reps))
        extra = [r for r in range(rows) if r != row_of[first] and r not in reps[first]]
        reps[first].append(extra[0])
        out[x] = reps
    return out


def write2(tmp_path, name, slots, reps, E, epr, mesh, policy="greedy"):
    p = tmp_path / f"{name}.json"
    xplace.write_placement(p, slots, num_experts=E, experts_per_row=epr, mesh=mesh, replicas_by_layer=reps,
                           replica_policy=policy)
    return str(p)


# --------------------------------------------------------------------------------------------- pure / config
def test_parse_v2_copies_and_source():
    E, epr = 32, 4
    se = np.arange(E)
    d = {"schema": xplace.SCHEMA_V2, "num_experts": E, "experts_per_row": epr,
         "layers": {"1": {"slot_expert": se.tolist(), "replicas": {"5": [3], "6": [3, 7], "30": [0]}}}}
    pl = xplace.parse_placement(d)
    assert pl.extra_slots(1) == 2 and pl.slots_per_row(1) == 6 and pl.slots_per_row(2) == 4
    src = pl.slot_source(1)
    assert len(src) == 8 * 6
    assert list(src[3 * 6:4 * 6]) == [12, 13, 14, 15, 5, 6]                 # row 3: base + copies in file order
    assert list(src[7 * 6:8 * 6]) == [28, 29, 30, 31, 6, 28]                # row 7: copy of 6 + filler (row's first)
    assert list(src[0:6]) == [0, 1, 2, 3, 30, 0]
    cps = {e: (s, r) for e, s, r in pl.copies(1)}
    assert cps[5] == ((1 * 6 + 1, 3 * 6 + 4), (1, 3))
    assert cps[6] == ((1 * 6 + 2, 3 * 6 + 5, 7 * 6 + 4), (1, 3, 7))
    assert cps[30] == ((7 * 6 + 2, 0 * 6 + 4), (7, 0))
    for s, _ in cps.values():
        assert all(src[q] == src[s[0]] for q in s)                           # every copy slot holds the expert
    np.testing.assert_array_equal(src[pl.phys_of(1)], np.arange(E))          # primary slots, E_loc + X numbering
    assert [e for e, _, _ in pl.copies(1)] == [5, 6, 30]                     # file order = routing priority
    bad = [dict(d, schema=xplace.SCHEMA),                                    # v1 must not carry replicas
           dict(d, replica_policy="parity")]
    for rr in ({"5": [1]}, {"5": [3, 3]}, {"5": [8]}, {"40": [1]}, {"5": []}, {"5": 3}, {"x": [1]}):
        bad.append(dict(d, layers={"1": {"slot_expert": se.tolist(), "replicas": rr}}))
    for b in bad:
        with pytest.raises(xplace.PlacementError):
            xplace.parse_placement(b)


def test_write_v1_unchanged_and_v2(tmp_path):
    se = {1: np.random.default_rng(0).permutation(32)}
    d1 = xplace.write_placement(tmp_path / "a.json", se, num_experts=32, experts_per_row=4, mesh=(8, 4))
    assert d1["schema"] == xplace.SCHEMA and "replica_policy" not in d1
    assert all(set(v) == {"slot_expert"} for v in d1["layers"].values())
    d2 = xplace.write_placement(tmp_path / "b.json", se, num_experts=32, experts_per_row=4, mesh=(8, 4),
                                replicas_by_layer={2: {7: [0]}}, replica_policy="parallel")
    assert d2["schema"] == xplace.SCHEMA_V2 and d2["replica_policy"] == "parallel"
    assert d2["layers"]["2"]["slot_expert"] == list(range(32)) and d2["layers"]["2"]["replicas"] == {"7": [0]}
    pl = xplace.load_placement(tmp_path / "b.json")
    assert pl.replicated_layers() == [2] and pl.summary()["replica_copies"] == 1


def test_config_hbm_and_validation(tmp_path, tiny4):
    cfgd, _ = tiny4
    layers = _moe_layers(cfgd)
    slots = perm_slots(32, 8, layers, seed=3)
    reps = rep_plan(slots, 32, 8, 9, seed=4)                                  # 9 + 1 copies -> X = 2
    p = write2(tmp_path, "h", slots, reps, 32, 4, (8, 4))
    cfg = tiny_config(cfgd, expert_placement=p)
    base = tiny_config(cfgd, expert_placement=write2(tmp_path, "h0", slots, None, 32, 4, (8, 4)))
    rep, rep0 = cfg.hbm_report(), base.hbm_report()
    xs = [xplace.load_placement(p).extra_slots(x) for x in layers]
    assert rep0["expert_replicas"] == 0 and rep["expert_replicas"] == sum(xs) * xplace.expert_slot_bytes(cfg) > 0
    assert rep["total"] - rep0["total"] == rep["expert_replicas"]
    with pytest.raises(ValueError, match="route_psum"):
        tiny_config(cfgd, expert_placement=p, moe_decode_scatter_min_lanes=8)
    with pytest.raises(ValueError, match="route_psum"):
        tiny_config(cfgd, expert_placement=p, moe_decode_combine="scatter")
    tiny_config(cfgd, expert_placement=write2(tmp_path, "h0", slots, None, 32, 4, (8, 4)),
                moe_decode_scatter_min_lanes=8)                                # no replicas: scatter allowed


@pytest.mark.parametrize("policy", ["greedy", "parallel"])
def test_decode_slots_equals_simulator(tmp_path, tiny4, policy):
    """moe.decode_slots row counts == placement_sim.replicate_counts on random routing, and copies are used."""
    cfgd, _ = tiny4
    E, rows, epr, K = 32, 8, 4, cfgd["num_experts_per_tok"]
    layer = _moe_layers(cfgd)[0]
    slots = perm_slots(E, rows, [layer], seed=5)
    reps = rep_plan(slots, E, rows, 8, seed=6)
    cfg = tiny_config(cfgd, expert_placement=write2(tmp_path, f"s_{policy}", slots, reps, E, epr, (8, 4), policy))
    pl = xplace.get(cfg)
    spr = pl.slots_per_row(layer)
    ps = _sim()
    row_of = np.empty(E, np.int64)
    row_of[slots[layer]] = np.arange(E) // epr
    fn = jax.jit(lambda i, lv: M.decode_slots(cfg, i, lv, layer))
    rng = np.random.default_rng(7)
    hot = np.array(list(reps[layer]))
    moved = total = differs = 0
    for trial in range(60):
        b = int(rng.choice([1, 3, 8, 16]))
        p = np.full(E, 1.0)
        p[hot] = 6.0                                                          # replicated experts are the hot ones
        idx = np.stack([rng.choice(E, K, replace=False, p=p / p.sum()) for _ in range(b)]).astype(np.int32)
        live = rng.random(b) < 0.8
        live[0] = True
        ps_ = np.asarray(fn(jnp.asarray(idx), jnp.asarray(live)))
        src = pl.slot_source(layer)
        assert (src[ps_] == idx).all(), "a route went to a slot that does not hold its expert"
        occ = np.zeros((1, E), bool)
        occ[0, idx[live].ravel()] = True
        want = ps.replicate_counts(occ, row_of, rows, reps[layer], policy)[0]
        got = np.zeros(rows, np.int64)
        for s in np.unique(ps_[live]):
            got[s // spr] += 1
        np.testing.assert_array_equal(got, want, err_msg=f"trial {trial} b {b}")
        other = ps.replicate_counts(occ, row_of, rows, reps[layer], "parallel" if policy == "greedy" else "greedy")[0]
        differs += int(not np.array_equal(other, got))
        for bb in range(b):
            if live[bb]:
                for k in range(K):
                    total += 1
                    moved += int(ps_[bb, k] != pl.phys_of(layer)[idx[bb, k]])
    assert moved > 0, "no route ever moved to a copy (vacuous)"
    assert differs > 0, "the other policy's counts never differ: the comparison cannot tell the policies apart"
    print(f"\n{policy}: {moved}/{total} live routes served by a replica copy")


# --------------------------------------------------------------------------------------------- MoE sublayer
def _moe_out(cfg, mesh, w, layer, xf):
    fw = w.layers[layer].ffn
    spec = weight_specs(cfg).layers[layer].ffn

    def body(fw, xf):
        fw = local_view(fw)
        out = [M.moe_prefill(cfg, fw, xf, jnp.arange(T) < 20, layer=layer)]
        for b in BS:
            out.append(M.moe_decode(cfg, fw, xf[:b], jnp.ones((b,), bool), "route_psum", layer=layer))
        out.append(M.moe_decode(cfg, fw, xf[:8], jnp.arange(8) < 5, "route_psum", layer=layer))
        out.append(M.moe_decode(cfg, fw, xf[:8], jnp.arange(8) < 5, "scatter", layer=layer))
        return out

    n = len(BS) + 3
    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(spec, P()), out_specs=[P(CHIP)] + [P()] * (n - 1),
                              check_vma=False))
    return [np.asarray(o.astype(jnp.float32)) for o in f(fw, xf)]


def _moved_routes(cfg, w, layer, xf, b):
    fw = w.layers[layer].ffn
    idx, _ = M.route(cfg, fw.gate_kernel, fw.router_bias, xf[:b])
    ps_ = np.asarray(M.decode_slots(cfg, idx, jnp.ones((b,), bool), layer))
    return int((ps_ != xplace.get(cfg).phys_of(layer)[np.asarray(idx)]).sum())


def _hot_reps(cfg0, w0, layers, slots, E, rows, xf_of, n_rep):
    """Replicate the n_rep experts most used by the test inputs (b = 16), each on the next row after its primary."""
    epr = E // rows
    out = {}
    for x in layers:
        fw = w0.layers[x].ffn
        idx, _ = M.route(cfg0, fw.gate_kernel, fw.router_bias, xf_of(x)[:16])
        cnt = np.bincount(np.asarray(idx).ravel(), minlength=E)
        row_of = np.empty(E, np.int64)
        row_of[slots[x]] = np.arange(E) // epr
        out[x] = {int(e): [int((row_of[e] + 1 + i % (rows - 1)) % rows)]
                  for i, e in enumerate(np.argsort(-cnt, kind="stable")[:n_rep])}
    return out


CASES = [((8, 4), "xla", "tiny4", "greedy"), ((8, 4), "pallas", "tiny4", "parallel"), ((4, 8), "xla", "tiny48", "greedy")]


@pytest.fixture(scope="module")
def tiny48(tmp_path_factory):
    from ergo_tpu.reference.naive import load_state
    from ergo_tpu.synthetic.make_ckpt import make_checkpoint
    from tests.model.test_expert_placement import TINY48
    d = tmp_path_factory.mktemp("tiny48_rep")
    make_checkpoint(d, TINY48, 4848)
    return load_state(d)


@pytest.mark.parametrize("mesh_shape,backend,ck,policy", CASES)
def test_moe_sublayer_replicas_bitwise(mesh_shape, backend, ck, policy, request, tmp_path):
    cfgd, state = request.getfixturevalue(ck)
    E, rows = cfgd["num_experts"], mesh_shape[0]
    epr = E // rows
    kern = {"moe": backend}
    cfg0 = tiny_config(cfgd, mesh_shape, kernels=kern)
    mesh = make_mesh(cfg0)
    w0 = build_weights(cfg0, mesh, state)
    layers = _moe_layers(cfgd)[:2]
    slots = perm_slots(E, rows, layers, seed=11)
    xf_of = lambda x: _xf(cfg0, 100 + x)                                     # noqa: E731
    reps = _hot_reps(cfg0, w0, layers, slots, E, rows, xf_of, rows + 1)      # X = 2 on one row
    cfgb = tiny_config(cfgd, mesh_shape, kernels=kern, expert_placement=write2(tmp_path, "b", slots, None, E, epr,
                                                                                mesh_shape))
    cfgr = tiny_config(cfgd, mesh_shape, kernels=kern,
                       expert_placement=write2(tmp_path, "r", slots, reps, E, epr, mesh_shape, policy))
    wb, wr = build_weights(cfgb, mesh, state), build_weights(cfgr, mesh, state)
    assert wr.layers[layers[0]].ffn.up.data.shape[0] == rows * xplace.get(cfgr).slots_per_row(layers[0])
    for layer in layers:
        xf = xf_of(layer)
        assert _moved_routes(cfgr, wr, layer, xf, 16) > 0, "replicas never chosen at b16 (vacuous test)"
        ref0 = _moe_out(cfg0, mesh, w0, layer, xf)
        refb = _moe_out(cfgb, mesh, wb, layer, xf)
        got = _moe_out(cfgr, mesh, wr, layer, xf)
        for k in range(len(got)):                     # all paths bitwise vs the same placement without replicas
            np.testing.assert_array_equal(_bits(got[k]), _bits(refb[k]), err_msg=f"vs base {layer} out {k}")
        for k in range(1, len(BS) + 2):              # decode route_psum: bitwise vs identity as well
            np.testing.assert_array_equal(_bits(got[k]), _bits(ref0[k]), err_msg=f"vs identity {layer} out {k}")


def test_mutant_replica_wrong_slot_fails(tmp_path, tiny4, monkeypatch):
    """A replica choice routed to a slot of the right row but holding ANOTHER expert must break decode parity."""
    cfgd, state = tiny4
    E, rows, epr = 32, 8, 4
    cfg0 = tiny_config(cfgd)
    mesh = make_mesh(cfg0)
    w0 = build_weights(cfg0, mesh, state)
    layer = _moe_layers(cfgd)[0]
    slots = perm_slots(E, rows, [layer], seed=21)
    xf = _xf(cfg0, 7)
    reps = _hot_reps(cfg0, w0, [layer], slots, E, rows, lambda x: xf, rows)
    p = write2(tmp_path, "mut", slots, reps, E, epr, (8, 4))
    cfgr = tiny_config(cfgd, expert_placement=p)
    wr = build_weights(cfgr, mesh, state)
    ref = _moe_out(cfg0, mesh, w0, layer, xf)
    good = _moe_out(cfgr, mesh, wr, layer, xf)
    np.testing.assert_array_equal(_bits(good[4]), _bits(ref[4]))                    # b16 decode
    real = xplace.copies
    spr = xplace.get(cfgr).slots_per_row(layer)

    def wrong(cfg, x):                         # copy slot -> base slot 0 of the copy's row (another expert)
        return tuple((e, (s[0],) + tuple((q // spr) * spr for q in s[1:]), r) for e, s, r in real(cfg, x))
    monkeypatch.setattr(xplace, "copies", wrong)
    bad = _moe_out(cfgr, mesh, wr, layer, xf)                                         # new jit -> fresh trace
    assert not np.array_equal(_bits(bad[4]), _bits(ref[4])), "mutant (replica -> wrong slot) not detected"
    np.testing.assert_array_equal(_bits(bad[0]), _bits(good[0]))      # prefill reads primaries only: unaffected


# --------------------------------------------------------------------------------------------- loader
def test_loader_copy_check_and_mutant(tmp_path, tiny4, monkeypatch):
    from ergo_tpu.loader import load as L
    from ergo_tpu.loader.layout import build_layout
    cfgd, state = tiny4
    E, rows, epr = 32, 8, 4
    layers = _moe_layers(cfgd)
    slots = perm_slots(E, rows, layers, seed=41)
    reps = rep_plan(slots, E, rows, 8, seed=42)
    cfg = tiny_config(cfgd, expert_placement=write2(tmp_path, "ld", slots, reps, E, epr, (8, 4)))
    mesh = make_mesh(cfg)
    layout = build_layout(cfg)
    chips = sorted(layout.chips())
    g = layers[0]
    host = L.state_group_arrays(layout, g, state, chips)
    arrs = L.assemble_group(cfg, mesh, layout, g, host, check=True)
    n = L.check_expert_copies(cfg, mesh, g, arrs, host=host)
    n_copies = sum(len(s) - 1 for _, s, _ in xplace.get(cfg).copies(g))
    assert n["digest"] == 4 * n_copies and n["sha256"] == 4 * n_copies * cfg.mf
    # mutant: the replica slot of one copy holds another expert's bytes (here: its row's base slot 0)
    e0, s0, _ = xplace.get(cfg).copies(g)[0]
    spr = xplace.get(cfg).slots_per_row(g)
    r, j = s0[1] // spr, s0[1] % spr
    bad = dict(host)
    for t in [k for k in host if k[0].startswith(f"layers.{g}.ffn.") and "raw" in k[0] and k[1][0] == r]:
        a = np.array(host[t])
        a[j] = a[0]
        bad[t] = a
    arrs_b = L.assemble_group(cfg, mesh, layout, g, bad, check=True)
    with pytest.raises(L.LoadError, match="device digest"):
        L.check_expert_copies(cfg, mesh, g, arrs_b, host=bad)
    monkeypatch.setattr(L, "_slot_digests", lambda mesh, arr: np.zeros((rows, cfg.mf, spr, 2), np.uint32))
    with pytest.raises(L.LoadError, match="sha256"):
        L.check_expert_copies(cfg, mesh, g, arrs_b, host=bad)
    # and the whole load path runs the check (load_from_state_dict -> _finish_group)
    monkeypatch.undo()
    calls = []
    orig = L.check_expert_copies
    monkeypatch.setattr(L, "check_expert_copies", lambda *a, **k: calls.append(orig(*a, **k)) or calls[-1])
    L.load_from_state_dict(cfg, mesh, state)
    assert len(calls) == len(layers) and all(c["sha256"] > 0 for c in calls)


def test_mutant_loader_wrong_copy_bytes_breaks_decode(tmp_path, tiny4, monkeypatch):
    """Without the copy check, a loader that reads another expert into a replica slot changes decode outputs."""
    from ergo_tpu.loader import load as L
    cfgd, state = tiny4
    E, rows, epr = 32, 8, 4
    cfg0 = tiny_config(cfgd)
    mesh = make_mesh(cfg0)
    w0 = build_weights(cfg0, mesh, state)
    layer = _moe_layers(cfgd)[0]
    slots = perm_slots(E, rows, [layer], seed=51)
    xf = _xf(cfg0, 9)
    reps = _hot_reps(cfg0, w0, [layer], slots, E, rows, lambda x: xf, rows)
    p = write2(tmp_path, "lm", slots, reps, E, epr, (8, 4))
    pl = xplace.load_placement(p)
    src = pl.source[layer].copy()
    spr = pl.slots_per_row(layer)
    for e, s, _ in pl.copies(layer):
        for q in s[1:]:
            src[q] = src[(q // spr) * spr]                                     # wrong expert in every copy slot
    monkeypatch.setattr(xplace.Placement, "slot_source",
                        lambda self, x: src if int(x) == layer else self.source.get(int(x), self.slots.get(int(x))))
    monkeypatch.setattr(L, "check_expert_copies", lambda *a, **k: {"digest": 0, "sha256": 0})
    cfgr = tiny_config(cfgd, expert_placement=p)
    wr = build_weights(cfgr, mesh, state)
    ref = _moe_out(cfg0, mesh, w0, layer, xf)
    got = _moe_out(cfgr, mesh, wr, layer, xf)
    assert not np.array_equal(_bits(got[4]), _bits(ref[4])), "mutant (wrong copy bytes) not detected by parity"


# --------------------------------------------------------------------------------------------- whole model
def test_whole_model_prefill_decode_bitwise(tmp_path, tiny4):
    cfgd, state = tiny4
    E, rows, epr = 32, 8, 4
    layers = _moe_layers(cfgd)
    cfg0 = tiny_config(cfgd)
    mesh = make_mesh(cfg0)
    w0 = build_weights(cfg0, mesh, state)
    slots = perm_slots(E, rows, layers, seed=31)
    reps = rep_plan(slots, E, rows, 12, seed=32)
    cfgb = tiny_config(cfgd, expert_placement=write2(tmp_path, "wb", slots, None, E, epr, (8, 4)))
    cfgr = tiny_config(cfgd, expert_placement=write2(tmp_path, "wr", slots, reps, E, epr, (8, 4)))
    wb, wr = build_weights(cfgb, mesh, state), build_weights(cfgr, mesh, state)
    rng = np.random.default_rng(5)
    prompts = [list(rng.integers(12, cfgd["vocab_size"], n)) for n in (20, 37, 9, 30)]
    kvb, kvr = kvc.init_kv(cfg0, mesh), kvc.init_kv(cfg0, mesh)
    for lane, p in enumerate(prompts):                                       # prefill: primary copies, bitwise
        kvb, lb = prefill_chunks(cfgb, mesh, wb, kvb, p, 32, lane=lane)
        kvr, lr = prefill_chunks(cfgr, mesh, wr, kvr, p, 32, lane=lane)
        np.testing.assert_array_equal(_bits(lr), _bits(lb), err_msg=f"prefill lane {lane}")
    for a, b in zip(jax.tree_util.tree_leaves(kvr), jax.tree_util.tree_leaves(kvb)):
        np.testing.assert_array_equal(_bits(a), _bits(b))
    kv0 = jax.tree_util.tree_map(lambda a: a.copy(), kvb)
    toks = [int(p[-1]) % 500 + 12 for p in prompts]
    pos = [len(p) for p in prompts]
    for step in range(4):                                                   # decode: replicas used, bitwise
        kvb, lgb, hb = run_decode(cfgb, mesh, wb, kvb, toks, [0, 1, 2, 3], pos, [True, True, False, True])
        kvr, lgr, hr = run_decode(cfgr, mesh, wr, kvr, toks, [0, 1, 2, 3], pos, [True, True, False, True])
        kv0, lg0, h0 = run_decode(cfg0, mesh, w0, kv0, toks, [0, 1, 2, 3], pos, [True, True, False, True])
        np.testing.assert_array_equal(_bits(lgr), _bits(lgb), err_msg=f"decode logits step {step}")
        np.testing.assert_array_equal(_bits(hr), _bits(hb), err_msg=f"decode h step {step}")
        np.testing.assert_array_equal(_bits(lgr), _bits(lg0), err_msg=f"decode logits vs identity step {step}")
        toks = [int(t) for t in np.argmax(lgb, -1)]
        pos = [q + 1 for q in pos]
    ids = list(rng.integers(12, cfgd["vocab_size"], 32))
    _, l_b, _ = run_prefill(cfgb, mesh, wb, kvc.init_kv(cfg0, mesh), ids)
    _, l_r, _ = run_prefill(cfgr, mesh, wr, kvc.init_kv(cfg0, mesh), ids)
    np.testing.assert_array_equal(_bits(l_r), _bits(l_b))
    # non-vacuous: copies routed to a wrong slot change the whole-model decode logits
    real = xplace.copies
    spr = {x: xplace.get(cfgr).slots_per_row(x) for x in layers}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(xplace, "copies", lambda cfg, x: tuple(
            (e, (s[0],) + tuple((q // spr[x]) * spr[x] for q in s[1:]), r) for e, s, r in real(cfg, x)))
        cfgm = dataclasses.replace(cfgr, runtime=dataclasses.replace(        # another cache key -> fresh trace
            cfgr.runtime, health_max_abs_hidden=2 * cfgr.runtime.health_max_abs_hidden))
        _, lgm, _ = run_decode(cfgm, mesh, wr, jax.tree_util.tree_map(lambda a: a.copy(), kvr), toks, [0, 1, 2, 3],
                               pos, [True] * 4)
    _, lgr, _ = run_decode(cfgr, mesh, wr, jax.tree_util.tree_map(lambda a: a.copy(), kvr), toks, [0, 1, 2, 3], pos,
                           [True] * 4)
    assert not np.array_equal(_bits(lgm), _bits(lgr)), "whole-model mutant (replica -> wrong slot) not detected"


def test_spec_verify_path_bitwise(tmp_path):
    """spec_decode programs (verify rows = moe_decode route_psum with b*(K+1) rows): replicas vs base placement give the
    same tokens and a bitwise-equal KV cache, oracle and random draft tables."""
    from tests.spec import spec_harness as H
    base_cfg = H.make_cfg()
    E, rows = base_cfg.model.num_experts, base_cfg.me
    epr = E // rows
    layers = [i for i in range(base_cfg.num_layers) if base_cfg.model.is_moe(i)]
    slots = perm_slots(E, rows, layers, seed=61)
    reps = rep_plan(slots, E, rows, 12, seed=62)
    cfgb = H.make_cfg(expert_placement=write2(tmp_path, "sb", slots, None, E, epr, (rows, base_cfg.mf)))
    cfgr = H.make_cfg(expert_placement=write2(tmp_path, "sr", slots, reps, E, epr, (rows, base_cfg.mf)))
    mesh = make_mesh(cfgb)
    state = H.target_state(str(tmp_path / "tgt"))
    dstate = H.draft_state(str(tmp_path / "dr"))
    from ergo_tpu.runtime import programs as pg
    out = {}
    for name, cfg in (("b", cfgb), ("r", cfgr)):
        w = H.weights(cfg, mesh, state, dstate)
        progs = pg.build_programs(cfg, mesh, H.special_mask(cfg), admit=False, spec_draft_hook=H.table_hook)
        ids = H.prompt(30)
        ref, _ = H.run_request(progs, cfg, mesh, w, ids, max_new=24, spec=False)
        res = {"ref": ref.tokens}
        for mode, table in (("oracle", H.oracle_table(cfg, {0: ids + ref.tokens})),
                            ("random", H.oracle_table(cfg, {0: ids + ref.tokens}, rand_seed=3))):
            got, st = H.run_request(progs, cfg, mesh, w, ids, max_new=24, spec=True,
                                    arg=H.hook_arg(cfg, mesh, 1, table))
            res[mode] = (got.tokens, [np.asarray(x) for x in jax.tree_util.tree_leaves(st.kv)])
        out[name] = res
    assert out["r"]["ref"] == out["b"]["ref"]
    for mode in ("oracle", "random"):
        assert out["r"][mode][0] == out["b"][mode][0], mode
        for a, b in zip(out["r"][mode][1], out["b"][mode][1]):
            np.testing.assert_array_equal(_bits(a), _bits(b), err_msg=f"spec {mode} kv")
    # non-vacuous: the same spec run with copies routed to a wrong slot changes the cache
    real = xplace.copies
    spr = {x: xplace.get(cfgr).slots_per_row(x) for x in layers}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(xplace, "copies", lambda cfg, x: tuple(
            (e, (s[0],) + tuple((q // spr[x]) * spr[x] for q in s[1:]), r) for e, s, r in real(cfg, x)))
        w = H.weights(cfgr, mesh, state, dstate)
        progs = pg.build_programs(cfgr, mesh, H.special_mask(cfgr), admit=False, spec_draft_hook=H.table_hook)
        ids = H.prompt(30)
        _, st = H.run_request(progs, cfgr, mesh, w, ids, max_new=24, spec=True,
                              arg=H.hook_arg(cfgr, mesh, 1, H.oracle_table(cfgr, {0: ids + out["b"]["ref"]})))
        kv_m = [np.asarray(x) for x in jax.tree_util.tree_leaves(st.kv)]
    assert any(not np.array_equal(_bits(a), _bits(b)) for a, b in zip(kv_m, out["b"]["oracle"][1])), \
        "spec mutant (replica -> wrong slot) not detected: copies never used on the verify path"


# --------------------------------------------------------------------------------------------- real model (plan, HBM)
def test_real_model_plan_and_hbm_with_replicas(repo_root, tmp_path, capsys):
    """Real 8-host plan + Config.validate with rep8 (1 copy per row) and rep16 (2) on all 63 MoE layers: the copies
    add exactly their expert bytes to the reads, the HBM report adds 0.56 / 1.12 GB/chip [E] and validates; X = 5
    copies per row exceeds the budget and Config.validate refuses it (fail closed)."""
    from ergo_tpu.loader.layout import build_layout
    from ergo_tpu.loader.plan import plan_host, plan_summary
    from tests.loader.test_plan import host_chip_ids, synthetic_real_infos
    cfg, infos = synthetic_real_infos(repo_root)
    E, rows = cfg.model.num_experts, cfg.me
    epr = E // rows
    moe = [x for x in range(cfg.num_layers) if cfg.model.is_moe(x)]

    def reps(per_row):
        return {x: {int(r * epr + j): [int((r + 1 + j) % rows)] for r in range(rows) for j in range(per_row)}
                for x in moe}
    res = {}
    for n in (1, 2, 5):
        p = write2(tmp_path, f"real{n}", {}, reps(n), E, epr, (rows, cfg.mf))
        cfgr = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, expert_placement=p))
        if n == 5:
            with pytest.raises(ValueError, match="HBM budget"):
                cfgr.validate(device_count=32)
            continue
        cfgr.validate(device_count=32)
        hb = cfgr.hbm_report()
        assert abs(hb["expert_replicas"] / 1e9 - 0.5617 * n) < 0.01
        chips = host_chip_ids((8, 4), 0)
        p0 = plan_summary(plan_host(cfg, infos, build_layout(cfg), chips, rank=0))
        pr = plan_summary(plan_host(cfgr, infos, build_layout(cfgr), chips, rank=0))
        # every chip stores n more expert slices per MoE layer
        assert pr["expert_bytes"] - p0["expert_bytes"] == hb["expert_replicas"] * len(chips)
        res[n] = (hb["expert_replicas"] / 1e9, hb["total"] / 1e9, pr["read_bytes"] / 1e9, p0["read_bytes"] / 1e9)
    with capsys.disabled():
        for n, (x, t, r, r0) in res.items():
            print(f"\n[E] rep{8 * n}: +{x:.3f} GB/chip, total {t:.2f} GB/chip; host 0 reads {r0:.2f} -> {r:.2f} GB")
