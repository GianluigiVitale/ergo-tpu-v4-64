"""KV1 layout (notes/kv1-layout-handover.md): KernelConfig.local_ring_k_lhs (the local-ring decode score product
with the ring K as the dot's LHS, "bkd,bmd->bkm", scores transposed back behind an optimization barrier) is BITWISE
equal to the production form on CPU, and its lowered / compiled form is the intended one (the CPU-checkable proxy
for the XLA:TPU relayout of the [B, W, D] ring that the census `kv_copy` check refuses in decode_b16):
  op level:      decode_local_xla at the production per-chip shapes (B 16, W 512 / ring slack 640, D 128, G 2) and
                 TINY shapes, b = 16 (permuted lanes) and b = 1, alone and with kv_take_fast: outputs bitwise;
  StableHLO:     flag on -> the score dot_general's LHS is the ring-shaped (gathered) K, contracting [2] x [2]; the
                 only transpose is the f32 score [b, W, G] -> [b, G, W]; no transpose has a bf16 (ring) operand;
                 flag off -> the production form (q first, no transpose at all);
  compiled CPU:  the score dot keeps the K-LHS form ([b, W, G] result: the barrier stops the algebraic simplifier
                 from folding transpose(dot(k, q)) back into dot(q, k), which it does without it) and no
                 copy / transpose produces a ring-shaped buffer (hlo_checks.buffer_copies);
  programs:      TINY 4 layers, B = 16, decode buckets 1 / 5 / 8 / 16: tokens, counts, health and the whole state
                 bitwise after 2 calls (also with kv_take_fast on both sides); check_replicas checksum bitwise; every
                 decode bucket lowers differently (the flag is not a no-op);
  spec:          spec on (ring slack 8): decode[1] / [4] and spec_decode[1] / [4] (real draft) token-identical,
                 spec_decode lowers differently (the flag reaches the verify path).
Must-FAIL mutants: a K-LHS score product with bf16 accumulation, and one with the keys reversed, differ (op level
and program level). The flag OFF keeps the production HLO (tests/spec/test_spec_hlo_identity.py golden)."""
from __future__ import annotations

import dataclasses
import re
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from ergo_tpu.kernels.attention import xla as X
from ergo_tpu.runtime import hlo_checks
from ergo_tpu.runtime import programs as pg
from tests.model.helpers import build_weights, make_mesh, tiny_config, tiny_dict
from tests.spec import spec_harness as H

BUCKETS = (1, 5, 8, 16)


def _on(cfg, on=True, kv_take=None):
    over = {"local_ring_k_lhs": on}
    if kv_take is not None:
        over["kv_take_fast"] = kv_take
    k = dataclasses.replace(cfg.runtime.kernels, **over)
    return dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, kernels=k))


def _bits(x):
    a = np.asarray(x)
    return a.view(np.uint8) if a.dtype != np.bool_ else a


def _eq(a, b):
    return np.array_equal(_bits(a), _bits(b))


def _inv(lanes):
    inv = np.zeros(len(lanes), np.int32)
    inv[np.asarray(lanes)] = np.arange(len(lanes), dtype=np.int32)
    return jnp.asarray(inv)


def _bf16_acc(qm, k):              # mutant: the K-LHS product accumulated in bf16
    st = lax.dot_general(k.astype(jnp.bfloat16), qm, (((2,), (2,)), ((0,), (0,))),
                         preferred_element_type=jnp.bfloat16).astype(jnp.float32)
    return jnp.swapaxes(st, 1, 2)


def _reversed_keys(qm, k):         # mutant: scores of the keys in reverse slot order
    return _REAL_SCORES(qm, k[:, ::-1])


_REAL_SCORES = X._scores_k_lhs


# ------------------------------------------------------------------------------------------------ op level
_F = jax.jit(X.decode_local_xla, static_argnames=("window", "scale", "kv_take", "k_lhs"))


def _case(seed, B, W, D, G, spread):
    rng = np.random.default_rng(seed)
    q = jnp.asarray(rng.standard_normal((B, G, D)) * spread, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((B, W, D)) * spread, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((B, W, D)), jnp.bfloat16)
    return rng, q, k, v


@pytest.mark.parametrize("B, window, slack, D, G", [(16, 512, 0, 128, 2), (16, 512, 128, 128, 2),
                                                     (16, 16, 0, 32, 4), (16, 16, 8, 32, 4)])
def test_decode_local_xla_k_lhs_bitwise(B, window, slack, D, G):
    n_cmp = 0
    for seed in range(6):
        rng, q, k, v = _case(seed, B, window + slack, D, G, spread=(1.0, 4.0, 16.0)[seed % 3])
        pos = jnp.asarray(rng.integers(0, (window // 2) if seed % 2 else 6 * window, B), jnp.int32)
        lanes = jnp.asarray(rng.permutation(B), jnp.int32)
        kw = dict(window=window, scale=D ** -0.5)
        ref = _F(q, k, v, lanes, pos, **kw)
        assert np.any(np.asarray(ref, np.float32) != 0)
        assert _eq(ref, _F(q, k, v, lanes, pos, k_lhs=True, **kw)), seed
        assert _eq(ref, _F(q, k, v, lanes, pos, k_lhs=True, kv_take=True, lanes_inv=_inv(lanes), **kw)), seed
        for lane in (0, int(lanes[3]), B - 1):
            ln = jnp.asarray([lane], jnp.int32)
            r1 = _F(q[:1], k, v, ln, pos[:1], **kw)
            assert _eq(r1, _F(q[:1], k, v, ln, pos[:1], k_lhs=True, **kw)), (seed, lane)
            assert _eq(r1, _F(q[:1], k, v, ln, pos[:1], k_lhs=True, kv_take=True, **kw)), (seed, lane)
            n_cmp += 2
        n_cmp += 2
    assert n_cmp == 6 * 8


@pytest.mark.parametrize("mutant", [_bf16_acc, _reversed_keys])
def test_decode_local_xla_k_lhs_mutants_differ(monkeypatch, mutant):
    """must-FAIL: a wrong K-LHS score product (bf16 accumulation; keys in reverse slot order) is caught bitwise."""
    rng, q, k, v = _case(3, 16, 512, 128, 2, spread=4.0)
    pos = jnp.asarray(rng.integers(0, 3000, 16), jnp.int32)
    lanes = jnp.asarray(rng.permutation(16), jnp.int32)
    f = partial(X.decode_local_xla, window=512, scale=128 ** -0.5)
    ref = jax.jit(f)(q, k, v, lanes, pos)
    monkeypatch.setattr(X, "_scores_k_lhs", mutant)
    bad = jax.jit(partial(f, k_lhs=True))(q, k, v, lanes, pos)
    assert not _eq(ref, bad)


# ------------------------------------------------------------------------------------------------ HLO proxy
_DOT = re.compile(r"stablehlo\.dot_general (%\S+), (%\S+), batching_dims = \[0\] x \[0\], contracting_dims = "
                  r"\[(\d)\] x \[(\d)\].*: \((tensor<[^>]+>), (tensor<[^>]+>)\) -> (tensor<[^>]+>)")
_TR = re.compile(r"stablehlo\.transpose .*: \((tensor<[^>]+>)\) -> (tensor<[^>]+>)")


def _lowered(B, Wr, D, G, k_lhs, b=None):
    b = B if b is None else b
    sd = jax.ShapeDtypeStruct
    f = jax.jit(partial(X.decode_local_xla, window=512, scale=0.1, k_lhs=k_lhs))
    return f.lower(sd((b, G, D), jnp.bfloat16), sd((B, Wr, D), jnp.bfloat16), sd((B, Wr, D), jnp.bfloat16),
                   sd((b,), jnp.int32), sd((b,), jnp.int32))


@pytest.mark.parametrize("Wr", [512, 640])
def test_lowered_and_compiled_form(Wr):
    """StableHLO + compiled-CPU proxy at the production per-chip shapes (W 512; 640 = spec ring slack 128)."""
    B, D, G = 16, 128, 2
    ring = f"tensor<{B}x512x{D}xbf16>"                     # the (window-gathered) ring K / V the dots read
    qt, st = f"tensor<{B}x{G}x{D}xbf16>", f"tensor<{B}x512x{G}xf32>"
    forms = {}
    for on in (False, True):
        low = _lowered(B, Wr, D, G, on)
        text = low.as_text()
        dots = [m.groups() for m in map(_DOT.search, text.splitlines()) if m]
        trs = [m.groups() for m in map(_TR.search, text.splitlines()) if m]
        assert len(dots) == 2, dots
        qk, pv = dots
        assert pv[2:] == ("2", "1", f"tensor<{B}x{G}x512xbf16>", ring, f"tensor<{B}x{G}x{D}xf32>"), pv
        if on:
            assert qk[2:] == ("2", "2", ring, qt, st), qk        # K is the LHS, contracting its minor D
            assert trs == [(st, f"tensor<{B}x{G}x512xf32>")], trs   # the only transpose: the small f32 scores
            assert text.count("stablehlo.optimization_barrier") == 1
        else:
            assert qk[2:] == ("2", "2", qt, ring, f"tensor<{B}x{G}x512xf32>"), qk
            assert trs == [] and "optimization_barrier" not in text
        assert not any("bf16" in t[0] for t in trs)             # no transpose of a ring / gathered-ring value
        comp = low.compile().as_text()
        forms[on] = sorted(re.findall(r"= (f32\[[0-9,]+\])\S* dot\(", comp))
        bufs = [("bf16", (B, Wr, D)), ("bf16", (B, 512, D))]
        assert hlo_checks.buffer_copies(comp, bufs, min_bytes=0) == []
        lay = hlo_checks.ring_layout_census(comp, bufs, min_bytes=0)   # any dim order, any op, fusions included
        assert lay["materialized"] == [] and lay["in_fusion"] == [], lay
    assert forms[False] == [f"f32[{B},{G},{D}]", f"f32[{B},{G},512]"], forms
    assert forms[True] == [f"f32[{B},{G},{D}]", f"f32[{B},512,{G}]"], forms   # K-LHS survived optimization


def test_compiled_census_sees_a_permuted_ring_relayout(monkeypatch):
    """Must-FAIL of the compiled proxy above (review KV1 #1 / #6): a K relayout to [B, D, W] (the H1 form; permuted
    result dims, so NOT the exact-shape kv_copy match) is invisible to buffer_copies but listed by
    ring_layout_census as a materialized non-native ring value, with its loop / fusion context."""
    real = X._scores_k_lhs

    def kt(qm, k):                                                     # materialize K^T [B, D, W], read it back
        return real(qm, jnp.swapaxes(lax.optimization_barrier(jnp.swapaxes(k, 1, 2)), 1, 2))
    monkeypatch.setattr(X, "_scores_k_lhs", kt)
    B, D = 16, 128
    comp = _lowered(B, 512, D, 2, True).compile().as_text()
    ring = [("bf16", (B, 512, D))]
    assert hlo_checks.buffer_copies(comp, ring, min_bytes=0) == []      # the exact-shape match is blind to it
    lay = hlo_checks.ring_layout_census(comp, ring, min_bytes=0)
    assert lay["native"] == [f"bf16[{B},512,{D}]"]
    assert lay["materialized"], lay
    assert all(sorted(int(x) for x in re.search(r"\[([0-9,]+)\]", r["result"]).group(1).split(","))
               == sorted((B, 512, D)) for r in lay["materialized"])


def test_compiled_form_folds_back_without_the_barrier(monkeypatch):
    """Why the barrier: without it XLA:CPU folds transpose(dot(k, q)) into dot(q, k) (the production dot), so the
    flag would be a lowered-only change. Recorded as a must-FAIL of the proxy above."""
    def no_barrier(qm, k):
        return jnp.swapaxes(lax.dot_general(k, qm, (((2,), (2,)), ((0,), (0,))),
                                            preferred_element_type=jnp.float32), 1, 2)
    monkeypatch.setattr(X, "_scores_k_lhs", no_barrier)
    comp = _lowered(16, 512, 128, 2, True).compile().as_text()
    assert sorted(re.findall(r"= (f32\[[0-9,]+\])\S* dot\(", comp)) == ["f32[16,2,128]", "f32[16,2,512]"]


# ------------------------------------------------------------------------------------------------ program level
def _cfg(attn_decode="xla", window=16, slack=0):
    return tiny_config(dict(tiny_dict(4), local_attention_window=window), (8, 4), kernels={"attn_decode": attn_decode},
                       batch_lanes=16, decode_lane_buckets=BUCKETS, local_ring_slack=slack)


@pytest.fixture(scope="module")
def tstate(tmp_path_factory):
    return H.target_state(str(tmp_path_factory.mktemp("kv1_target")))


def _clone(tree):
    return jax.tree.map(lambda a: jax.device_put(np.asarray(a), a.sharding), tree)


def _prefilled(cfg, mesh, w, progs):
    st = progs.init_state()
    for lane in range(cfg.runtime.batch_lanes):
        ids = H.prompt(18 + 2 * lane, off=20 + lane, step=(lane % 5) + 3)
        st, *_ = H.prefill(progs, cfg, mesh, w, st, ids, lane, max_new=100)
    return st


def _lane_sets(seed=5):
    rng = np.random.default_rng(seed)
    perm = [int(x) for x in rng.permutation(16)]
    return {1: [7], 5: perm[:5], 8: perm[3:11], 16: perm}


def _run(progs, cfg, mesh, w, st0, b, lanes, calls=2):
    st = _clone(st0)
    outs = []
    for _ in range(calls):
        inp = pg.make_decode_input(mesh, cfg, lanes=lanes, n_steps=cfg.runtime.decode_steps_per_call)
        st, o = progs.decode[b](w, st, inp)
        outs.append(jax.tree.map(np.asarray, o))
    return outs, jax.tree.map(np.asarray, st)


def _same_run(a, b):
    (oa, sa), (ob, sb) = a, b
    la, lb = jax.tree.leaves((oa, sa)), jax.tree.leaves((ob, sb))
    return len(la) == len(lb) and all(_eq(x, y) for x, y in zip(la, lb))


@pytest.mark.slow
@pytest.mark.parametrize("slack", [0, 8])
def test_decode_programs_bitwise_all_buckets(tstate, slack):
    cfg = _cfg(slack=slack)
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, tstate)
    special = H.special_mask(cfg)
    base = pg.build_programs(cfg, mesh, special, admit=False)
    k_lhs = pg.build_programs(_on(cfg), mesh, special, admit=False)
    st0 = _prefilled(cfg, mesh, w, base)
    n = 0
    for b, lanes in _lane_sets().items():
        ref = _run(base, cfg, mesh, w, st0, b, lanes)
        got = _run(k_lhs, _on(cfg), mesh, w, st0, b, lanes)
        assert all(bool(o.health) for o in ref[0] + got[0])
        assert sum(int(o.counts.sum()) for o in ref[0]) >= b * 8, b          # real decode, not dead lanes
        assert _same_run(ref, got), f"decode[{b}] lanes {lanes}: local_ring_k_lhs changed bits"
        n += 1
    # composed with kv_take_fast (ring read in place at b = B): both flags vs kv_take_fast alone
    kvt = pg.build_programs(_on(cfg, False, kv_take=True), mesh, special, admit=False)
    both = pg.build_programs(_on(cfg, True, kv_take=True), mesh, special, admit=False)
    for b in (1, 16):
        lanes = _lane_sets()[b]
        assert _same_run(_run(kvt, _on(cfg, False, kv_take=True), mesh, w, st0, b, lanes),
                         _run(both, _on(cfg, True, kv_take=True), mesh, w, st0, b, lanes)), b
        n += 1
    assert n == len(BUCKETS) + 2
    # check_replicas (every lane, write=False): bitwise checksum and state
    r = []
    for progs in (base, k_lhs):
        st, chk = progs.check_replicas(w, _clone(st0))
        r.append((np.asarray(chk), jax.tree.leaves(jax.tree.map(np.asarray, st))))
    assert _eq(r[0][0], r[1][0]) and len(set(int(x) for x in r[0][0])) == 1
    assert len(r[0][1]) == len(r[1][1]) and all(_eq(x, y) for x, y in zip(r[0][1], r[1][1]))


@pytest.mark.slow
def test_decode_program_mutant_differs(tstate, monkeypatch):
    """must-FAIL at program level: the K-LHS product with bf16 accumulation changes decode[16]."""
    cfg = _cfg()
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, tstate)
    special = H.special_mask(cfg)
    base = pg.build_programs(cfg, mesh, special, admit=False)
    st0 = _prefilled(cfg, mesh, w, base)
    lanes = _lane_sets()[16]
    ref = _run(base, cfg, mesh, w, st0, 16, lanes, calls=1)
    monkeypatch.setattr(X, "_scores_k_lhs", _bf16_acc)
    bad = pg.build_programs(_on(cfg), mesh, special, admit=False)
    assert not _same_run(ref, _run(bad, _on(cfg), mesh, w, st0, 16, lanes, calls=1))


@pytest.mark.slow
def test_decode_programs_lowered_proxy():
    """Every decode bucket lowers differently with the flag (not a no-op); in decode[16] (window 32: ring
    [16, 32, 32], q rows [16, 2, 32]) the flag-on program has one K-LHS score dot per local layer and no transpose
    with a bf16 operand; flag off: no transpose at all and no dot with the ring as LHS."""
    cfg = _cfg(window=32)
    mesh = make_mesh(cfg)
    special = np.zeros(cfg.model.vocab_size, bool)
    from ergo_tpu.runtime.gates import abstract_program_args
    texts = {}
    for c in (cfg, _on(cfg)):
        progs = pg.build_programs(c, mesh, special, admit=False)
        w, st, _ = abstract_program_args(c, mesh, 32)
        for b in BUCKETS:
            texts[(c.runtime.kernels.local_ring_k_lhs, b)] = \
                progs.decode[b].lower(w, st, pg.abstract_decode_input(c, mesh, b)).as_text()
    for b in BUCKETS:
        assert texts[(False, b)] != texts[(True, b)], b
    n_local = sum(cfg.model.is_local(i) for i in range(cfg.num_layers))
    ring = "tensor<16x32x32xbf16>"
    for on in (False, True):
        lines = texts[(on, 16)].splitlines()
        dots = [m.groups() for m in map(_DOT.search, lines) if m]
        k_lhs = [d for d in dots if d[4] == ring and d[2:4] == ("2", "2")]
        trs = [m.groups() for m in map(_TR.search, lines) if m]
        assert len(k_lhs) == (n_local if on else 0), (on, k_lhs)
        assert not any("bf16" in t[0] for t in trs), trs
        assert len([t for t in trs if t[0] == "tensor<16x32x2xf32>"]) == (n_local if on else 0), trs


# ------------------------------------------------------------------------------------------------ spec on
@pytest.mark.slow
def test_spec_on_decode_and_spec_decode_identical(tmp_path_factory):
    cfg = H.make_cfg()
    assert pg.spec_on(cfg) and cfg.runtime.local_ring_slack > 0
    mesh = make_mesh(cfg)
    st = H.target_state(str(tmp_path_factory.mktemp("kv1_spec_t")))
    ds = H.draft_state(str(tmp_path_factory.mktemp("kv1_spec_d")))
    w = H.weights(cfg, mesh, st, ds)
    special = H.special_mask(cfg)
    progs = {on: pg.build_programs(_on(cfg, on), mesh, special, admit=False) for on in (False, True)}
    ids = H.prompt(30, off=20, step=9)
    for spec in (False, True):
        r = [H.run_request(progs[on], _on(cfg, on), mesh, w, ids, max_new=40, spec=spec, b=1)[0] for on in (0, 1)]
        assert r[0].tokens == r[1].tokens and r[0].reason == r[1].reason, spec
        assert len(r[0].tokens) >= 20
        reqs = [(0, ids, 30), (2, H.prompt(25, off=31, step=5), 30), (3, H.prompt(19, off=44, step=7), 30)]
        m = [H.run_multi(progs[on], _on(cfg, on), mesh, w, reqs, spec=spec, b=4) for on in (0, 1)]
        assert {k: v.tokens for k, v in m[0].items()} == {k: v.tokens for k, v in m[1].items()}, spec
    sa = progs[False].init_state()
    for b in cfg.runtime.decode_lane_buckets:        # the flag reaches spec_decode's verify (decoder_layers_decode)
        t = [progs[on].spec_decode[b].lower(w, sa, pg.abstract_spec_input(cfg, mesh, b)).as_text() for on in (0, 1)]
        assert t[0] != t[1], b
