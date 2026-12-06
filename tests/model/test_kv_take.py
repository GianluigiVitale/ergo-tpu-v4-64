"""Audit 2026-12-03 #7: KernelConfig.kv_take_fast (no per-layer gather of the KV ring rows in the XLA decode
attention) is BITWISE equal to the production gather path on CPU:
  op level:      decode_local_xla (W == window and ring slack) / decode_global_xla at b = 1 (dynamic_slice, clipped
                 lane), b = B (lanes a random permutation: ring read in place, q / pos / output rows permuted);
  program level: the real decode[b] programs (TINY 4 layers, B = 16, buckets 1/5/8/16, XLA and Pallas-interpret
                 global decode) from the same prefilled state with shuffled lanes: tokens, counts, finish, health and
                 the whole state (every KV layer) bitwise after 2 calls; decode[5] / decode[8] lower to the production
                 text, decode[1] / decode[16] do not (the flag is not a no-op); compiled census: no gather reads a KV
                 buffer in decode[16];
  spec:          spec on (ring slack 8): decode[1] / decode[4] and spec_decode[1] / spec_decode[4] (real draft)
                 token-identical, spec_decode lowers to the same text.
  check_replicas: flag on (identity lanes_inv = arange(B)) gives the bitwise production checksum and state;
  lanes:         decode[B] with the flag on refuses lanes that are not a permutation (host-side, fail closed).
Must-FAIL mutants: a wrong inverse permutation (lane_order without lanes_inv) and a b = 1 slice of lane 0 differ;
check_replicas with a non-identity lanes_inv differs; duplicate / out-of-range lanes raise.
The flag OFF keeps the production HLO (tests/spec/test_spec_hlo_identity.py golden)."""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ergo_tpu.kernels.attention import xla as X
from ergo_tpu.runtime import hlo_checks
from ergo_tpu.runtime import programs as pg
from tests.model.helpers import build_weights, make_mesh, tiny_config, tiny_dict
from tests.spec import spec_harness as H

BUCKETS = (1, 5, 8, 16)


def _on(cfg, on=True):
    k = dataclasses.replace(cfg.runtime.kernels, kv_take_fast=on)
    return dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, kernels=k))


def _bits(x):
    a = np.asarray(x)
    return a.view(np.uint8) if a.dtype != np.bool_ else a


def _eq(a, b):
    return np.array_equal(_bits(a), _bits(b))


# ------------------------------------------------------------------------------------------------ op level
def _ring_case(rng, B, W, D=32, G=4):
    q = jnp.asarray(rng.standard_normal((B, G, D)), jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((B, W, D)), jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((B, W, D)), jnp.bfloat16)
    return q, k, v


def _inv(lanes):
    inv = np.zeros(len(lanes), np.int32)
    inv[np.asarray(lanes)] = np.arange(len(lanes), dtype=np.int32)
    return jnp.asarray(inv)


@pytest.mark.parametrize("slack", [0, 8])
def test_decode_local_xla_bitwise(slack):
    rng = np.random.default_rng(0)
    B, window = 16, 16
    q, k, v = _ring_case(rng, B, window + slack)
    pos = jnp.asarray(rng.integers(0, 60, B), jnp.int32)
    f = jax.jit(X.decode_local_xla, static_argnames=("window", "scale", "kv_take"))
    lanes = jnp.asarray(rng.permutation(B), jnp.int32)
    ref = f(q, k, v, lanes, pos, window=window, scale=0.2)
    got = f(q, k, v, lanes, pos, window=window, scale=0.2, kv_take=True, lanes_inv=_inv(lanes))
    assert _eq(ref, got) and np.any(np.asarray(ref, np.float32) != 0)
    for lane in (0, 7, B - 1, B + 3):                    # B + 3: clipped like the gather (dynamic_slice clamps)
        ln = jnp.asarray([lane], jnp.int32)
        ref = f(q[:1], k, v, ln, pos[:1], window=window, scale=0.2)
        got = f(q[:1], k, v, ln, pos[:1], window=window, scale=0.2, kv_take=True)
        assert _eq(ref, got), lane
    # must-FAIL: the forward permutation in place of its inverse (a 3-cycle is not an involution)
    lanes = jnp.asarray([1, 2, 0] + list(range(3, B)), jnp.int32)
    ref = f(q, k, v, lanes, pos, window=window, scale=0.2)
    bad = f(q, k, v, lanes, pos, window=window, scale=0.2, kv_take=True, lanes_inv=lanes)
    assert not _eq(ref, bad)


def test_decode_global_xla_bitwise():
    rng = np.random.default_rng(1)
    B, S = 16, 64
    q, k, v = _ring_case(rng, B, S)
    lengths = jnp.asarray(rng.integers(0, S + 1, B), jnp.int32)
    f = jax.jit(X.decode_global_xla, static_argnames=("scale", "kv_take"))
    lanes = jnp.asarray(rng.permutation(B), jnp.int32)
    assert _eq(f(q, k, v, lanes, lengths, scale=0.2),
               f(q, k, v, lanes, lengths, scale=0.2, kv_take=True, lanes_inv=_inv(lanes)))
    for lane in (3, B + 1):
        ln = jnp.asarray([lane], jnp.int32)
        assert _eq(f(q[:1], k, v, ln, lengths[:1], scale=0.2), f(q[:1], k, v, ln, lengths[:1], scale=0.2, kv_take=True))


# ------------------------------------------------------------------------------------------------ program level
def _cfg(attn_decode="xla", window=16, slack=0):
    return tiny_config(dict(tiny_dict(4), local_attention_window=window), (8, 4), kernels={"attn_decode": attn_decode},
                       batch_lanes=16, decode_lane_buckets=BUCKETS, local_ring_slack=slack)


@pytest.fixture(scope="module")
def tstate(tmp_path_factory):
    return H.target_state(str(tmp_path_factory.mktemp("kvt_target")))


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
@pytest.mark.parametrize("attn_decode", ["xla", "pallas"])
def test_decode_programs_bitwise_all_buckets(tstate, attn_decode):
    cfg = _cfg(attn_decode)
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, tstate)
    special = H.special_mask(cfg)
    base = pg.build_programs(cfg, mesh, special, admit=False)
    fast = pg.build_programs(_on(cfg), mesh, special, admit=False)
    st0 = _prefilled(cfg, mesh, w, base)
    for b, lanes in _lane_sets().items():
        ref = _run(base, cfg, mesh, w, st0, b, lanes)
        got = _run(fast, _on(cfg), mesh, w, st0, b, lanes)
        assert all(bool(o.health) for o in ref[0] + got[0])
        assert sum(int(o.counts.sum()) for o in ref[0]) >= b * 8, b          # real decode, not dead lanes
        assert _same_run(ref, got), f"decode[{b}] lanes {lanes}: kv_take_fast changed bits"


@pytest.mark.slow
def test_decode_census_and_noop_buckets():
    """Lowered: decode[5] / decode[8] are the production text, decode[1] / decode[16] are not. Compiled (window 32,
    so q [16, 16, 32] and the ring [16, 32, 32] differ in shape): production decode[16] gathers the KV buffers
    (2 per layer), the variant none."""
    cfg = _cfg("xla", window=32)
    mesh = make_mesh(cfg)
    special = np.zeros(cfg.model.vocab_size, bool)
    from ergo_tpu.runtime.gates import abstract_program_args
    texts, reads = {}, {}
    for c in (cfg, _on(cfg)):
        progs = pg.build_programs(c, mesh, special, admit=False)
        w, st, _ = abstract_program_args(c, mesh, 32)
        kvb = pg.kv_protected_buffers(st)
        for b in BUCKETS:
            low = progs.decode[b].lower(w, st, pg.abstract_decode_input(c, mesh, b))
            texts[(c.runtime.kernels.kv_take_fast, b)] = low.as_text()
            if b == 16:
                reads[c.runtime.kernels.kv_take_fast] = hlo_checks.buffer_reads(low.compile().as_text(), kvb)
    for b in (5, 8):
        assert texts[(False, b)] == texts[(True, b)], b
    for b in (1, 16):
        assert texts[(False, b)] != texts[(True, b)], b
    assert reads[False]["gather"]["n"] == 2 * cfg.num_layers, reads
    assert reads[True]["gather"]["n"] == 0 and reads[True]["copy"]["n"] == 0, reads


@pytest.mark.slow
def test_decode_mutant_wrong_permutation_differs(tstate, monkeypatch):
    """must-FAIL: the variant with the q / pos rows NOT put in lane order (lane_order a no-op) differs at b = 16."""
    cfg = _cfg("xla")
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, tstate)
    special = H.special_mask(cfg)
    base = pg.build_programs(cfg, mesh, special, admit=False)
    st0 = _prefilled(cfg, mesh, w, base)
    lanes = _lane_sets()[16]
    ref = _run(base, cfg, mesh, w, st0, 16, lanes, calls=1)
    monkeypatch.setattr(X, "lane_order", lambda inv, *rows: tuple(rows))
    bad = pg.build_programs(_on(cfg), mesh, special, admit=False)
    assert not _same_run(ref, _run(bad, _on(cfg), mesh, w, st0, 16, lanes, calls=1))


@pytest.mark.slow
def test_decode_mutant_b1_wrong_lane_differs(tstate, monkeypatch):
    """must-FAIL: a b = 1 dynamic_slice of lane 0 instead of the requested lane differs."""
    cfg = _cfg("xla")
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, tstate)
    special = H.special_mask(cfg)
    base = pg.build_programs(cfg, mesh, special, admit=False)
    st0 = _prefilled(cfg, mesh, w, base)
    ref = _run(base, cfg, mesh, w, st0, 1, [7], calls=1)
    real = X.lane_rows
    monkeypatch.setattr(X, "lane_rows", lambda ring, lanes, kv_take=False: real(ring, lanes * 0, kv_take))
    bad = pg.build_programs(_on(cfg), mesh, special, admit=False)
    assert not _same_run(ref, _run(bad, _on(cfg), mesh, w, st0, 1, [7], calls=1))


@pytest.mark.slow
def test_check_replicas_bitwise(tstate, monkeypatch):
    """check_replicas with kv_take_fast on (b = B, identity lanes: arange(B) is its own inverse) == production, bitwise
    checksum and state; the lowered program differs (the flag is not a no-op there). must-FAIL: a non-identity
    lanes_inv (reversed) changes the checksum."""
    cfg = _cfg("xla")
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, tstate)
    special = H.special_mask(cfg)
    base = pg.build_programs(cfg, mesh, special, admit=False)
    st0 = _prefilled(cfg, mesh, w, base)

    def run(progs):
        st, chk = progs.check_replicas(w, _clone(st0))
        return np.asarray(chk), jax.tree.map(np.asarray, st)
    fast = pg.build_programs(_on(cfg), mesh, special, admit=False)
    ref, got = run(base), run(fast)
    assert _eq(ref[0], got[0]) and all(_eq(x, y) for x, y in zip(jax.tree.leaves(ref[1]), jax.tree.leaves(got[1])))
    assert len(set(int(x) for x in ref[0])) == 1                                # replicas agree
    t = [p.check_replicas.lower(w, st0).as_text() for p in (base, fast)]
    assert t[0] != t[1]
    real = pg._lanes_inv_kw
    monkeypatch.setattr(pg, "_lanes_inv_kw", lambda c, b, lanes, identity=False: (
        {"lanes_inv": lanes[::-1]} if identity and real(c, b, lanes, identity) else real(c, b, lanes, identity)))
    bad = pg.build_programs(_on(cfg), mesh, special, admit=False)
    assert not _eq(ref[0], run(bad)[0])


def test_decode_lanes_must_be_a_permutation_with_the_flag():
    """kv_take_fast decode[B] needs lanes to be a permutation (its inverse is built with scatter mode="drop"):
    duplicate / out-of-range lanes raise at make_decode_input (must-FAIL), a permutation and b < B pass; flag off:
    no check (production behaviour)."""
    cfg = _cfg("xla")
    mesh = make_mesh(cfg)
    perm = _lane_sets()[16]
    for bad in ([0] * 16, list(range(15)) + [16], list(range(14)) + [3, 3]):
        with pytest.raises(ValueError, match="not a permutation"):
            pg.make_decode_input(mesh, _on(cfg), lanes=bad, n_steps=1)
        pg.make_decode_input(mesh, cfg, lanes=bad, n_steps=1)                  # flag off: unchanged behaviour
    for ok in (perm, [7], perm[:5], perm[3:11]):
        pg.make_decode_input(mesh, _on(cfg), lanes=ok, n_steps=1)


# ------------------------------------------------------------------------------------------------ spec on
@pytest.mark.slow
def test_spec_on_decode_and_spec_decode_identical(tmp_path_factory):
    cfg = H.make_cfg()
    assert pg.spec_on(cfg) and cfg.runtime.local_ring_slack > 0
    mesh = make_mesh(cfg)
    st = H.target_state(str(tmp_path_factory.mktemp("kvt_spec_t")))
    ds = H.draft_state(str(tmp_path_factory.mktemp("kvt_spec_d")))
    w = H.weights(cfg, mesh, st, ds)
    special = H.special_mask(cfg)
    progs = {on: pg.build_programs(_on(cfg, on), mesh, special, admit=False) for on in (False, True)}
    ids = H.prompt(30, off=20, step=9)
    for spec in (False, True):
        r = [H.run_request(progs[on], _on(cfg, on), mesh, w, ids, max_new=40, spec=spec, b=1)[0] for on in (0, 1)]
        assert r[0].tokens == r[1].tokens and r[0].reason == r[1].reason, spec
        reqs = [(0, ids, 30), (2, H.prompt(25, off=31, step=5), 30), (3, H.prompt(19, off=44, step=7), 30)]
        m = [H.run_multi(progs[on], _on(cfg, on), mesh, w, reqs, spec=spec, b=4) for on in (0, 1)]
        assert {k: v.tokens for k, v in m[0].items()} == {k: v.tokens for k, v in m[1].items()}, spec
    # spec_decode does not take the fast path (its K+1 rows repeat a lane): same lowered program
    sa = progs[False].init_state()
    for b in cfg.runtime.decode_lane_buckets:
        t = [progs[on].spec_decode[b].lower(w, sa, pg.abstract_spec_input(cfg, mesh, b)).as_text() for on in (0, 1)]
        assert t[0] == t[1], b
        d = [progs[on].decode[b].lower(w, sa, pg.abstract_decode_input(cfg, mesh, b)).as_text() for on in (0, 1)]
        assert d[0] != d[1], b                         # ring slack: decode[1] / decode[B] do take the fast path
