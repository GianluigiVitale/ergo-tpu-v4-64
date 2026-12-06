"""Audit 2026-12-03 model-side fixes on the real model at TINY, (8,4) CPU mesh:
A7  every reducer of the production programs is f32, and no all-reduce / reduce-scatter result feeds a bf16 convert
    directly (XLA's BF16 propagation could narrow such a collective on TPU); `bf16_after_reduce` == astype(bf16).
B4  check_replicas computes routing for every lane: one replica with a perturbed router is caught; the state is
    returned unchanged (L7).
L7  ring larger than the window (W_ring 20 > window 16): chunked prefill + decode == from-scratch attention."""
from __future__ import annotations

import dataclasses
import re

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from ergo_tpu.cache import kv as K
from ergo_tpu.kernels.attention import api
from ergo_tpu.model.layers import bf16_after_reduce
from ergo_tpu.runtime import programs as pg
from tests.model.helpers import build_weights, make_mesh, tiny_config, tiny_dict


# ------------------------------------------------------------------------------------------------ A7
def test_bf16_after_reduce_is_bitwise_the_convert():
    rng = np.random.default_rng(7)
    x = np.concatenate([
        rng.standard_normal(4000).astype(np.float32) * np.float32(10.0) ** rng.integers(-30, 30, 4000),
        np.array([0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.finfo(np.float32).max, -np.finfo(np.float32).max,
                  np.finfo(np.float32).tiny, 1e-40, -3e-41, 1.00390625, 1.01171875, 3.3895314e38], np.float32)])
    u = x.view(np.uint32)
    ties = ((u & 0xFFFF0000) | 0x8000).view(np.float32)            # exact halfway cases, both lsb parities
    with np.errstate(invalid="ignore"):
        x = np.concatenate([x, ties, (ties.view(np.uint32) + 1).view(np.float32)])
        x = x[~np.isnan(x)]
    ours = np.asarray(jax.jit(bf16_after_reduce)(jnp.asarray(x)))
    ref = np.asarray(jax.jit(lambda v: v.astype(jnp.bfloat16))(jnp.asarray(x)))
    assert ours.dtype == ml_dtypes.bfloat16
    np.testing.assert_array_equal(ours.view(np.uint16), ref.view(np.uint16))
    nan = np.asarray(jax.jit(bf16_after_reduce)(jnp.asarray([np.nan, -np.nan], jnp.float32)))
    assert np.isnan(nan.astype(np.float32)).all()


def _real_programs(layers: int = 8, **rt):
    cfg = tiny_config(tiny_dict(layers), **rt)
    mesh = make_mesh(cfg)
    return cfg, mesh, pg.build_programs(cfg, mesh, None)


def _abstract(cfg, mesh, cp=32):
    from ergo_tpu.runtime.gates import abstract_program_args
    return abstract_program_args(cfg, mesh, cp)


_REDUCER = re.compile(r"^\s*(\S+) = (\S+) (all-reduce|reduce-scatter)\(")


def _reducer_users(hlo: str):
    """{reducer name: [user lines]} over the pre-optimisation HLO (instruction names are unique in a module)."""
    names = {}
    for ln in hlo.splitlines():
        m = _REDUCER.match(ln)
        if m:
            names[m.group(1)] = (m.group(2), [])
    for ln in hlo.splitlines():
        for tok in re.findall(r"[(, ]([\w.\-]+)(?=[,)])", ln):
            if tok in names and not ln.strip().startswith(tok + " ="):
                names[tok][1].append(ln.strip())
    return names


def test_decode_b1_and_prefill_reducers_f32_and_never_feed_a_bf16_convert():
    cfg, mesh, progs = _real_programs()
    w, st, pin = _abstract(cfg, mesh)
    n_layers = cfg.num_layers
    for name, prog, args in [("decode_b1", progs.decode[1], (w, st, pg.abstract_decode_input(cfg, mesh, 1))),
                             ("prefill_32", progs.prefill[32], (w, st, pin))]:
        hlo = prog.lower(*args).as_text(dialect="hlo")
        users = _reducer_users(hlo)
        assert users, name
        for r, (rtype, us) in users.items():
            assert not rtype.startswith(("bf16", "f16")), (name, r, rtype)
            direct_bf16 = [u for u in us if re.search(r"= bf16\[[^\]]*\]\S* convert\(", u)]
            assert not direct_bf16, (name, r, direct_bf16[:2])
        via_bits = [r for r, (_, us) in users.items() if any("bitcast-convert(" in u for u in us)]
        # C1 / P2 per layer + the dense layer-0 FFN: their only route to bf16 is the bit-pattern rounding
        assert len(via_bits) >= n_layers + 1, (name, len(via_bits))
        prog.compile(*args)          # CC0 census (reducer_f32, all-gather cap, donated state, KV copies) admits it
        rd = set()
        from ergo_tpu.runtime import hlo_checks
        for s in hlo_checks.collective_summary(prog.compiled.as_text()):
            if s["kind"] in hlo_checks.REDUCER_KINDS:
                rd |= set(s.get("dtypes") or ())
        assert rd <= {"f32", "s32", "u32", "pred"}, (name, rd)


# ------------------------------------------------------------------------------------------------ B4 / L7
def _host(state):
    return [np.asarray(x) for x in jax.tree.leaves(state)]


def _perturb_one_replica(x, device_pos: int, fn):
    """A replicated (P()) array whose copy on one device differs."""
    shards = sorted(x.addressable_shards, key=lambda s: s.device.id)
    base = np.asarray(shards[0].data)
    arrs = [jax.device_put(fn(base) if i == device_pos else base, s.device) for i, s in enumerate(shards)]
    return jax.make_array_from_single_device_arrays(x.shape, x.sharding, arrs)


def test_check_replicas_catches_a_diverged_router_and_keeps_the_state(tiny4):
    cfgd, state_dict = tiny4
    cfg = tiny_config(cfgd)
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, state_dict)
    progs = pg.build_programs(cfg, mesh, None)
    moe_i = next(i for i in range(cfg.num_layers) if cfg.model.is_moe(i))

    st = progs.init_state()
    ids = [int(t) for t in np.random.default_rng(3).integers(12, 400, 20)]
    inp = pg.make_prefill_input(mesh, cp=32, lane=2, tokens=ids, start=0, n_valid=len(ids), finalize=True,
                                max_new=8, temperature=0.0, top_p=1.0, seed=0, thinking_open=False)
    st, _ = progs.prefill[32](w, st, inp)
    before = _host(st)
    st, chk = progs.check_replicas(w, st)
    chk = np.asarray(chk)
    assert (chk == chk[0]).all(), chk
    for a, b in zip(before, _host(st)):                     # L7: the state comes back bit-identical
        np.testing.assert_array_equal(a, b)

    lw = w.layers[moe_i]
    E = lw.ffn.router_bias.shape[0]
    bump = np.zeros((E,), np.float32)
    bump[E - 1] = 1e4                                        # chip 5's router always picks the last expert
    bad_ffn = dataclasses.replace(lw.ffn, router_bias=_perturb_one_replica(lw.ffn.router_bias, 5,
                                                                             lambda b: b + bump))
    w_bad = dataclasses.replace(w, layers=tuple(dataclasses.replace(L, ffn=bad_ffn) if i == moe_i else L
                                                for i, L in enumerate(w.layers)))
    st, chk = progs.check_replicas(w_bad, st)
    chk = np.asarray(chk)
    assert not (chk == chk[0]).all(), "a diverged router replica went unnoticed (B4)"
    for a, b in zip(before, _host(st)):
        np.testing.assert_array_equal(a, b)


# ------------------------------------------------------------------------------------------------ L7 ring > window
def test_ring_wider_than_window_prefill_then_decode():
    from tests.kernels.attention.reference import assert_attn_close, rand_bf16, ref_attention, window_visible
    G, D, W, WR, B = 2, 32, 16, 20, 4
    scale = D ** -0.5

    @jax.jit
    def pre(rk_, rv_, lane, q, kc, vc, start, n_valid):
        cp = q.shape[0]
        rk, kpos = K.ring_context(rk_, lane, start)
        rv, _ = K.ring_context(rv_, lane, start)
        q_pos = start + jnp.arange(cp, dtype=jnp.int32)
        o = api.attend_prefill_local(q, jnp.concatenate([rk, kc]), jnp.concatenate([rv, vc]), q_pos,
                                     jnp.concatenate([kpos, q_pos]), window=W, scale=scale)
        return K.ring_write_prefill(rk_, lane, kc, start, n_valid), K.ring_write_prefill(rv_, lane, vc, start,
                                                                                         n_valid), o

    @jax.jit
    def dec(rk_, rv_, q, kn, vn, lanes, pos, live):
        rk_ = K.ring_write_decode(rk_, kn, lanes, pos, live)
        rv_ = K.ring_write_decode(rv_, vn, lanes, pos, live)
        return rk_, rv_, api.attend_decode_local(q, rk_, rv_, lanes, pos, window=W, scale=scale)

    for cp, n_prompt in ((32, 84), (8, 21), (16, 16)):
        rng = np.random.default_rng(cp * 100 + n_prompt)
        n_dec, lane = 9, 2
        n_total = n_prompt + n_dec
        sq = dict(q=rand_bf16(rng, (n_total, G, D)), k=rand_bf16(rng, (n_total, D), 2.0),
                  v=rand_bf16(rng, (n_total, D)))
        ring_k = jnp.asarray(rand_bf16(rng, (B, WR, D)), jnp.bfloat16)       # stale garbage
        ring_v = jnp.asarray(rand_bf16(rng, (B, WR, D)), jnp.bfloat16)
        out = np.zeros((n_total, G, D), np.float32)
        for start in range(0, n_prompt, cp):
            nv = min(cp, n_prompt - start)
            pad = cp - nv
            q = np.concatenate([sq["q"][start:start + nv], rand_bf16(rng, (pad, G, D))])
            kc = np.concatenate([sq["k"][start:start + nv], rand_bf16(rng, (pad, D), 9.0)])
            vc = np.concatenate([sq["v"][start:start + nv], rand_bf16(rng, (pad, D), 9.0)])
            ring_k, ring_v, o = pre(ring_k, ring_v, jnp.int32(lane), jnp.asarray(q, jnp.bfloat16),
                                    jnp.asarray(kc, jnp.bfloat16), jnp.asarray(vc, jnp.bfloat16), jnp.int32(start),
                                    jnp.int32(nv))
            out[start:start + nv] = np.asarray(o, np.float32)[:nv]
        lanes = jnp.asarray([lane, 1], jnp.int32)
        for t in range(n_dec):
            p = n_prompt + t
            q = np.stack([sq["q"][p], rand_bf16(rng, (G, D))])
            kn = np.stack([sq["k"][p], rand_bf16(rng, (D,))])
            vn = np.stack([sq["v"][p], rand_bf16(rng, (D,))])
            ring_k, ring_v, o = dec(ring_k, ring_v, jnp.asarray(q, jnp.bfloat16), jnp.asarray(kn, jnp.bfloat16),
                                    jnp.asarray(vn, jnp.bfloat16), lanes, jnp.asarray([p, 3], jnp.int32),
                                    jnp.asarray([True, False]))
            out[p] = np.asarray(o, np.float32)[0]
        pos_all = np.arange(n_total)
        ref = ref_attention(sq["q"], sq["k"], sq["v"], window_visible(pos_all, pos_all, W), scale)
        assert_attn_close(out, ref, np.abs(sq["v"]).max(), ulps=1, what=f"ring {WR} > window {W}, cp {cp}")
        rk = np.asarray(ring_k, np.float32)[lane]
        for pp in range(max(0, n_total - WR), n_total):       # the ring holds the last WR positions, slot pos % WR
            np.testing.assert_array_equal(rk[pp % WR], sq["k"][pp])
