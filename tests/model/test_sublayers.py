"""Sharded sublayers on 32 CPU devices vs A's oracle taps (mode="engine"), teacher-forced: each sublayer gets A's
own input tap (`xa` / `xf`) and is compared with A's output tap (`a` / `f`). Dense local / MoE local / MoE global
layers, decode and prefill forms, both meshes."""
from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P

from ergo_tpu.cache import kv as kvc
from ergo_tpu.config import CHIP
from ergo_tpu.model import attention as A
from ergo_tpu.model import dense as Dn
from ergo_tpu.model import moe as M
from ergo_tpu.model.weights import local_view, weight_specs
from tests.model import attn_double
from tests.model.helpers import build_weights, make_mesh, tiny_config

warnings.filterwarnings("ignore", message="Mismatch dtype")
naive = pytest.importorskip("ergo_tpu.reference.naive")

T = 32


def _ref_taps(cfgd, state, ids, upto):
    h = naive.embed(cfgd, state, ids)
    out = []
    for i in range(upto):
        h, taps = naive.layer_forward(cfgd, state, i, h, None, mode="engine")
        out.append({k: (v.float().numpy() if hasattr(v, "float") else np.asarray(v)) for k, v in taps.items()})
    return out


def _f(x):
    return np.asarray(jnp.asarray(x).astype(jnp.float32))


def _ulp_bf16(x):
    """bf16 ulp of |x| (2^(e-7))."""
    e = np.floor(np.log2(np.maximum(np.abs(x), 2.0 ** -100)))
    return 2.0 ** (e - 7)


@pytest.fixture(scope="module", params=[(8, 4), (32, 1)], ids=["8x4", "32x1"])
def setup(request, tiny4):
    cfgd, state = tiny4
    cfg = tiny_config(cfgd, request.param)
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, state)
    ids = list(np.random.default_rng(0).integers(12, cfgd["vocab_size"], T))
    return cfg, mesh, w, _ref_taps(cfgd, state, ids, cfgd["num_hidden_layers"])


def _attn(cfg, mesh, w, i, xa, api):
    kv = kvc.init_kv(cfg, mesh)
    m = cfg.model
    j = m.local_index(i) if m.is_local(i) else m.global_index(i)
    k0, v0 = (kv.local_k[j], kv.local_v[j]) if m.is_local(i) else (kv.global_k[j], kv.global_v[j])
    old = A.attn_api
    A.attn_api = api
    try:
        def body(aw, rc, rs, k, v, xa):
            aw = local_view(aw)
            kvl, a_sh = A.attention_prefill(cfg, i, aw, (rc, rs), xa, (k[0], v[0]), jnp.int32(0), jnp.int32(0),
                                            jnp.int32(T))
            # decode form on the same rows: lanes 0..T-1 is not possible (B=4); use one lane per row position via
            # the prefill cache instead -> decode of the LAST row only, lane 0, after the prefill wrote rows < T-1
            return a_sh

        f = jax.jit(jax.shard_map(body, mesh=mesh,
                                  in_specs=(weight_specs(cfg).layers[i].attn, P(), P(), P(CHIP), P(CHIP), P()),
                                  out_specs=P(CHIP), check_vma=False))
        return _f(f(w.layers[i].attn, w.rope_cos, w.rope_sin, k0, v0, jnp.asarray(xa, jnp.bfloat16)))
    finally:
        A.attn_api = old


@pytest.mark.parametrize("layer", [0, 1, 3], ids=["dense-local", "moe-local", "moe-global"])
def test_attention_prefill_vs_oracle(setup, layer):
    cfg, mesh, w, taps = setup
    t = taps[layer]
    ra = t["a"]
    # flash-normalized attention (= A's oracle and D's Pallas kernels): ulp-level agreement; the remaining 1-ulp
    # differences are f32 summation order (qkv and the 32-way out-projection partial sums)
    a = _attn(cfg, mesh, w, layer, t["xa"], attn_double.API)
    err = np.abs(a - ra).max(-1) / np.abs(ra).max(-1)
    print("flash attention: max row-relative error", err.max(), "frac elements differing", np.mean(a != ra))
    assert err.max() <= 2 ** -7 and np.mean(a != ra) < 0.3
    # D's XLA twins (flash convention since the integration, B note 1): same bound as the double
    from ergo_tpu.kernels.attention import api as real
    a2 = _attn(cfg, mesh, w, layer, t["xa"], real)
    err = np.abs(a2 - ra).max(-1) / np.abs(ra).max(-1)
    print("real D attention: max row-relative error", err.max(), "frac elements differing", np.mean(a2 != ra))
    assert err.max() <= 2 ** -7 and np.mean(a2 != ra) < 0.3


def _ffn(cfg, mesh, w, i, xf):
    fw = w.layers[i].ffn
    spec = weight_specs(cfg).layers[i].ffn
    live = jnp.ones((T,), bool)

    def body(fw, xf):
        fw = local_view(fw)
        if cfg.model.is_moe(i):
            fp = M.moe_prefill(cfg, fw, xf, live)
            fd = M.moe_decode(cfg, fw, xf, live, "route_psum")
            fs = M.moe_decode(cfg, fw, xf, live, "scatter")
            idx, _ = M.route(cfg, fw.gate_kernel, fw.router_bias, xf)
            return fp, fd, fs, idx
        return Dn.dense_prefill(cfg, fw, xf), Dn.dense_decode(cfg, fw, xf), Dn.dense_decode(cfg, fw, xf), \
            jnp.zeros((T, 1), jnp.int32)

    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(spec, P()), out_specs=(P(CHIP), P(), P(), P()),
                              check_vma=False))
    return [np.asarray(x) if x.dtype == jnp.int32 else _f(x) for x in f(fw, jnp.asarray(xf, jnp.bfloat16))]


def _row_err(x, ref):
    return np.abs(x - ref).max(-1) / np.abs(ref).max(-1)


@pytest.mark.parametrize("layer", [0, 1, 2, 3])
def test_ffn_prefill_and_decode_vs_oracle(setup, layer):
    """Dense layer 0 and MoE layers: prefill (owned-route chunks, P4-P6), decode route_psum (C2) and decode scatter
    (C2') vs A's `f` tap from the same `xf`. Differences come only from f32 summation order inside the expert
    GEMMs (K-tiled kernel / 32-way K-split vs one matmul), occasionally amplified by an MXFP8 block re-rounding."""
    cfg, mesh, w, taps = setup
    t = taps[layer]
    fp, fd, fs, idx = _ffn(cfg, mesh, w, layer, t["xf"])
    rf = t["f"]
    for name, x in (("prefill", fp), ("decode", fd), ("scatter", fs)):
        e = _row_err(x, rf)
        print(f"layer {layer} {name}: max row err {e.max():.2e}, p90 {np.percentile(e, 90):.2e}, "
              f"frac elems differing {np.mean(x != rf):.4f}")
        assert np.percentile(e, 90) <= 2 ** -7 and e.max() <= 2 ** -4
        assert np.mean(x != rf) < 0.05
    if cfg.model.is_moe(layer):
        assert np.array_equal(np.sort(idx, -1), np.sort(t["idx"].astype(np.int64), -1))
        assert np.all(_row_err(fs, fd) <= 2 ** -7)                      # route_psum == scatter (~1 bf16 ulp)
        assert np.mean(np.abs(fs - fd) > _ulp_bf16(fd) + 1e-6) < 1e-3


def test_moe_prefill_multi_chunk_and_pad_rows(setup):
    """Several owned-route chunks (traced trip count) == one chunk; pad rows own no routes."""
    cfg, mesh, w, taps = setup
    import dataclasses
    small = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, moe_prefill_route_chunk=32))
    assert small.route_chunk(T) == 32 and cfg.route_chunk(T) >= 32
    xf = jnp.asarray(taps[1]["xf"], jnp.bfloat16)
    fw = w.layers[1].ffn
    spec = weight_specs(cfg).layers[1].ffn
    n_live = 20

    def body(fw, xf):
        fw = local_view(fw)
        live = jnp.arange(T) < n_live
        a = M.moe_prefill(small, fw, xf, live)
        b = M.moe_prefill(cfg, fw, xf, live)
        c = M.moe_decode(cfg, fw, xf, live, "route_psum")
        return a, b, c

    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(spec, P()), out_specs=(P(CHIP), P(CHIP), P()),
                              check_vma=False))
    a, b, c = (_f(x) for x in f(fw, xf))
    assert np.array_equal(a, b)
    # live rows: as with all rows live; pad rows: shared expert only (no routed contribution)
    full = _ffn(cfg, mesh, w, 1, taps[1]["xf"])[0]
    assert np.array_equal(a[:n_live], full[:n_live])
    assert np.all(np.abs(c[:n_live] - full[:n_live]) <= _ulp_bf16(full[:n_live]) + 1e-6)
    assert not np.array_equal(a[n_live:], full[n_live:])
