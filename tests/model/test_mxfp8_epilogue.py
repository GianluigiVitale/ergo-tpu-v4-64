"""Audit 2026-12-03 #5: RuntimeConfig.mxfp8_fused_epilogue (relu^2 + MXFP8 qdq of the routed down-GEMM input in the
up-kernel epilogue) is BITWISE equal to the unfused production path on CPU: routed MoE decode at b = 1, 5, 8, 16 rows
(m = 8, 16) and prefill panels, (8,4) and (32,1) meshes (I_f 128 / 512: 1 and 4 N tiles), Pallas interpret and XLA
backends, mxfp8_impl "int" and "cast"; and the full model's prefill + decode logits. The flag OFF keeps the
production HLO (tests/spec/test_spec_hlo_identity.py golden)."""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P

from ergo_tpu.cache import kv as kvc
from ergo_tpu.config import CHIP
from ergo_tpu.model import moe as M
from ergo_tpu.model.weights import local_view, weight_specs
from tests.model.helpers import build_weights, make_mesh, run_decode, run_prefill, tiny_config

T = 32
BS = (1, 5, 8, 16)


def _fused(cfg, on=True):
    return dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, mxfp8_fused_epilogue=on))


_tiny_config = tiny_config


def tiny_config(*a, **k):
    """The unfused side of every comparison (the flag defaults ON since 2026-12-03)."""
    return _fused(_tiny_config(*a, **k), False)


def _bits(x):
    a = np.asarray(jnp.asarray(x).astype(jnp.float32))
    return a.view(np.uint32)


def _moe_outputs(cfg, mesh, w, layer, xf):
    fw = w.layers[layer].ffn
    spec = weight_specs(cfg).layers[layer].ffn
    n_live = 20

    def body(fw, xf):
        fw = local_view(fw)
        out = []
        for c in (cfg, _fused(cfg)):
            out.append(M.moe_prefill(c, fw, xf, jnp.arange(T) < n_live))
            for b in BS:
                out.append(M.moe_decode(c, fw, xf[:b], jnp.ones((b,), bool), "route_psum"))
            out.append(M.moe_decode(c, fw, xf[:8], jnp.arange(8) < 5, "scatter"))
        return out

    n = 2 + len(BS)
    specs = ([P(CHIP)] + [P()] * (n - 1)) * 2
    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(spec, P()), out_specs=specs, check_vma=False))
    out = f(fw, xf)
    return out[:n], out[n:]


CASES = [((8, 4), "pallas", "int"), ((8, 4), "pallas", "cast"), ((32, 1), "pallas", "int"), ((8, 4), "xla", "int"),
         ((32, 1), "xla", "cast")]


@pytest.mark.parametrize("mesh_shape,backend,impl", CASES, ids=[f"{a}x{b}-{k}-{i}" for (a, b), k, i in CASES])
def test_moe_fused_epilogue_bitwise(tiny4, mesh_shape, backend, impl):
    cfgd, state = tiny4
    cfg = tiny_config(cfgd, mesh_shape, kernels={"moe": backend}, mxfp8_impl=impl)
    assert not cfg.runtime.mxfp8_fused_epilogue                    # unfused side (tiny_config pins it)
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, state)
    rng = np.random.default_rng(1)
    xf = rng.standard_normal((T, cfg.model.hidden_size)).astype(np.float32)
    xf *= np.exp2(rng.integers(-3, 3, (T, 1))).astype(np.float32)
    xf = jnp.asarray(xf, jnp.bfloat16)
    for layer in (1, 3):                                            # MoE local, MoE global
        off, on = _moe_outputs(cfg, mesh, w, layer, xf)
        for i, (a, b) in enumerate(zip(off, on)):
            assert np.array_equal(_bits(a), _bits(b)), (layer, i)
        assert np.any(np.asarray(off[0], np.float32) != 0)


def test_fused_epilogue_mutant_is_detected(tiny4, monkeypatch):
    """must-FAIL: the same comparison with a wrong-scale-block (64-lane) qdq in the epilogue differs."""
    from ergo_tpu.kernels.mxfp4 import xla as X
    cfgd, state = tiny4
    cfg = tiny_config(cfgd, (32, 1), kernels={"moe": "xla"})
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, state)
    xf = jnp.asarray(np.random.default_rng(2).standard_normal((T, cfg.model.hidden_size)), jnp.bfloat16)

    def bad_amax(xa, *, in_kernel):
        m, n = xa.shape
        b = jnp.max(xa.reshape(m, n // 64, 64), axis=-1, keepdims=True)
        return jnp.broadcast_to(b, (m, n // 64, 64)).reshape(m, n)

    monkeypatch.setattr(X, "block32_amax", bad_amax)
    off, on = _moe_outputs(cfg, mesh, w, 1, xf)
    assert not all(np.array_equal(_bits(a), _bits(b)) for a, b in zip(off, on))


@pytest.mark.parametrize("impl", ["int", "cast"])
def test_model_logits_bitwise_prefill_and_decode(tiny4, impl):
    """Whole model (4 TINY layers, Pallas interpret MoE): prefill logits and 3 decode steps at b = 4 lanes."""
    cfgd, state = tiny4
    cfg0 = tiny_config(cfgd, (8, 4), kernels={"moe": "pallas"}, mxfp8_impl=impl)
    mesh = make_mesh(cfg0)
    w = build_weights(cfg0, mesh, state)
    ids = list(np.random.default_rng(3).integers(12, cfgd["vocab_size"], T))
    res = []
    for cfg in (cfg0, _fused(cfg0)):
        kv = kvc.init_kv(cfg, mesh)
        logs = []
        for lane in range(cfg.runtime.batch_lanes):
            kv, lg, _ = run_prefill(cfg, mesh, w, kv, ids[lane:] + ids[:lane], lane=lane)
            logs.append(lg)
        b = cfg.runtime.batch_lanes
        tok = [int(np.argmax(lg[-1])) for lg in logs]
        for step in range(3):
            kv, lg, _ = run_decode(cfg, mesh, w, kv, tok, list(range(b)), [T + step] * b, [True] * b)
            logs.append(lg)
            tok = [int(t) for t in np.argmax(lg, -1)]
        res.append(logs)
    for a, b in zip(*res):
        assert np.array_equal(np.asarray(a, np.float32).view(np.uint32), np.asarray(b, np.float32).view(np.uint32))
    # not vacuous: the fused program really moved the relu2 / qdq rounding points (2 per MoE call) into the kernel
    from tests.model.helpers import _api, _prefill_prog
    n_rp = []
    for cfg in (cfg0, _fused(cfg0)):
        z = jnp.int32(0)
        txt = _prefill_prog(cfg, mesh, False, _api()).lower(w, kvc.init_kv(cfg, mesh), jnp.zeros((T,), jnp.int32), z,
                                                            z, jnp.int32(T)).as_text()
        n_rp.append(txt.count("stablehlo.reduce_precision"))
    assert n_rp[1] < n_rp[0], n_rp
