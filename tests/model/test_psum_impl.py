"""PLAN PX1: RuntimeConfig.chip_psum_impl "flat" | "hier" and layers.psum_chip dispatch (CPU, 32 devices).

hier (psum over FEATURE, then over EXPERT) computes the same all-chip sum as flat in a different f32 order: equal
within f32 tolerance, identical copies on every chip, and the default (flat) lowers to exactly the HLO it had before
the flag existed (one all-reduce over all chips; production unchanged)."""
from __future__ import annotations

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from ergo_tpu.config import CHIP, CHIP_PSUM_IMPLS, EXPERT, FEATURE, Config, ModelConfig, RuntimeConfig
from ergo_tpu.model.layers import psum_chip
from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME

MESHES = [(8, 4), (4, 8), (32, 1), (1, 32)]


def _mesh(shape) -> Mesh:
    return Mesh(np.array(jax.devices()[: shape[0] * shape[1]]).reshape(shape), (EXPERT, FEATURE))


def _prog(mesh, impl, op=psum_chip):
    return jax.jit(jax.shard_map(lambda x: op(x[0], impl)[None], mesh=mesh, in_specs=P(CHIP), out_specs=P(CHIP),
                                 check_vma=False))


def _data(mesh, n=4096, seed=0, scale_spread=True):
    c = mesh.devices.size
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((c, n)).astype(np.float32)
    if scale_spread:                       # magnitudes over 6 decades: summation order shows up in the low bits
        x *= (10.0 ** rng.uniform(-3, 3, (c, 1))).astype(np.float32)
    return x, jax.device_put(x, NamedSharding(mesh, P(CHIP)))


@pytest.mark.parametrize("shape", MESHES, ids=[f"{a}x{b}" for a, b in MESHES])
def test_hier_equals_flat_within_f32(shape):
    mesh = _mesh(shape)
    x_np, x = _data(mesh)
    flat = np.asarray(_prog(mesh, "flat")(x))
    hier = np.asarray(_prog(mesh, "hier")(x))
    ref = x_np.astype(np.float64).sum(0)
    absmax = np.abs(x_np).max(0).astype(np.float64)        # error scale of a 32-term f32 sum
    for name, y in (("flat", flat), ("hier", hier)):
        for c in range(y.shape[0]):                          # every chip holds the full sum, bitwise identical
            assert np.array_equal(y[c].view(np.uint32), y[0].view(np.uint32)), (name, c)
        err = np.abs(y[0].astype(np.float64) - ref)
        assert np.all(err <= 32 * 2.0 ** -23 * 32 * absmax + 1e-30), (name, float((err / absmax).max()))
    d = np.abs(hier[0].astype(np.float64) - flat[0])
    assert np.all(d <= 64 * 2.0 ** -23 * 32 * absmax), float((d / absmax).max())


def test_hier_is_exact_on_integers():
    """Integer-valued f32 (exact sums): hier == flat bitwise, so any difference is only summation order."""
    mesh = _mesh((8, 4))
    c = mesh.devices.size
    x_np = np.random.default_rng(3).integers(-1000, 1000, (c, 512)).astype(np.float32)
    x = jax.device_put(x_np, NamedSharding(mesh, P(CHIP)))
    flat = np.asarray(_prog(mesh, "flat")(x))[0]
    hier = np.asarray(_prog(mesh, "hier")(x))[0]
    np.testing.assert_array_equal(flat, x_np.sum(0))
    np.testing.assert_array_equal(hier, flat)


def _n_all_reduce(text: str) -> int:
    return len(re.findall(r"stablehlo\.all_reduce|\ball-reduce(?:-start)?\(", text))


def test_default_is_flat_and_production_hlo_unchanged():
    mesh = _mesh((8, 4))
    _, x = _data(mesh, n=256)
    before = jax.jit(jax.shard_map(lambda v: lax.psum(v[0], CHIP)[None], mesh=mesh, in_specs=P(CHIP),
                                   out_specs=P(CHIP), check_vma=False))       # psum_chip as it was before PX1
    txt_before = before.lower(x).as_text()
    for impl in (None, "flat", Config(ModelConfig(), RuntimeConfig())):
        txt = _prog(mesh, impl).lower(x).as_text()
        assert txt == txt_before, impl
    assert _n_all_reduce(txt_before) == 1
    hier = _prog(mesh, "hier").lower(x)
    assert _n_all_reduce(hier.as_text()) == 2
    assert _n_all_reduce(hier.compile().as_text()) == 2            # not folded back into one all-reduce


def test_psum_chip_takes_config_and_rejects_unknown():
    mesh = _mesh((8, 4))
    _, x = _data(mesh, n=128)
    cfg_h = Config.load(TINY, **dict(TINY_RUNTIME, chip_psum_impl="hier"))
    a = np.asarray(_prog(mesh, cfg_h)(x))
    b = np.asarray(_prog(mesh, "hier")(x))
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="chip_psum_impl"):
        _prog(mesh, "ring")(x)


def test_config_field_default_validate_and_round_trip():
    assert CHIP_PSUM_IMPLS[:2] == ("flat", "hier") and set(CHIP_PSUM_IMPLS) >= {"hier_ob", "rd", "hier_rd"}
    assert RuntimeConfig().chip_psum_impl == "flat"
    cfg = Config.load(TINY, **dict(TINY_RUNTIME, chip_psum_impl="hier"))
    cfg.validate(device_count=32)
    rt = cfg.runtime
    assert RuntimeConfig.from_json(rt.to_json()) == rt and rt.to_json()["chip_psum_impl"] == "hier"
    with pytest.raises(ValueError, match="chip_psum_impl"):
        Config.load(TINY, **dict(TINY_RUNTIME, chip_psum_impl="bogus")).validate(device_count=32)


def test_hier_inside_jnp_math_matches_flat_mean():
    """psum_chip in a reduction chain (as the decode combine uses it): mean |hier - flat| at f32 rounding level."""
    mesh = _mesh((8, 4))
    _, x = _data(mesh, n=2048, scale_spread=False)

    def chain(v, impl):
        y = v
        for _ in range(4):
            y = jnp.tanh(psum_chip(y, impl) / 32.0) + v
        return y
    fl = np.asarray(_prog(mesh, "flat", chain)(x))
    hi = np.asarray(_prog(mesh, "hier", chain)(x))
    assert np.abs(fl - hi).max() <= 1e-5


def test_model_decode_with_hier_psum(tiny4):
    """P1 on the TINY model: runtime.chip_psum_impl="hier" reaches every model psum_chip call (the 6 call sites pass
    their cfg; no monkeypatch). Prefill's psum_chip calls (embedding, head gather) have one non-zero term per element,
    so they are order-exact; the decode C1 (attention out) and C2 (MoE combine) psums are where hier changes the f32
    order. Decode logits of 4 lanes: flat vs hier within the decode-consistency tolerance (MXFP8 off)."""
    from ergo_tpu.cache import kv as kvc
    from tests.model.helpers import build_weights, make_mesh, prefill_chunks, run_decode, tiny_config
    cfgd, state = tiny4
    cfg = tiny_config(cfgd, (8, 4), mxfp8_act=False)
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, state)
    prompts = [list(np.random.default_rng(s).integers(12, 512, n)) for s, n in ((1, 20), (2, 37), (3, 9), (4, 50))]
    kv = kvc.init_kv(cfg, mesh)
    for lane, p in enumerate(prompts):
        kv, _ = prefill_chunks(cfg, mesh, w, kv, p, 32, lane=lane)
    nxt = [int(p[-1]) % 500 + 12 for p in prompts]
    args = (nxt, [0, 1, 2, 3], [len(p) for p in prompts], [True] * 4)
    _, lg_flat, h_flat = run_decode(cfg, mesh, w, kv, *args)
    cfg_h = tiny_config(cfgd, (8, 4), mxfp8_act=False, chip_psum_impl="hier")   # new cfg: no cached program reuse
    _, lg_hier, h_hier = run_decode(cfg_h, mesh, w, kv, *args)
    assert not np.array_equal(h_flat, h_hier), "hier changed nothing: the cfg did not reach the decode psums"
    rel = np.abs(h_flat - h_hier).max(-1) / np.abs(h_flat).max(-1)
    d = np.abs(lg_flat - lg_hier).max(-1)
    print(f"decode flat vs hier: last-residual max rel {rel.max():.2e}, max |dlogit| per lane {np.round(d, 4)}")
    assert d.max() <= 0.15 and np.median(d) <= 0.075


@pytest.mark.parametrize("impl", ["hier_ob", "rd", "hier_rd"])
@pytest.mark.parametrize("shape", MESHES, ids=[f"{a}x{b}" for a, b in MESHES])
def test_new_impls_equal_flat_and_replicas_identical(shape, impl):
    mesh = _mesh(shape)
    x_np, x = _data(mesh)
    y = np.asarray(_prog(mesh, impl)(x))
    flat = np.asarray(_prog(mesh, "flat")(x))
    absmax = np.abs(x_np).max(0).astype(np.float64)
    for c in range(y.shape[0]):
        assert np.array_equal(y[c].view(np.uint32), y[0].view(np.uint32)), (impl, c)
    assert np.all(np.abs(y[0].astype(np.float64) - flat[0]) <= 64 * 2.0 ** -23 * 32 * absmax)


def test_rd_impls_lower_to_permutes_and_hier_ob_keeps_two_all_reduces():
    mesh = _mesh((8, 4))
    _, x = _data(mesh)

    def census(impl):
        t = _prog(mesh, impl).lower(x).compile().as_text()
        ar = len(re.findall(r" all-reduce(?:-start)?\(", t))
        cp = len(re.findall(r" collective-permute(?:-start)?\(", t))
        return ar, cp
    assert census("rd") == (0, 5), census("rd")
    assert census("hier_rd") == (1, 3), census("hier_rd")
    assert census("hier_ob")[0] == 2, census("hier_ob")
