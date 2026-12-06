"""Track qdq-kernel: runtime.mxfp8_input_kernel (the MXFP8 qdq of the routed up-GEMM input as one standalone Pallas
kernel on [Tp, H], kernels/mxfp4/qdq.py) is BITWISE equal to the XLA path on CPU.

- kernel == layers.mxfp8_qdq (impl "int" and "cast") and == xla.mxfp8_qdq_block32 (XLA form) on edge blocks: bf16
  subnormal / tiny / huge / zero / -0 / single-nonzero blocks, inf blocks ("int" only: e4m3fn has no inf), f32 input,
  zero padding rows, grids with several row and lane tiles; every grid divides the array (DONT-REPEAT #39);
- MoE level: moe_prefill + moe_decode (b = 1, 5, 8, 16, 20 rows; route_psum and scatter) flag on == off, Pallas
  interpret, (8,4) and (32,1) meshes, both impls, fused epilogue on and off;
- programs: decode[1] / decode[5] / decode[16] (2 calls, state and outputs), check_replicas, prefill (via the state),
  spec_decode verify (tokens, b = 1 and 4 lanes) identical with the flag;
- rounding census: the flag moves 1 lowered point per MoE layer (key field 6), flag off keeps the production pins;
- the real-dim production programs lower for TPU with the kernel present (Mosaic emission);
- must-FAIL mutants: a 64-lane amax in the shared math, and the XLA MoE path / mxfp8_act off are no-ops (same HLO).
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P

from ergo_tpu.config import CHIP
from ergo_tpu.kernels.mxfp4 import qdq as Q
from ergo_tpu.kernels.mxfp4 import xla as X
from ergo_tpu.model import moe as M
from ergo_tpu.model.layers import mxfp8_qdq
from ergo_tpu.model.weights import local_view, weight_specs
from ergo_tpu.runtime import programs as pg
from tests.model.helpers import build_weights, make_mesh, tiny_config as _tiny_config, tiny_dict


def tiny_config(*a, **kw):
    """TINY config with runtime.mxfp8_input_kernel OFF unless given: the reference arm of every flag-on vs flag-off
    comparison here is the old path (the flag is default ON since the 2026-12-04 glue-bundle GO)."""
    kw.setdefault("mxfp8_input_kernel", False)
    return _tiny_config(*a, **kw)


ROOT = Path(__file__).resolve().parents[2]


def _on(cfg, on=True):
    return dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, mxfp8_input_kernel=on))


def _bits(x):
    return np.asarray(jnp.asarray(x).astype(jnp.float32)).view(np.uint32)


def _eq(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.kind == "f" or a.dtype == jnp.bfloat16:
        return np.array_equal(_bits(a), _bits(b))
    return np.array_equal(a, b)


def _edge_rows(t, h, seed=0):
    """bf16 [t, h]: per-32-block exponent spread over the whole bf16 range (subnormals .. near max) plus special
    blocks: all-zero, -0, one nonzero, bf16 subnormal only, max finite, ties at the e4m3 rounding boundary."""
    rng = np.random.default_rng(seed)
    nb = h // 32
    x = rng.standard_normal((t, nb, 32)).astype(np.float32)
    x *= np.exp2(rng.integers(-140, 126, (t, nb, 1))).astype(np.float32)
    x[0, 0] = 0.0
    if nb > 1:
        x[0, 1] = -0.0
    if nb > 2:
        x[0, 2] = 0.0
        x[0, 2, 7] = 3.0
    if t > 1:
        x[1, 0] = np.float32(2.0 ** -133) * rng.integers(-3, 4, 32)        # bf16 subnormals only
        if nb > 1:
            x[1, 1] = np.float32(3.3895314e38) * np.sign(rng.standard_normal(32))
        if nb > 2:
            x[1, 2] = (1.0 + np.arange(32) / 16.0) * 2.0 ** -8                # e4m3 subnormal / tie grid
    return jnp.asarray(x.reshape(t, h), jnp.bfloat16)


# ------------------------------------------------------------------------------------------------ kernel level
SHAPES = [(8, 512), (16, 512), (5, 96), (24, 256), (64, 512), (80, 1024)]


@pytest.mark.parametrize("t,h", SHAPES)
def test_kernel_bitwise_both_impls(t, h):
    x = _edge_rows(t, h, seed=t + h)
    got = Q.mxfp8_qdq_rows(x, interpret=True)
    assert got.dtype == jnp.bfloat16 and got.shape == x.shape
    for impl in ("int", "cast"):
        assert _eq(got, mxfp8_qdq(x, impl)), impl
    assert _eq(got.astype(jnp.float32), X.mxfp8_qdq_block32(x.astype(jnp.float32), in_kernel=False))
    assert np.any(_bits(got) != 0) and np.any(_bits(got) != _bits(x))           # not vacuous


@pytest.mark.parametrize("t,h,max_tn", [(64, 512, 128), (32, 256, 128), (48, 384, 128)])
def test_kernel_multi_tile_grid_bitwise(t, h, max_tn, monkeypatch):
    """Several row AND lane tiles (small element budget): the tile-local 32-blocks are the global blocks."""
    monkeypatch.setattr(Q, "MAX_TILE_ELEMS", 16 * 128)
    x = _edge_rows(t, h, seed=7)
    tm, tn = Q.qdq_tiles(t, h, max_tn=max_tn, max_elems=16 * 128)
    assert (t // tm) * tm == t and (h // tn) * tn == h and t // tm >= 2 and h // tn >= 2, (tm, tn)
    got = Q.mxfp8_qdq_rows(x, interpret=True, max_tn=max_tn)
    assert _eq(got, mxfp8_qdq(x, "int"))


def test_kernel_inf_blocks_follow_int_impl():
    x = np.asarray(_edge_rows(16, 256, seed=3), np.float32)
    x[2, 0:32] = np.inf
    x[3, 32:64:5] = -np.inf
    x = jnp.asarray(x, jnp.bfloat16)
    got = Q.mxfp8_qdq_rows(x, interpret=True)
    assert _eq(got, mxfp8_qdq(x, "int"))
    assert _eq(got.astype(jnp.float32), X.mxfp8_qdq_block32(x.astype(jnp.float32), in_kernel=False))
    assert np.isinf(np.asarray(got, np.float32)[2, 0])


def test_kernel_nan_block_contract():
    """Review finding (qdq-kernel): NaN is outside the bitwise contract. The kernel's butterfly amax (jnp.maximum)
    carries a NaN into its 32-block's scale (sb = 247), so the block's other finite elements flush to +-0 (sign kept)
    while the NaN stays NaN; layers.mxfp8_qdq ("int" and "cast") keeps them quantised on CPU (its reduce-max skips the
    NaN). Every other block stays bitwise. Pinned so a NaN-run variant_parity divergence is not read as a kernel bug."""
    x = np.array(jax.random.normal(jax.random.PRNGKey(7), (16, 256), jnp.float32))
    x[3, 5] = np.nan
    xb = jnp.asarray(x, jnp.bfloat16)
    got = np.asarray(Q.mxfp8_qdq_rows(xb, interpret=True), np.float32)
    blk = np.zeros(got.shape, bool)
    blk[3, 0:32] = True
    for impl in ("int", "cast"):
        ref = np.asarray(mxfp8_qdq(xb, impl), np.float32)
        assert np.array_equal(got[~blk].view(np.uint32), ref[~blk].view(np.uint32))
        assert np.isnan(ref[3, 5]) and np.count_nonzero(ref[3, 0:32][np.isfinite(ref[3, 0:32])]) > 0
    row = got[3, 0:32]
    assert np.isnan(row[5]) and int(np.isnan(row).sum()) == 1
    fin = np.delete(row, 5)
    assert np.all(fin == 0) and np.array_equal(np.signbit(fin), np.signbit(np.delete(np.asarray(xb, np.float32)[3, :32], 5)))


def test_kernel_f32_input_and_padding_rows():
    x = _edge_rows(5, 512, seed=11)
    xp = jnp.pad(x, ((0, 3), (0, 0)))                                           # decode Tp padding rows
    got = Q.mxfp8_qdq_rows(xp, interpret=True)
    assert _eq(got, jnp.pad(mxfp8_qdq(x, "int"), ((0, 3), (0, 0))))
    assert np.all(_bits(got[5:]) == 0)                                          # +0, not -0
    xf = jnp.asarray(np.random.default_rng(4).standard_normal((16, 256)), jnp.float32)
    assert _eq(Q.mxfp8_qdq_rows(xf, interpret=True), mxfp8_qdq(xf, "int"))


def test_tiles_divide_and_reject_bad_shapes():
    """DONT-REPEAT #39: interpret mode does not trap an out-of-range block, so every tile choice must divide."""
    for t in (1, 5, 8, 16, 24, 32, 40, 80, 128, 1024, 1032):
        for h in (32, 96, 128, 512, 8192):
            tm, tn = Q.qdq_tiles(t, h)
            assert t % tm == 0 and h % tn == 0 and (tm == t or tm % 16 == 0) and (tn == h or tn % 128 == 0)
    assert Q.qdq_tiles(8, 8192) == (8, 1024) and Q.qdq_tiles(16, 8192) == (16, 1024)
    assert Q.qdq_tiles(1024, 8192) == (64, 1024)
    with pytest.raises(ValueError, match="h % 32"):
        Q.qdq_tiles(8, 100)
    with pytest.raises(ValueError):
        Q.mxfp8_qdq_rows(jnp.zeros((2, 8, 64), jnp.bfloat16), interpret=True)


def test_kernel_mutant_64_lane_amax_differs(monkeypatch):
    def bad_amax(xa, *, in_kernel):
        m, n = xa.shape
        b = jnp.max(xa.reshape(m, n // 64, 64), axis=-1, keepdims=True)
        return jnp.broadcast_to(b, (m, n // 64, 64)).reshape(m, n)
    x = _edge_rows(16, 512, seed=5)
    monkeypatch.setattr(X, "block32_amax", bad_amax)
    assert not _eq(Q.mxfp8_qdq_rows(x, interpret=True), mxfp8_qdq(x, "int"))


@pytest.mark.parametrize("t", [8, 16, 80, 1024])
def test_kernel_lowers_for_tpu_at_real_dims(t):
    txt = Q.lower_qdq_rows_for_tpu(t, 8192)
    assert "tpu_custom_call" in txt and "mxfp8_qdq_rows" in txt


# ------------------------------------------------------------------------------------------------ MoE level
T = 32
BS = (1, 5, 8, 16, 20)


def _moe_outputs(cfg, mesh, w, layer, xf):
    fw = w.layers[layer].ffn
    spec = weight_specs(cfg).layers[layer].ffn

    def body(fw, xf):
        fw = local_view(fw)
        out = []
        for c in (cfg, _on(cfg)):
            out.append(M.moe_prefill(c, fw, xf, jnp.arange(T) < 20))
            for b in BS:
                out.append(M.moe_decode(c, fw, xf[:b], jnp.ones((b,), bool), "route_psum"))
            out.append(M.moe_decode(c, fw, xf[:8], jnp.arange(8) < 5, "scatter"))
        return out

    n = 2 + len(BS)
    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(spec, P()), out_specs=([P(CHIP)] + [P()] * (n - 1)) * 2,
                              check_vma=False))
    out = f(fw, xf)
    return out[:n], out[n:]


CASES = [((8, 4), "int", True), ((8, 4), "cast", True), ((8, 4), "int", False), ((32, 1), "cast", False)]


@pytest.mark.parametrize("mesh_shape,impl,fused", CASES, ids=[f"{a}x{b}-{i}-fused{f}" for (a, b), i, f in CASES])
def test_moe_bitwise(tiny4, mesh_shape, impl, fused):
    cfgd, state = tiny4
    cfg = tiny_config(cfgd, mesh_shape, kernels={"moe": "pallas"}, mxfp8_impl=impl, mxfp8_fused_epilogue=fused)
    assert not cfg.runtime.mxfp8_input_kernel and M.input_kernel_on(_on(cfg))
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, state)
    rng = np.random.default_rng(1)
    xf = rng.standard_normal((T, cfg.model.hidden_size)).astype(np.float32)
    xf *= np.exp2(rng.integers(-3, 3, (T, 1))).astype(np.float32)
    xf = jnp.asarray(xf, jnp.bfloat16)
    for layer in (1, 3):                                            # MoE local, MoE global
        off, on = _moe_outputs(cfg, mesh, w, layer, xf)
        for i, (a, b) in enumerate(zip(off, on)):
            assert _eq(a, b), (layer, i)
        assert np.any(np.asarray(off[0], np.float32) != 0)


def test_flag_is_a_noop_off_the_pallas_moe_or_without_mxfp8():
    """The kernel is in effect only with mxfp8_act and kernels.moe == "pallas": elsewhere the lowered decode is the
    flag-off text (no hidden program change)."""
    for kern, rt in (({"moe": "xla"}, {}), ({"moe": "pallas"}, {"mxfp8_act": False})):
        cfg = tiny_config(tiny_dict(2), (8, 4), kernels=kern, **rt)
        assert not M.input_kernel_on(_on(cfg))
        mesh = make_mesh(cfg)
        t = [pg.lowered_program_text(c, mesh, "decode") for c in (cfg, _on(cfg))]
        assert t[0] == t[1] and "mxfp8_qdq_rows" not in t[1]
    cfg = tiny_config(tiny_dict(2), (8, 4), kernels={"moe": "pallas"})        # interpret: plain HLO, no kernel name
    mesh = make_mesh(cfg)
    assert pg.lowered_program_text(_on(cfg), mesh, "decode") != pg.lowered_program_text(cfg, mesh, "decode")


# ------------------------------------------------------------------------------------------------ rounding census
@pytest.mark.parametrize("fused", [True, False])
def test_rounding_pin_moves_one_point_per_moe_layer(fused):
    from ergo_tpu.runtime.hlo_checks import count_lowered_rounding
    cfg = tiny_config(tiny_dict(4), (8, 4), kernels={"moe": "pallas"}, mxfp8_fused_epilogue=fused)
    mesh = make_mesh(cfg)
    s0, s1 = pg.rounding_spec(cfg, "decode"), pg.rounding_spec(_on(cfg), "decode")
    assert s0["assert"] and s1["assert"] and s0["key"][5] is False and s1["key"][5] is True
    assert s0["expected"] - s1["expected"] == 3                    # 3 MoE layers of the 4
    for c, s in ((cfg, s0), (_on(cfg), s1)):
        assert count_lowered_rounding(pg.lowered_program_text(c, mesh, "decode")) == s["expected"]
    assert pg.rounding_off_knobs(_on(cfg)) == []


def test_l1_gate_pin_follows_the_effective_kernel_state():
    """Review fix: gates.expected_rounding_points dropped its pin (None -> L1 rounding gate INVALID) whenever the flag
    was set with the Pallas MoE, even without mxfp8_act where the kernel is never in effect and the program equals
    flag-off. The gate and programs.rounding_key must both read moe.input_kernel_on (the one definition)."""
    from ergo_tpu.runtime import gates as G
    n = 4
    for act in (False, True):
        cfg = tiny_config(tiny_dict(n), (8, 4), kernels={"moe": "pallas"}, mxfp8_fused_epilogue=False, mxfp8_act=act)
        on = _on(cfg)
        assert M.input_kernel_on(on) is act
        assert pg.rounding_key(on, "prefill")[5] is M.input_kernel_on(on)
        base = G.expected_rounding_points(cfg, n)
        assert base is not None                                    # flag-off, no fused epilogue: pinned
        assert G.expected_rounding_points(on, n) == (None if act else base)
    cfg = tiny_config(tiny_dict(n), (8, 4), kernels={"moe": "xla"}, mxfp8_fused_epilogue=False)
    assert G.expected_rounding_points(_on(cfg), n) == G.expected_rounding_points(cfg, n) is not None
    fused = tiny_config(tiny_dict(n), (8, 4), kernels={"moe": "pallas"}, mxfp8_fused_epilogue=True, mxfp8_act=False)
    assert G.expected_rounding_points(_on(fused), n) is None      # fused epilogue rule unchanged


def test_real_dims_pins_and_tpu_lowering():
    """Production programs at real dims (4 layers) lowered for TPU with the flag on: the kernel is in the decode and
    prefill text and the lowered reduce-precision count equals the pallas-tpu pin (key field 6 True)."""
    sys.path.insert(0, str(ROOT / "scripts" / "tpu"))
    import lower_real as LR
    from ergo_tpu.kernels.mxfp4.kernel import tpu_v4_info
    from ergo_tpu.runtime.hlo_checks import count_lowered_rounding
    cfg = LR.real_cfg(4, mxfp8_input_kernel=True)
    mesh = LR.cpu_mesh(cfg)
    for kind, arg in (("decode", 16), ("prefill", None)):
        s = pg.rounding_spec(cfg, kind)
        assert s["assert"] and s["key"][1] == "pallas-tpu" and s["key"][5] is True, s
        with tpu_v4_info():
            txt = pg.lowered_program_text(cfg, mesh, kind, arg, platforms=("tpu",))
        assert "mxfp8_qdq_rows" in txt and count_lowered_rounding(txt) == s["expected"], kind
    full = LR.real_cfg(None, mxfp8_input_kernel=True)
    kinds = [pg._layer_kind(full.model, i) for i in range(full.num_layers)]
    assert pg.rounding_spec(full, "decode")["expected"] == (
        7 + 19 * kinds.count("moe/local") + 17 * kinds.count("moe/global-NoPE"))


# ------------------------------------------------------------------------------------------------ programs
@pytest.fixture(scope="module")
def tstate(tmp_path_factory):
    from tests.spec import spec_harness as H
    return H.target_state(str(tmp_path_factory.mktemp("qk_target")))


def _clone(tree):
    return jax.tree.map(lambda a: jax.device_put(np.asarray(a), a.sharding), tree)


@pytest.mark.slow
def test_programs_bitwise_decode_buckets_and_check_replicas(tstate):
    from tests.spec import spec_harness as H
    cfg = tiny_config(tiny_dict(4), (8, 4), kernels={"moe": "pallas"}, batch_lanes=16, decode_lane_buckets=(1, 5, 16))
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, tstate)
    special = H.special_mask(cfg)
    progs = {on: pg.build_programs(_on(cfg, on), mesh, special, admit=False) for on in (False, True)}
    sts = {}
    for on in (False, True):                                       # prefill every lane with each program set
        st = progs[on].init_state()
        for lane in range(16):
            ids = H.prompt(18 + 2 * lane, off=20 + lane, step=(lane % 5) + 3)
            st, *_ = H.prefill(progs[on], _on(cfg, on), mesh, w, st, ids, lane, max_new=100)
        sts[on] = jax.tree.map(np.asarray, st)
    assert all(_eq(a, b) for a, b in zip(jax.tree.leaves(sts[False]), jax.tree.leaves(sts[True]))), "prefill"
    st0 = progs[False].init_state()
    st0 = jax.tree.map(lambda a, v: jax.device_put(v, a.sharding), st0, sts[False])
    perm = [int(x) for x in np.random.default_rng(5).permutation(16)]
    for b, lanes in {1: [7], 5: perm[:5], 16: perm}.items():
        res = []
        for on in (False, True):
            st, outs = _clone(st0), []
            for _ in range(2):
                inp = pg.make_decode_input(mesh, cfg, lanes=lanes, n_steps=cfg.runtime.decode_steps_per_call)
                st, o = progs[on].decode[b](w, st, inp)
                outs.append(jax.tree.map(np.asarray, o))
            assert all(bool(o.health) for o in outs) and sum(int(o.counts.sum()) for o in outs) >= b * 8, (b, on)
            res.append(jax.tree.leaves((outs, jax.tree.map(np.asarray, st))))
        assert len(res[0]) == len(res[1]) and all(_eq(x, y) for x, y in zip(*res)), f"decode[{b}]"
    chk = [np.asarray(progs[on].check_replicas(w, _clone(st0))[1]) for on in (False, True)]
    assert _eq(chk[0], chk[1]) and len(set(int(x) for x in chk[0])) == 1


@pytest.mark.slow
def test_spec_decode_verify_tokens_identical(tmp_path_factory):
    from tests.spec import spec_harness as H
    cfg = H.make_cfg()
    cfg = dataclasses.replace(cfg, runtime=dataclasses.replace(
        cfg.runtime, kernels=dataclasses.replace(cfg.runtime.kernels, moe="pallas")))
    assert pg.spec_on(cfg) and M.input_kernel_on(_on(cfg))
    mesh = make_mesh(cfg)
    st = H.target_state(str(tmp_path_factory.mktemp("qk_spec_t")))
    ds = H.draft_state(str(tmp_path_factory.mktemp("qk_spec_d")))
    w = H.weights(cfg, mesh, st, ds)
    special = H.special_mask(cfg)
    progs = {on: pg.build_programs(_on(cfg, on), mesh, special, admit=False) for on in (False, True)}
    ids = H.prompt(30, off=20, step=9)
    r = [H.run_request(progs[on], _on(cfg, on), mesh, w, ids, max_new=24, spec=True, b=1)[0] for on in (0, 1)]
    assert r[0].tokens == r[1].tokens and r[0].reason == r[1].reason and len(r[0].tokens) > 0
    reqs = [(0, ids, 20), (2, H.prompt(25, off=31, step=5), 20), (3, H.prompt(19, off=44, step=7), 20)]
    m = [H.run_multi(progs[on], _on(cfg, on), mesh, w, reqs, spec=True, b=4) for on in (0, 1)]
    assert {k: v.tokens for k, v in m[0].items()} == {k: v.tokens for k, v in m[1].items()}
    sa = progs[False].init_state()
    t = [progs[on].spec_decode[4].lower(w, sa, pg.abstract_spec_input(cfg, mesh, 4)).as_text() for on in (0, 1)]
    assert t[0] != t[1]                                  # verify really ran the kernel path (interpret: plain HLO)
    n = [x.count("stablehlo.reduce_precision") for x in t]
    assert n[0] - n[1] == 3, n                           # 1 point per MoE layer (3 of 4) moved into the kernel
