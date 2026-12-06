"""Track row-gather (glue levers 3+4): RuntimeConfig.moe_row_gather (default ON since the 2026-12-04 glue-bundle GO)
runs the decode route_psum MoE's two row gathers through the Pallas scalar-prefetch row-DMA kernel
(ergo_tpu/kernels/gather.py):

- kernel == XLA reference (jnp.take mode="clip" + where(mask, ., 0)), bitwise, both DMA shapes ("row", "tile"), on
  edge cases: indices < 0, >= N, int32 extremes, N and M not multiples of 8, M = 1, all masked, two tables, NaN /
  -0.0 / inf rows, f32 and int32; the indices handed to pallas_call are inside each row's table (DR#39: interpret
  mode clamps an out-of-range DMA silently, a TPU halts);
- moe_decode route_psum flag on == off, bitwise, b = 1, 5, 8, 16 (with dead lanes), (8,4) and (32,1) meshes, MoE
  local + global layers, both DMA shapes, and with an expert_placement v2 (hot-expert replicas); must-FAIL mutant
  (wrong source row) differs;
- programs: decode b1/b5/b16, check_replicas, prefill (untouched path) and spec_decode verify bitwise flag on vs off;
  the C2 psum payload (all-reduce operand shapes) is unchanged; the XLA MoE path is a no-op (identical lowered text);
- the kernel EMITS Mosaic MLIR at the real call shapes (emission only: the libtpu layout passes and any TPU DMA race
  are not covered on CPU; TPU steps: aot_compile_kernels.py --only row_gather, then row_gather_parity.py, whose
  CPU-interpret smoke runs here); the whole real-dim production decode with the flag on: scripts/rounding_pins.py
  --signature pallas-tpu --runtime-json (handover).
"""
from __future__ import annotations

import dataclasses
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P

from ergo_tpu.config import CHIP
from ergo_tpu.kernels import gather as G
from ergo_tpu.model import moe as M
from ergo_tpu.model.weights import local_view, weight_specs
from ergo_tpu.runtime import programs as pg
from tests.model.helpers import build_weights, make_mesh, tiny_config as _tiny_config, tiny_dict
from tests.spec import spec_harness as H

def tiny_config(*a, **kw):
    """TINY config with runtime.moe_row_gather OFF unless given: the reference arm of every flag-on vs flag-off
    comparison here is the old path (the flag is default ON since the 2026-12-04 glue-bundle GO)."""
    kw.setdefault("moe_row_gather", False)
    return _tiny_config(*a, **kw)


DMAS = ("row", "tile")
T = 32
BS = (1, 5, 8, 16)


def _on(cfg, on=True, dma="row"):
    k = dataclasses.replace(cfg.runtime.kernels, row_gather_dma=dma)
    return dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, moe_row_gather=on, kernels=k))


def _bits(x):
    a = np.asarray(x)
    if a.dtype == jnp.bfloat16:
        a = a.astype(np.float32)
    return a.view(np.uint32) if a.dtype.itemsize == 4 else a


def _eq(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(_bits(a), _bits(b))


# ------------------------------------------------------------------------------------------------------ kernel
def _table(rng, n, d, dtype=np.float32):
    if dtype == np.int32:
        return rng.integers(-2**31, 2**31 - 1, (n, d), dtype=np.int64).astype(np.int32)
    t = rng.standard_normal((n, d)).astype(np.float32)
    t[min(1, n - 1), :3] = -0.0
    t[n // 2, 5] = np.nan
    t[n - 1, 7] = np.inf
    t[0, 9] = np.float32(np.uint32(0x7fc01234).view(np.float32))      # NaN payload
    return t


EDGE = [  # (table rows, D, indices, masked fraction)
    ((13,), 256, [0, 3, 4, -7, 12, 13, 99, 2, 1, 4, 5, 6], 0.3),
    ((8,), 128, [7], 0.0),
    ((256,), 512, list(range(-3, 9)) + [255, 256, 2**31 - 1, -2**31], 0.0),
    ((5, 13), 256, [0, 3, 4, -7, 12, 13, 99, 2, 1, 4, 5, 6, 0, 0, 1], 0.4),
    ((16, 1), 128, [3, 0, 15, 1, 16, -1, 2, 2, 9], 1.0),               # all masked
]


@pytest.mark.parametrize("dma", DMAS)
@pytest.mark.parametrize("case", range(len(EDGE)))
@pytest.mark.parametrize("dtype", [np.float32, np.int32])
def test_kernel_bitwise_vs_xla(dma, case, dtype):
    sizes, D, idx, frac = EDGE[case]
    rng = np.random.default_rng(case)
    tabs = tuple(_table(rng, n, D, dtype) for n in sizes)
    idx = np.asarray(idx, np.int64).astype(np.int32)
    M_ = len(idx)
    mask = rng.random(M_) >= frac if frac < 1 else np.zeros(M_, bool)
    src = rng.integers(0, len(tabs), M_).astype(np.int32) if len(tabs) > 1 else None
    for mk in ((None, mask) if frac else (None,)):
        got = G.row_gather(tabs, idx, mk, src, dma=dma, interpret=True)
        ref = G.row_gather_xla(tabs, idx, mk, src)
        assert got.shape == (M_, D) and _eq(got, ref), (dma, case, mk is None)


def test_kernel_indices_clipped_before_the_dma(monkeypatch):
    """DR#39: the scalar-prefetch indices given to pallas_call are inside the row's own table, for both DMA shapes."""
    seen = []
    real = G.pl.pallas_call

    def spy(kernel, **kw):
        f = real(kernel, **kw)

        def run(idx, src, msk, *tabs):
            sizes = np.asarray([t.shape[0] for t in tabs])
            i, s = np.asarray(idx), np.asarray(src)
            seen.append(bool(((i >= 0) & (i < sizes[s])).all()) and bool(((s >= 0) & (s < len(tabs))).all()))
            return f(idx, src, msk, *tabs)
        return run

    monkeypatch.setattr(G.pl, "pallas_call", spy)
    rng = np.random.default_rng(0)
    tabs = (_table(rng, 13, 128), _table(rng, 3, 128))
    idx = np.array([-5, 13, 2**31 - 1, -2**31, 12, 3, 2, 0], np.int32)
    src = np.array([0, 0, 0, 0, 1, 1, 7, -2], np.int32)                     # src out of range is clipped too
    for dma in DMAS:
        got = G.row_gather(tabs, idx, None, src, dma=dma, interpret=True)
        assert _eq(got, G.row_gather_xla(tabs, idx, None, src))        # the reference clips src like the kernel
    assert seen == [True, True]


def test_xla_reference_clips_src_like_the_kernel():
    """Review fix: row_gather_xla used to fall back to table 0 for src >= len(tables) while the kernel reads the last
    table (it clips src); the reference must pin the kernel's semantics, out-of-range src included."""
    rng = np.random.default_rng(3)
    tabs = (_table(rng, 13, 128), _table(rng, 5, 128), _table(rng, 3, 128))
    idx = np.array([1, 2, 4, 0, 7, -1], np.int32)
    src = np.array([3, 99, -1, -2**31, 2**31 - 1, 2], np.int32)
    want = np.stack([tabs[2][1], tabs[2][2], tabs[0][4], tabs[0][0], tabs[2][2], tabs[2][0]])
    assert _eq(G.row_gather_xla(tabs, idx, None, src), want)
    for dma in DMAS:
        assert _eq(G.row_gather(tabs, idx, None, src, dma=dma, interpret=True), want), dma


def test_kernel_mosaic_mlir_emission_only_at_real_dims():
    """MLIR EMISSION ONLY, NOT evidence that the kernel compiles or is correct on TPU. jax 0.11.2 only serializes the
    tpu-dialect module (mosaic-serde); infer-memref-layout / apply-vector-layout run inside libtpu at compile time, and
    interpret mode cannot show a TPU DMA race (DR#39). The TPU evidence is scripts/tpu/aot_compile_kernels.py --only
    row_gather (compile) then scripts/tpu/row_gather_parity.py (bitwise, every row) on one TPU host.
    Shapes: expert_norm [256, 8192] f32 x 128 rows, payload (yp [32*16, 8192], sp [16, 8192]) x 144 rows; b1 too."""
    from ergo_tpu.kernels.mxfp4.kernel import tpu_v4_info
    f32 = jnp.float32
    cases = [((jax.ShapeDtypeStruct((256, 8192), f32),), 128, False),
             ((jax.ShapeDtypeStruct((256, 8192), f32),), 8, False),
             ((jax.ShapeDtypeStruct((512, 8192), f32), jax.ShapeDtypeStruct((16, 8192), f32)), 144, True),
             ((jax.ShapeDtypeStruct((256, 8192), f32), jax.ShapeDtypeStruct((1, 8192), f32)), 9, True)]
    for dma in DMAS:
        for tabs, m, two in cases:
            def f(tabs, idx, mask, src):
                return G.row_gather(tabs, idx, mask, src if two else None, dma=dma, interpret=False)
            args = (tabs, jax.ShapeDtypeStruct((m,), jnp.int32), jax.ShapeDtypeStruct((m,), bool),
                    jax.ShapeDtypeStruct((m,), jnp.int32))
            with tpu_v4_info():
                txt = jax.jit(f).trace(*args).lower(lowering_platforms=("tpu",)).as_text()
            assert "tpu_custom_call" in txt, (dma, m)


def _load_script(name):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "scripts" / "tpu" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_rg_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_aot_compile_script_covers_row_gather(tmp_path):
    """Review fix (TPU step 1): the L1a AOT-compile script enumerates row_gather in both DMA shapes at the four real call
    shapes (expert_norm b16/b1, payload b16/b1); on CPU it can only emit MLIR and says so (mode lower_only)."""
    aot = _load_script("aot_compile_kernels")
    cases = aot.row_gather_cases()
    assert {(c["dma"], c["name"]) for c in cases} == {(d, n) for d in DMAS for n in
                                                       ("expert_norm_b16", "expert_norm_b1", "payload_b16", "payload_b1")}
    assert {(c["m"], tuple(c["sizes"]), c["D"]) for c in cases} == {(128, (256,), 8192), (8, (256,), 8192),
                                                                     (144, (512, 16), 8192), (9, (256, 1), 8192)}
    out = tmp_path / "aot.json"
    assert aot.main(["--only", "row_gather", "--out", str(out)]) == 0
    import json
    rep = json.loads(out.read_text())
    assert rep["mode"] == "lower_only" and rep["ok"] and rep["n"] == 8


def test_row_gather_parity_script_cpu_interpret_smoke():
    """Review fix (TPU step 2): the on-host bitwise parity script runs end to end (here in interpret mode, labelled NOT
    TPU evidence) over its tile-aliasing / duplicate / masked / out-of-range patterns, checking every row against
    both the XLA and a numpy reference; and its check does catch a wrong row."""
    par = _load_script("row_gather_parity")
    rep = par.run(d=128, seeds=1)
    assert rep["mode"] == "interpret" and "NOT TPU" in rep["label"]
    assert rep["ok"] and rep["n"] == len(par.SHAPES) * len(DMAS) * len(par.PATTERNS), rep["n_failed"]
    rng = np.random.default_rng(0)
    for name, sizes, m in par.SHAPES:                                    # patterns hit what they claim
        idx, mask, _ = par.make_indices("same_tile", sizes, m, rng)
        assert len(set((idx // 8).tolist())) <= 2 and len(set(idx.tolist())) <= 16
        idx, mask, src = par.make_indices("mixed", sizes, m, rng)
        assert (~mask).any() and ((idx < 0) | (idx >= sizes[0])).any() or m < 16
    real = G.row_gather
    try:                                                                 # mutant: out rows m, m+1 swapped
        G.row_gather = lambda *a, **k: real(*a, **k)[jnp.arange(a[1].shape[0]) ^ 1]
        bad = par.run(d=128, seeds=1, shapes=par.SHAPES[:1], patterns=("sequential",), dmas=("row",))
    finally:
        G.row_gather = real
    assert not bad["ok"] and bad["cases"][0]["n_bad_rows"] > 0


# ------------------------------------------------------------------------------------------------- moe level
def _moe_outputs(cfg, mesh, w, layer, xf, dma):
    fw = w.layers[layer].ffn
    spec = weight_specs(cfg).layers[layer].ffn
    lives = [jnp.ones((b,), bool) for b in BS] + [jnp.arange(8) < 5, jnp.arange(16) % 3 != 1]

    def body(fw, xf):
        fw = local_view(fw)
        out = []
        for c in (cfg, _on(cfg, True, dma)):
            for lv in lives:
                out.append(M.moe_decode(c, fw, xf[:lv.shape[0]], lv, "route_psum", layer=layer))
        return out

    n = len(lives)
    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(spec, P()), out_specs=[P()] * (2 * n), check_vma=False))
    out = f(fw, xf)
    return out[:n], out[n:]


def _xf(cfg, seed=1):
    rng = np.random.default_rng(seed)
    xf = rng.standard_normal((T, cfg.model.hidden_size)).astype(np.float32)
    xf *= np.exp2(rng.integers(-3, 3, (T, 1))).astype(np.float32)
    return jnp.asarray(xf, jnp.bfloat16)


@pytest.mark.parametrize("mesh_shape,dma", [((8, 4), "row"), ((8, 4), "tile"), ((32, 1), "row"), ((32, 1), "tile")])
def test_moe_decode_bitwise(tiny4, mesh_shape, dma):
    cfgd, state = tiny4
    cfg = tiny_config(cfgd, mesh_shape, kernels={"moe": "pallas"})
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, state)
    xf = _xf(cfg)
    for layer in (1, 3):                                            # MoE local, MoE global
        off, on = _moe_outputs(cfg, mesh, w, layer, xf, dma)
        for i, (a, b) in enumerate(zip(off, on)):
            assert _eq(a, b), (layer, i)
        assert np.any(np.asarray(off[0], np.float32) != 0)


def test_moe_decode_bitwise_with_hot_expert_replicas(tiny4, tmp_path):
    """expert_placement v2 (permuted slots + hot-expert replicas: route_slot / ownership move per step) flag on == off."""
    from tests.model.test_expert_placement import _moe_layers, perm_slots
    from tests.model.test_expert_replicas import _hot_reps, _moved_routes, write2
    cfgd, state = tiny4
    E, rows = cfgd["num_experts"], 8
    cfg0 = tiny_config(cfgd, (8, 4), kernels={"moe": "pallas"})
    mesh = make_mesh(cfg0)
    w0 = build_weights(cfg0, mesh, state)
    layers = _moe_layers(cfgd)[:2]
    slots = perm_slots(E, rows, layers, seed=11)
    reps = _hot_reps(cfg0, w0, layers, slots, E, rows, lambda x: _xf(cfg0, 100 + x), rows + 1)
    cfgr = tiny_config(cfgd, (8, 4), kernels={"moe": "pallas"},
                       expert_placement=write2(tmp_path, "r", slots, reps, E, E // rows, (8, 4), "parallel"))
    wr = build_weights(cfgr, mesh, state)
    for layer in layers:
        xf = _xf(cfg0, 100 + layer)
        assert _moved_routes(cfgr, wr, layer, xf, 16) > 0
        off, on = _moe_outputs(cfgr, mesh, wr, layer, xf, "row")
        for i, (a, b) in enumerate(zip(off, on)):
            assert _eq(a, b), (layer, i)


def test_moe_decode_mutant_is_detected(tiny4, monkeypatch):
    """must-FAIL: the payload gather reading the neighbouring yp row (flat index + 1, clipped) differs."""
    cfgd, state = tiny4
    cfg = tiny_config(cfgd, (8, 4), kernels={"moe": "pallas"})
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, state)
    real = M._rg

    def bad(cfg_, tables, idx, mask=None, src=None):
        if isinstance(tables, tuple):
            idx = idx + jnp.where(src == 0, 1, 0)
        return real(cfg_, tables, idx, mask, src)

    monkeypatch.setattr(M, "_rg", bad)
    off, on = _moe_outputs(cfg, mesh, w, 1, _xf(cfg), "row")
    assert not all(_eq(a, b) for a, b in zip(off, on))


def test_flag_needs_the_pallas_moe():
    """XLA MoE path: the flag is a no-op (identical lowered decode); Pallas: the kernel is in the program."""
    cfg = tiny_config(tiny_dict(4), (8, 4))
    assert not M._row_gather_on(_on(cfg)) and M._row_gather_on(_on(dataclasses.replace(
        cfg, runtime=dataclasses.replace(cfg.runtime, kernels=dataclasses.replace(cfg.runtime.kernels, moe="pallas")))))
    mesh = make_mesh(cfg)
    assert pg.lowered_program_text(cfg, mesh, "decode") == pg.lowered_program_text(_on(cfg), mesh, "decode")


# --------------------------------------------------------------------------------------------- program level
BUCKETS = (1, 5, 8, 16)


def _pcfg():
    return tiny_config(tiny_dict(4), (8, 4), kernels={"moe": "pallas"}, batch_lanes=16, decode_lane_buckets=BUCKETS)


@pytest.fixture(scope="module")
def tstate(tmp_path_factory):
    return H.target_state(str(tmp_path_factory.mktemp("rg_target")))


def _clone(tree):
    return jax.tree.map(lambda a: jax.device_put(np.asarray(a), a.sharding), tree)


def _prefilled(cfg, mesh, w, progs, lanes=16):
    st = progs.init_state()
    toks = []
    for lane in range(lanes):
        ids = H.prompt(18 + 2 * lane, off=20 + lane, step=(lane % 5) + 3)
        st, tok, *_ = H.prefill(progs, cfg, mesh, w, st, ids, lane, max_new=100)
        toks.append(np.asarray(tok))
    return st, toks


def _run(progs, cfg, mesh, w, st0, b, lanes, calls=2):
    st = _clone(st0)
    outs = []
    for _ in range(calls):
        inp = pg.make_decode_input(mesh, cfg, lanes=lanes, n_steps=cfg.runtime.decode_steps_per_call)
        st, o = progs.decode[b](w, st, inp)
        outs.append(jax.tree.map(np.asarray, o))
    return outs, jax.tree.map(np.asarray, st)


def _same(a, b):
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    return len(la) == len(lb) and all(_eq(x, y) for x, y in zip(la, lb))


def _allreduce_shapes(txt):
    return sorted(re.findall(r"stablehlo\.all_reduce.*?\}\)\s*:\s*\((tensor<[^>]*>)", txt, re.S))


@pytest.mark.slow
@pytest.mark.parametrize("dma", DMAS)
def test_programs_bitwise_decode_prefill_check_replicas(tstate, dma):
    cfg = _pcfg()
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, tstate)
    special = H.special_mask(cfg)
    base = pg.build_programs(cfg, mesh, special, admit=False)
    fast = pg.build_programs(_on(cfg, True, dma), mesh, special, admit=False)
    st0, tok0 = _prefilled(cfg, mesh, w, base)
    st1, tok1 = _prefilled(_on(cfg, True, dma), mesh, w, fast)
    assert _same((st0, tok0), (st1, tok1)), "prefill changed"
    rng = np.random.default_rng(5)
    perm = [int(x) for x in rng.permutation(16)]
    for b, lanes in {1: [7], 5: perm[:5], 16: perm}.items():
        ref = _run(base, cfg, mesh, w, st0, b, lanes)
        got = _run(fast, cfg, mesh, w, st0, b, lanes)
        assert all(bool(o.health) for o in ref[0] + got[0])
        assert sum(int(o.counts.sum()) for o in ref[0]) >= b * 8, b
        assert _same(ref, got), f"decode[{b}]: moe_row_gather changed bits"
    a = base.check_replicas(w, _clone(st0))
    c = fast.check_replicas(w, _clone(st0))
    assert _same(jax.tree.map(np.asarray, a), jax.tree.map(np.asarray, c))
    # the flag is not a no-op, and the C2 psum payload / every all-reduce keeps its shape
    t0 = pg.lowered_program_text(cfg, mesh, "decode")
    t1 = pg.lowered_program_text(_on(cfg, True, dma), mesh, "decode")
    assert t0 != t1
    assert t0.count("stablehlo.all_reduce") == t1.count("stablehlo.all_reduce")
    assert _allreduce_shapes(t0) == _allreduce_shapes(t1) and _allreduce_shapes(t0)


@pytest.mark.slow
def test_spec_decode_verify_bitwise(tmp_path_factory):
    """spec_decode (k drafts verified as 1+k rows of the decode MoE) flag on == off: tokens, stats, state."""
    cfg = H.make_cfg(spec_enabled=True)
    cfgs = [_on(dataclasses.replace(cfg, runtime=dataclasses.replace(
        cfg.runtime, kernels=dataclasses.replace(cfg.runtime.kernels, moe="pallas"))), False)]   # the old path
    cfgs.append(_on(cfgs[0]))
    mesh = make_mesh(cfgs[0])
    state = H.target_state(str(tmp_path_factory.mktemp("rg_spec_t")))
    dstate = H.draft_state(str(tmp_path_factory.mktemp("rg_spec_d")))
    special = H.special_mask(cfgs[0])
    res = []
    for c in cfgs:
        w = H.weights(c, mesh, state, dstate)
        progs = pg.build_programs(c, mesh, special, admit=False)
        out = []
        for b in (1, 4):                                              # spec TINY buckets (1, 4)
            r, st = H.run_request(progs, c, mesh, w, H.prompt(21), max_new=24, spec=True, b=b)
            out.append((r.tokens, r.stats.tolist(), jax.tree.map(np.asarray, st)))
        res.append(out)
    for (ta, sa, xa), (tb, sb, xb) in zip(*res):
        assert ta == tb and sa == sb and _same(xa, xb)
    assert all(sum(o[1]) > 0 for o in res[0])                          # verify rounds really ran
