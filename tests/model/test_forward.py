"""Full sharded forward on 32 CPU devices (DESIGN §2.5, §9.1 B): prefill and decode programs built from B's entry
points inside shard_map, vs A's oracle and vs each other.

About the oracle tolerances: the synthetic TINY model is chaotic (A's own `engine` and `sglang` modes disagree with
p90 |dlogprob| ~1 at 8 layers / 64 tokens): an f32 summation-order difference changes a bf16 rounding, which can flip
an MXFP8 block rounding or a near-tied top-k route, and attention spreads that to later tokens. Bitwise agreement
with a single-device oracle is impossible for a 32-way sharded forward (out-projection / K-split partial sums), so
the end-to-end oracle check is TEACHER-FORCED: every layer of B's full prefill is compared with A's layer_forward
applied to B's own previous-layer residual, and the head with A's final_logits on B's last residual. The few rows
where a near-tie flips are counted and bounded. Untransformed end-to-end statistics are printed (pytest -s).
"""
from __future__ import annotations

import re
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from ergo_tpu.cache import kv as kvc
from ergo_tpu.model import attention as A
from tests.model import attn_double
from tests.model.helpers import (build_weights, log_softmax, logprob_stats, make_mesh, prefill_chunks,
                                 run_decode, run_prefill, tiny_config)

warnings.filterwarnings("ignore", message="Mismatch dtype")
naive = pytest.importorskip("ergo_tpu.reference.naive")


def _row_err(x, ref):
    return np.abs(x - ref).max(-1) / np.abs(ref).max(-1)


def _chain_check(cfg, cfgd, state, ids, hs, logits, *, p90, max_bad_frac, bad_thr):
    """Teacher-forced chain: A.layer_forward(h_{L-1}^B) vs h_L^B for every layer; A head on h_last^B vs B logits."""
    h_prev = naive.embed(cfgd, state, ids)
    worst = []
    for i, h in enumerate(hs):
        ref, _ = naive.layer_forward(cfgd, state, i, h_prev, None, mode="engine",
                                     mxfp8_act=cfg.runtime.mxfp8_act)
        e = _row_err(h, ref.numpy())
        bad = np.mean(e > bad_thr)
        print(f"  layer {i}: row err p50 {np.median(e):.1e} p90 {np.percentile(e, 90):.1e} max {e.max():.1e} "
              f"rows>{bad_thr}: {bad:.3f}")
        assert np.percentile(e, 90) <= p90, (i, np.percentile(e, 90))
        assert bad <= max_bad_frac, (i, bad)
        worst.append(e.max())
        h_prev = torch.as_tensor(np.array(h))
    ref_logits = naive.final_logits(cfgd, state, h_prev).numpy()
    assert np.abs(logits - ref_logits).max() <= 1e-4 * np.abs(ref_logits).max()
    return worst


@pytest.mark.parametrize("mesh_shape", [(8, 4), (32, 1)], ids=["8x4", "32x1"])
@pytest.mark.parametrize("attn", ["flash", "d_xla"])
def test_prefill_vs_oracle_teacher_forced(tiny8, mesh_shape, attn, monkeypatch):
    cfgd, state = tiny8
    if attn == "flash":
        monkeypatch.setattr(A, "attn_api", attn_double.API)
    cfg = tiny_config(cfgd, mesh_shape)
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, state)
    ids = list(np.random.default_rng(0).integers(12, cfgd["vocab_size"], 64))
    _, logits, hs = run_prefill(cfg, mesh, w, kvc.init_kv(cfg, mesh), ids, taps=True)
    print(f"\nTINY 8 layers, mesh {mesh_shape}, attention {attn}")
    # D's XLA twins use the flash convention since the integration (B note 1): same tolerance as the double
    _chain_check(cfg, cfgd, state, ids, hs, logits, p90=2 ** -5, max_bad_frac=0.1, bad_thr=2 ** -4)
    ref = naive.forward_logits(cfgd, state, ids, mode="engine").numpy()
    sg = naive.forward_logits(cfgd, state, ids, mode="sglang").numpy()
    print("  end-to-end (untransformed) vs engine p90/max/top1:", logprob_stats(logits, ref),
          " vs sglang:", logprob_stats(logits, sg), " oracle engine vs sglang:", logprob_stats(ref, sg))


def _setup(tiny4, mesh_shape=(8, 4), **rt):
    cfgd, state = tiny4
    cfg = tiny_config(cfgd, mesh_shape, **rt)
    mesh = make_mesh(cfg)
    return cfgd, cfg, mesh, build_weights(cfg, mesh, state)


PROMPTS = [list(np.random.default_rng(s).integers(12, 512, n)) for s, n in ((1, 20), (2, 37), (3, 9), (4, 50))]


def _prefill_lanes(cfg, mesh, w, prompts, cp=32):
    kv = kvc.init_kv(cfg, mesh)
    lg = []
    for lane, p in enumerate(prompts):
        kv, l = prefill_chunks(cfg, mesh, w, kv, p, cp, lane=lane)
        lg.append(l)
    return kv, lg


# Tolerances of the B-vs-B consistency tests: decode and prefill use different (but each DESIGN-exact) reduction
# orders (C1 psum vs P2 psum_scatter, route_psum vs prefill scatter combine, ring vs chunk key order), and XLA:CPU
# picks shape-dependent dot algorithms (M=1 vs M=4 rows). A 1-ulp bf16 difference re-rounds an MXFP8 block (e4m3 step
# 6%) or, rarely, a near-tied route, so with MXFP8 on the synthetic model amplifies it to ~0.1 logits. MXFP8 off is
# the tight check (DESIGN's 1e-2 holds up to the same amplification through the bf16 roundings).
TOL = {False: 0.15, True: 0.3}


@pytest.mark.parametrize("mxfp8", [False, True], ids=["mxfp8_off", "mxfp8_on"])
@pytest.mark.parametrize("mesh_shape", [(8, 4), (32, 1)], ids=["8x4", "32x1"])
def test_decode_matches_reprefill(tiny4, mesh_shape, mxfp8):
    """Decode step logits == logits of the same position from a re-prefill (two steps, lengths across W)."""
    _, cfg, mesh, w = _setup(tiny4, mesh_shape, mxfp8_act=mxfp8)
    kv, _ = _prefill_lanes(cfg, mesh, w, PROMPTS)
    nxt = [int(p[-1]) % 500 + 12 for p in PROMPTS]
    kv2, lg, _ = run_decode(cfg, mesh, w, kv, nxt, [0, 1, 2, 3], [len(p) for p in PROMPTS], [True] * 4)
    nxt2 = [int(np.argmax(x)) for x in lg]
    _, lg2, _ = run_decode(cfg, mesh, w, kv2, nxt2, [0, 1, 2, 3], [len(p) + 1 for p in PROMPTS], [True] * 4)
    ds = []
    for lane, p in enumerate(PROMPTS):
        _, full = prefill_chunks(cfg, mesh, w, kvc.init_kv(cfg, mesh), p + [nxt[lane], nxt2[lane]], 64)
        ds += [np.abs(lg[lane] - full[-2]).max(), np.abs(lg2[lane] - full[-1]).max()]
    print(f"mesh {mesh_shape} mxfp8 {mxfp8}: decode vs re-prefill max |dlogit| per (lane, step)", np.round(ds, 4))
    assert max(ds) <= TOL[mxfp8]
    assert np.median(ds) <= TOL[mxfp8] / 2


def test_decode_lane_buckets_and_dead_lanes(tiny4):
    """b=1 program on a permuted lane == b=4 program; dead lanes leave live lanes and their own cache unchanged."""
    _, cfg, mesh, w = _setup(tiny4)
    kv, _ = _prefill_lanes(cfg, mesh, w, PROMPTS)
    nxt = [17, 99, 300, 450]
    pos = [len(p) for p in PROMPTS]
    perm = [2, 0, 3, 1]
    kv4, lg4, h4 = run_decode(cfg, mesh, w, kv, [nxt[i] for i in perm], perm, [pos[i] for i in perm], [True] * 4)
    # b=2 bucket (lanes 3, 1) == the same lanes of the b=4 program, bitwise
    kv2, lg2, h2 = run_decode(cfg, mesh, w, kv, [nxt[3], nxt[1]], [3, 1], [pos[3], pos[1]], [True, True])
    assert np.array_equal(lg2, lg4[[2, 3]]) and np.array_equal(h2, h4[[2, 3]])
    # b=1: XLA:CPU lowers an M=1 dot to a gemv with another f32 summation order -> ulps, amplified (not bitwise)
    kv1, lg1, h1 = run_decode(cfg, mesh, w, kv, [nxt[3]], [3], [pos[3]], [True])
    d = np.abs(lg1[0] - lg4[2]).max()
    print("b=1 (lane 3) vs b=4 (permuted) max |dlogit|", d)
    assert d <= TOL[True]
    # the same b=4 program with the lanes in another order: bitwise per lane
    kv4b, lg4b, h4b = run_decode(cfg, mesh, w, kv, nxt, [0, 1, 2, 3], pos, [True] * 4)
    for s, lane in enumerate(perm):
        assert np.array_equal(lg4[s], lg4b[lane]) and np.array_equal(h4[s], h4b[lane])
    for a, b in zip(jax.tree_util.tree_leaves(kv4), jax.tree_util.tree_leaves(kv4b)):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    # dead slot 1 (lane 0): live lanes bitwise unchanged, lane 0 cache untouched
    kvd, lgd, hd = run_decode(cfg, mesh, w, kv, [nxt[i] for i in perm], perm, [pos[i] for i in perm],
                              [True, False, True, True])
    for s in (0, 2, 3):
        assert np.array_equal(lgd[s], lg4[s]) and np.array_equal(hd[s], h4[s])
    for a, b in zip(jax.tree_util.tree_leaves(kvd), jax.tree_util.tree_leaves(kv)):
        assert np.array_equal(np.asarray(a)[:, 0], np.asarray(b)[:, 0])
    # the b=1 call wrote only lane 3
    for a, b in zip(jax.tree_util.tree_leaves(kv1), jax.tree_util.tree_leaves(kv)):
        assert np.array_equal(np.asarray(a)[:, :3], np.asarray(b)[:, :3])


def test_decode_combine_route_psum_vs_scatter(tiny4):
    _, cfg, mesh, w = _setup(tiny4, mxfp8_act=False)
    _, cfg_s, _, _ = _setup(tiny4, mxfp8_act=False, moe_decode_combine="scatter")
    kv, _ = _prefill_lanes(cfg, mesh, w, PROMPTS)
    args = ([5, 6, 7, 8], [0, 1, 2, 3], [len(p) for p in PROMPTS], [True] * 4)
    _, a, _ = run_decode(cfg, mesh, w, kv, *args)
    _, b, _ = run_decode(cfg_s, mesh, w, kv, *args)
    d = np.abs(a - b).max()
    print("route_psum vs scatter decode logits max diff", d)
    assert d <= TOL[False]


def test_chunked_prefill_equals_single_chunk(tiny4):
    """Prompt of 40 tokens: chunks 32 + 32 (8 valid, padded) vs one 64 chunk (40 valid); then one decode step on
    each cache. Not bitwise on XLA:CPU: the reduction blocking of a dot depends on its shapes (Tc=1 rows per chip is
    an M=1 gemv; the attention key length is W+Cp), and the synthetic model amplifies the f32 ulps (see TOL)."""
    _, cfg, mesh, w = _setup(tiny4, mxfp8_act=False)
    p = PROMPTS[3][:40]
    kv_a, la = prefill_chunks(cfg, mesh, w, kvc.init_kv(cfg, mesh), p, 32)
    kv_b, lb = prefill_chunks(cfg, mesh, w, kvc.init_kv(cfg, mesh), p, 64)
    d = np.abs(la - lb).max(-1)
    print("chunked vs single: per-row max |dlogit| p50", np.median(d), "max", d.max())
    # a near-tied route / MXFP-free bf16 re-rounding can flip on a row (A's own modes differ the same way)
    assert np.median(d) <= TOL[False] and np.mean(d > 1.0) <= 0.1
    print("top-1 agreement", np.mean(la.argmax(-1) == lb.argmax(-1)))
    assert np.mean(la.argmax(-1) == lb.argmax(-1)) >= 0.85
    _, da, _ = run_decode(cfg, mesh, w, kv_a, [33], [0], [40], [True])
    _, db, _ = run_decode(cfg, mesh, w, kv_b, [33], [0], [40], [True])
    assert np.abs(da - db).max() <= 4 * TOL[False]


def test_mesh_8x4_vs_32x1(tiny4):
    cfgd, state = tiny4
    ids = PROMPTS[3][:32]
    out = []
    for ms in ((8, 4), (32, 1)):
        cfg = tiny_config(cfgd, ms, mxfp8_act=False)
        mesh = make_mesh(cfg)
        _, lg, _ = run_prefill(cfg, mesh, build_weights(cfg, mesh, state), kvc.init_kv(cfg, mesh), ids)
        out.append(lg)
    d = np.abs(out[0] - out[1]).max(-1)
    print("mesh (8,4) vs (32,1): per-row max |dlogit|", np.round(d, 4))
    assert np.median(d) <= 1e-2 and np.mean(d > TOL[False]) <= 0.1


_DOT = re.compile(r"stablehlo\.dot_general.*?:\s*\((tensor<[^>]*>),\s*(tensor<[^>]*>)\)")


def _f32_dots(text):
    bad = []
    for line in text.splitlines():
        if "dot_general" not in line:
            continue
        m = _DOT.search(line)
        if not m:
            continue
        if ("xf32>" in m.group(1) or "xf32>" in m.group(2)) and "HIGHEST" not in line:
            bad.append(line.strip()[:200])
    return bad


def test_stablehlo_no_f32_dot_at_default(tiny4):
    """Precision lint (DESIGN §2.5): no dot_general with an f32 operand unless precision=HIGHEST."""
    from tests.model import helpers as hp
    _, cfg, mesh, w = _setup(tiny4)
    kv = kvc.init_kv(cfg, mesh)
    pre = hp._prefill_prog(cfg, mesh, False, hp._api())
    txt = pre.lower(w, kv, jnp.zeros((32,), jnp.int32), jnp.int32(0), jnp.int32(0), jnp.int32(32)).as_text()
    dec = hp._decode_prog(cfg, mesh, 4, hp._api())
    txt2 = dec.lower(w, kv, jnp.zeros((4,), jnp.int32), jnp.arange(4, dtype=jnp.int32), jnp.zeros((4,), jnp.int32),
                     jnp.ones((4,), bool)).as_text()
    n = txt.count("stablehlo.dot_general") + txt2.count("stablehlo.dot_general")
    assert n > 10
    bad = _f32_dots(txt) + _f32_dots(txt2)
    assert not bad, bad[:5]


@pytest.mark.parametrize("mxfp8", [False, True], ids=["mx8off", "mx8on"])
def test_bf16_rounding_points_survive_convert_folding(tiny4, mxfp8):
    """Review fix (CC5): every bf16 -> f32 upcast in the model feeds a reduce_precision (`up()`), so the reference
    bf16 rounding points (GEMM1 before relu^2, qkv before QK-norm, QK-norm before RoPE, GEMM2 before the expert norm,
    attention / FFN branch before the post-norms, routed + shared combine, MXFP8 inputs) survive an XLA
    f32 -> bf16 -> f32 convert-pair fold (xla_allow_excess_precision, default on)."""
    from tests.model import helpers as hp
    from tests.model.convert_lint import bare_bf16_upcasts
    _, cfg, mesh, w = _setup(tiny4, mxfp8_act=mxfp8)
    kv = kvc.init_kv(cfg, mesh)
    pre = hp._prefill_prog(cfg, mesh, False, hp._api())
    txt = pre.lower(w, kv, jnp.zeros((32,), jnp.int32), jnp.int32(0), jnp.int32(0), jnp.int32(32)).as_text()
    dec = hp._decode_prog(cfg, mesh, 4, hp._api())
    txt2 = dec.lower(w, kv, jnp.zeros((4,), jnp.int32), jnp.arange(4, dtype=jnp.int32), jnp.zeros((4,), jnp.int32),
                     jnp.ones((4,), bool)).as_text()
    for t in (txt, txt2):
        assert t.count("stablehlo.reduce_precision") >= 4 * cfg.num_layers
        bad = bare_bf16_upcasts(t)
        assert not bad, bad[:5]


def test_up_keeps_rounding_in_compiled_hlo():
    """`up(bf16(x))` keeps the bf16 rounding after XLA optimisation (x = 1 + 2^-12 -> 1.0 exactly)."""
    from ergo_tpu.model.layers import BF16, up
    f = jax.jit(lambda x: up(x.astype(BF16)) * 3.0)
    x = jnp.full((8,), 1.0 + 2.0 ** -12, jnp.float32)
    assert np.all(np.asarray(f(x)) == 3.0)
    assert "reduce-precision" in f.lower(x).compile().as_text()


@pytest.mark.slow
def test_pallas_backends_match_xla(tiny4):
    """kernels moe/attn = "pallas" (interpret) give the same prefill and decode logits as the XLA twins."""
    cfgd, state = tiny4
    out = {}
    for be in ("xla", "pallas"):
        cfg = tiny_config(cfgd, kernels={"moe": be, "attn_decode": be, "attn_prefill": be})
        mesh = make_mesh(cfg)
        w = build_weights(cfg, mesh, state)
        kv, lg = prefill_chunks(cfg, mesh, w, kvc.init_kv(cfg, mesh), PROMPTS[0], 32)
        _, dl, _ = run_decode(cfg, mesh, w, kv, [7], [0], [len(PROMPTS[0])], [True])
        out[be] = (lg, dl)
    d1 = np.abs(out["xla"][0] - out["pallas"][0]).max()
    d2 = np.abs(out["xla"][1] - out["pallas"][1]).max()
    print("pallas vs xla: prefill", d1, "decode", d2)
    assert d1 <= TOL[True] and d2 <= TOL[True]
