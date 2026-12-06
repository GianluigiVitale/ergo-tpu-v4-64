"""Track glue2 (synthesis rank 2, step 0): runtime.router_onehot = the router's w0 = take_along_axis(s, top_k idx) as
a one-hot select-reduce on the bit patterns (integer OR, 0 fill; moe.onehot_select). lax.top_k and the _seq_sum
order unchanged.

- op level, BITWISE vs take_along_axis: random rows, ties, +-0.0, +-inf, denormals, quiet NaNs with payloads and both
  signs, a signaling NaN, E 32 / 64 / 256, K 1 / 4 / 8, T 1..80;
- route() flag on vs off bitwise (idx and wt) on the TINY config, incl. NaN / inf rows of the router input, and with
  round_route_weights_bf16;
- mutants (must be caught): a float add-reduce, jnp.sum(where(hit, s, 0.0)), on a -0.0 score (+0.0 fill) and with a
  -0.0 fill / init on a denormal score (XLA:CPU flushes the denormal sum to 0: why the reduce is on the bits);
- lowering: flag on removes the take_along_axis gather from route() (one stablehlo.gather fewer per MoE call site).
Program-level flag on vs off: tests/runtime/test_glue2_programs.py.
"""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ergo_tpu.model import moe


def _bits(a):
    return np.asarray(a).view(np.uint32)


def _qnan(payload, neg=False):
    return np.array([(0xFFC00000 if neg else 0x7FC00000) | payload], np.uint32).view(np.float32)[0]


def _scores(rng, T, E):
    s = rng.random((T, E)).astype(np.float32)
    sp = np.array([0.0, -0.0, np.inf, -np.inf, 1e-45, 1e-40, 1.0, _qnan(0x1234), _qnan(0x55, True), _qnan(0)],
                  np.float32)
    f = s.reshape(-1)
    ii = rng.integers(0, f.size, f.size // 4)
    f[ii] = sp[rng.integers(0, len(sp), len(ii))]
    s[0, :] = 0.5                                            # a fully tied row
    return s


def _idx(rng, T, E, K):
    return np.stack([rng.permutation(E)[:K] for _ in range(T)]).astype(np.int32)


_ONEHOT = jax.jit(moe.onehot_select)
_TAKE = jax.jit(lambda s, i: jnp.take_along_axis(s, i, axis=-1))


@pytest.mark.parametrize("E,K", [(32, 4), (64, 8), (256, 8), (32, 1)])
def test_onehot_select_bitwise(E, K):
    rng = np.random.default_rng(E + K)
    for T in (1, 5, 16, 80):
        s, i = _scores(rng, T, E), _idx(rng, T, E, K)
        assert np.array_equal(_bits(_ONEHOT(s, i)), _bits(_TAKE(s, i))), (E, K, T)
    s = np.full((3, E), -0.0, np.float32)                       # every candidate -0.0
    i = _idx(rng, 3, E, K)
    assert np.array_equal(_bits(_ONEHOT(s, i)), _bits(_TAKE(s, i)))


def test_signaling_nan_is_exact():
    s = np.full((1, 8), 0.25, np.float32)
    s[0, 3] = np.array([0x7F800001], np.uint32).view(np.float32)[0]          # sNaN
    s[0, 5] = np.array([0xFFA00007], np.uint32).view(np.float32)[0]          # negative sNaN
    i = np.array([[3, 0, 5]], np.int32)
    assert np.array_equal(_bits(_ONEHOT(s, i)), np.array([[0x7F800001, 0x3E800000, 0xFFA00007]], np.uint32))
    assert np.array_equal(_bits(_ONEHOT(s, i)), _bits(_TAKE(s, i)))


def _float_sum(fill):
    def f(s, i):
        sel = jnp.where(i[..., None] == jnp.arange(s.shape[-1]), s[:, None, :], jnp.float32(fill))
        return jax.lax.reduce(sel, jnp.float32(fill), jax.lax.add, (2,))
    return jax.jit(f)


def test_mutant_float_add_reduce_is_caught():
    s = np.full((2, 32), 0.5, np.float32)
    s[1, 7] = -0.0
    s[0, 9] = 1e-45                                              # denormal
    i = np.array([[9, 1], [7, 2]], np.int32)
    ref = _bits(_TAKE(s, i))
    assert np.array_equal(_bits(_ONEHOT(s, i)), ref)
    assert _bits(_float_sum(0.0)(s, i))[1, 0] != ref[1, 0]          # -0.0 -> +0.0
    assert _bits(_float_sum(-0.0)(s, i))[0, 0] != ref[0, 0]         # denormal flushed by the add


def _tiny(**rt):
    from tests.model.helpers import tiny_config, tiny_dict
    return tiny_config(tiny_dict(4), (8, 4), **rt)


@pytest.mark.parametrize("round_bf16", [False, True])
def test_route_flag_on_vs_off_bitwise(round_bf16):
    cfg = _tiny(round_route_weights_bf16=round_bf16)
    on = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, router_onehot=True))
    H, E = cfg.model.hidden_size, cfg.model.num_experts
    rng = np.random.default_rng(7)
    gk = jnp.asarray(rng.standard_normal((H, E)) * 0.05, jnp.bfloat16)
    bias = jnp.asarray(rng.standard_normal(E) * 0.01, jnp.float32)
    xf = rng.standard_normal((40, H)).astype(np.float32)
    xf[3, 5] = np.nan
    xf[4, :] = np.inf
    xf[5, 7] = -np.inf
    xf[6, :] = 0.0
    xf = jnp.asarray(xf, jnp.bfloat16)
    f = {c is on: jax.jit(lambda g, b, x, c=c: moe.route(c, g, b, x)) for c in (cfg, on)}
    i0, w0 = f[False](gk, bias, xf)
    i1, w1 = f[True](gk, bias, xf)
    assert np.array_equal(np.asarray(i0), np.asarray(i1))
    assert np.array_equal(_bits(w0), _bits(w1))
    assert np.isnan(np.asarray(w0)[3]).all()                     # the NaN row stays poisonous in both


def test_flag_on_drops_the_route_gather():
    cfg = _tiny()
    on = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, router_onehot=True))
    H, E = cfg.model.hidden_size, cfg.model.num_experts
    args = (jax.ShapeDtypeStruct((H, E), jnp.bfloat16), jax.ShapeDtypeStruct((E,), jnp.float32),
            jax.ShapeDtypeStruct((16, H), jnp.bfloat16))
    txt = {c is on: jax.jit(lambda g, b, x, c=c: moe.route(c, g, b, x)).lower(*args).as_text() for c in (cfg, on)}
    assert txt[False].count("\"stablehlo.gather\"(") == 1 and txt[True].count("\"stablehlo.gather\"(") == 0
    assert txt[False].count("chlo.top_k") == txt[True].count("chlo.top_k") == 1              # top_k untouched
