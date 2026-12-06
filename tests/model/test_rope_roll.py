"""Track glue2 (synthesis rank 1): runtime.rope_roll = interleaved RoPE from [T, D] lane tables + lane rolls, with no
array whose minor dim is 2 (PB compiler-xla-compile/012: the reshape-[.., D/2, 2] form and the qk_norm weight broadcast
it drags in become f32[1,1,64,2]{T(2,128)} relayout copies on TPU).

- op level, BITWISE vs rope_interleaved (bits, not values): head dims 16..256, token / head counts incl. odd ones and
  the decode / spec-verify / prefill sizes, inputs with +-0, denormals, +-max, +-inf, NaN and huge / tiny magnitudes,
  tables with the same specials, positions out of range (the take's clip), f32 in / out and the attention's bf16
  in / out (up(.) -> rope -> bf16), each under jit (the XLA:CPU fusion where LLVM contracts mul+add into FMA);
- the lane tables are exact copies of the clipped rows;
- the draft's apply_rope (interleaved variant) with roll == without; neox is untouched;
- mutant (must be caught): the wrong pair partner (roll direction);
- lowering: with the flag on, the TINY decode / prefill programs contain no f32 / bf16 tensor with a minor dim of 2 of
  the rope shape [.., D/2, 2], and they still do with the flag off (the measurement this lever is about).
Program-level flag on vs off (prefill / decode / spec_decode / score / check_replicas, TINY and SMALL):
tests/runtime/test_glue2_programs.py.
"""
from __future__ import annotations

import dataclasses
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ergo_tpu.model.layers import BF16, rope_interleaved, rope_interleaved_lanes, rope_lane_tables, up
from ergo_tpu.numerics import rope_table

SPECIALS = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1e-45, -1e-45, 1e-39, -3e-39, 3.4028235e38, -3.4028235e38,
                     1.0, -1.0, 2.0 ** -126, 65504.0], np.float32)


def _bits(a):
    a = np.asarray(a)
    return a.view(np.uint16 if a.dtype.itemsize == 2 else np.uint32)


def _hard(rng, shape, frac=0.2):
    mag = np.float32(10.0) ** rng.integers(-40, 38, shape).astype(np.float32)
    x = (rng.standard_normal(shape).astype(np.float32) * mag).astype(np.float32)
    f = x.reshape(-1)
    ii = rng.integers(0, f.size, int(f.size * frac))
    f[ii] = SPECIALS[rng.integers(0, len(SPECIALS), len(ii))]
    return f.reshape(shape)


def _tables(D, S=256, special=False):
    cos, sin = (np.asarray(t, np.float32).copy() for t in rope_table(S, D, 1e6))
    if special:
        cos[3, :6] = [-0.0, np.nan, 1e-40, np.inf, -2.0, 0.0]
        sin[3, :6] = [-0.0, 1e-41, np.nan, -np.inf, 7.0, -1e-45]
    return cos, sin


def _old(x, c, s, p):
    return rope_interleaved(x, jnp.take(c, p, axis=0, mode="clip"), jnp.take(s, p, axis=0, mode="clip"))


def _new(x, c, s, p):
    return rope_interleaved_lanes(x, *rope_lane_tables(c, s, p))


_OLD, _NEW = jax.jit(_old), jax.jit(_new)
_OLD_BF = jax.jit(lambda x, c, s, p: _old(up(x), c, s, p).astype(BF16))
_NEW_BF = jax.jit(lambda x, c, s, p: _new(up(x), c, s, p).astype(BF16))

SHAPES = [(1, 1), (1, 8), (16, 1), (16, 8), (5, 3), (3, 64), (64, 2), (80, 8), (7, 9), (32, 16)]


@pytest.mark.parametrize("D", [16, 32, 64, 128, 256])
def test_lane_rope_bitwise_f32_and_bf16(D):
    rng = np.random.default_rng(D)
    bad = []
    for special in (False, True):
        c, s = _tables(D, special=special)
        for T, n in SHAPES:
            x = _hard(rng, (T, n, D))
            p = rng.integers(-3, 260, T).astype(np.int32)
            p[0] = 3                                             # the row with special table values
            a, b = _OLD(x, c, s, p), _NEW(x, c, s, p)
            if not np.array_equal(_bits(a), _bits(b)):
                bad.append(("f32", special, T, n, int((_bits(a) != _bits(b)).sum())))
            xb = jnp.asarray(x).astype(BF16)
            a, b = _OLD_BF(xb, c, s, p), _NEW_BF(xb, c, s, p)
            if not np.array_equal(_bits(a), _bits(b)):
                bad.append(("bf16", special, T, n, int((_bits(a) != _bits(b)).sum())))
    assert not bad, bad


def test_lane_rope_bitwise_eager_and_normal_inputs():
    """No jit (op-by-op dispatch: no cross-op FMA contraction), well-conditioned data, the real head_dim."""
    rng = np.random.default_rng(1)
    c, s = _tables(128, S=4096)
    for T, n in ((1, 2), (16, 2), (80, 1)):
        x = rng.standard_normal((T, n, 128)).astype(np.float32)
        p = rng.integers(0, 4096, T).astype(np.int32)
        assert np.array_equal(_bits(_old(x, c, s, p)), _bits(_new(x, c, s, p)))


def test_lane_tables_are_the_clipped_rows_repeated():
    c, s = _tables(32, S=64, special=True)
    p = np.array([-5, 0, 3, 63, 64, 1000], np.int32)
    C, S = (np.asarray(t) for t in jax.jit(rope_lane_tables)(c, s, p))
    pc = np.clip(p, 0, 63)
    assert C.shape == (6, 32) and S.shape == (6, 32)
    assert np.array_equal(_bits(C), _bits(np.repeat(c[pc], 2, axis=1)))
    assert np.array_equal(_bits(S), _bits(np.repeat(s[pc], 2, axis=1)))


def test_mutant_wrong_partner_is_caught():
    rng = np.random.default_rng(2)
    c, s = _tables(32)
    x = rng.standard_normal((4, 3, 32)).astype(np.float32)
    p = np.arange(4, dtype=np.int32)

    def mutant(x, c_, s_, p_):
        C, S = rope_lane_tables(c_, s_, p_)
        d = x.shape[-1]
        even = (jnp.arange(d) % 2) == 0
        xn = jnp.roll(x, 1, axis=-1)                            # wrong direction: the left neighbour
        cc, ss = C[:, None, :], S[:, None, :]
        return jnp.where(even, x * cc - xn * ss, jnp.roll(x * ss + xn * cc, 1, axis=-1))

    assert not np.array_equal(_bits(_OLD(x, c, s, p)), _bits(jax.jit(mutant)(x, c, s, p)))


def test_draft_apply_rope_roll_bitwise():
    from ergo_tpu.spec.draft import apply_rope
    rng = np.random.default_rng(3)
    c, s = _tables(64)
    x = _hard(rng, (24, 4, 64))
    p = rng.integers(-2, 300, 24).astype(np.int32)
    f = jax.jit(apply_rope, static_argnames=("style", "roll"))
    a = f(x, p, (c, s), style="interleaved", roll=False)
    b = f(x, p, (c, s), style="interleaved", roll=True)
    assert np.array_equal(_bits(a), _bits(b))
    assert np.array_equal(_bits(f(x, p, (c, s), style="neox", roll=False)),
                          _bits(f(x, p, (c, s), style="neox", roll=True)))


# ------------------------------------------------------------------------------------------------ lowering
_RANK_MINOR2 = re.compile(r"tensor<((?:\d+x)+)2x(f32|bf16)>")


def _rope_minor2(txt: str, half: int) -> int:
    """Tensors of shape [.., D/2, 2] (f32 / bf16) named anywhere in the lowered text."""
    return sum(1 for m in _RANK_MINOR2.finditer(txt) if m.group(1).rstrip("x").split("x")[-1] == str(half))


@pytest.mark.parametrize("kind", ["decode", "prefill"])
def test_flag_on_lowers_no_rope_minor_dim_2(kind):
    from ergo_tpu.runtime import programs as pg
    from tests.model.helpers import make_mesh, tiny_config, tiny_dict
    on = tiny_config(tiny_dict(4), (8, 4))
    assert on.runtime.rope_roll is True                    # default ON since the 2026-12-04 rope_roll GO
    cfg = dataclasses.replace(on, runtime=dataclasses.replace(on.runtime, rope_roll=False))   # the old path
    half = cfg.model.head_dim // 2
    t_off = pg.lowered_program_text(cfg, make_mesh(cfg), kind)
    t_on = pg.lowered_program_text(on, make_mesh(on), kind)
    assert _rope_minor2(t_off, half) > 0          # the production form builds [.., D/2, 2] (the measured copies)
    assert _rope_minor2(t_on, half) == 0
