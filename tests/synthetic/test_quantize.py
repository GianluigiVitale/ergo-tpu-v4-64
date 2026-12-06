"""Group A: MXFP4 quantizer (real scale rule, nearest e2m1 ties-to-even, packing) vs ml_dtypes and dequant."""
from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest

from ergo_tpu.reference.mxfp import dequant_mxfp4, unpack_codes
from ergo_tpu.synthetic.quantize import e2m1_codes, mxfp4_scale_bits, quantize_mxfp4


def _bf16(x):
    return np.asarray(x, np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


def test_scale_rule_matches_log2_formula():
    rng = np.random.default_rng(0)
    w = _bf16(rng.standard_normal((4, 64, 512)) * np.exp2(rng.integers(-30, 4, (4, 64, 1))))
    _, s = quantize_mxfp4(w)
    amax = np.abs(w.reshape(4, 64, 16, 32)).max(-1).astype(np.float64)
    ref = np.ceil(np.log2(amax / 6.0)) + 127
    np.testing.assert_array_equal(s, ref.astype(np.uint8))


def test_scale_bits_powers_of_two_and_boundaries():
    a = np.array([6.0, 6.0 * (1 + 2 ** -7), 3.0, 3.0 * (1 + 2 ** -7), 1.5, 0.75, 2.0 ** -100], np.float32)
    np.testing.assert_array_equal(mxfp4_scale_bits(a), (np.ceil(np.log2(a.astype(np.float64) / 6)) + 127))
    assert mxfp4_scale_bits(np.zeros(1, np.float32))[0] == 127


def test_codes_match_ml_dtypes_float4_rne():
    rng = np.random.default_rng(1)
    mids = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    v = np.concatenate([rng.uniform(-6, 6, 100_000), mids, -mids, [0.0, 6.0, -6.0, 0.1, -0.1]]).astype(np.float32)
    ours = e2m1_codes(v)
    ref = v.astype(ml_dtypes.float4_e2m1fn).view(np.uint8) & 15
    ref = np.where((ref & 7) == 0, 0, ref)        # we never emit -0
    np.testing.assert_array_equal(ours, ref)


def test_ties_to_even_code():
    mids = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], np.float32)
    np.testing.assert_array_equal(e2m1_codes(mids), [0, 2, 2, 4, 4, 6, 6])
    np.testing.assert_array_equal(e2m1_codes(-mids), [0, 10, 10, 12, 12, 14, 14])


def test_roundtrip_exact_on_representable_weights():
    """quantize(dequant(w, s)) restores the bytes when every block holds a code of magnitude >= 3 (amax in (3, 6])."""
    rng = np.random.default_rng(2)
    e, n, k = 3, 16, 256
    codes = rng.integers(0, 16, size=(e, n, k), dtype=np.uint8)
    codes[codes == 8] = 0                                    # no -0 codes
    codes[..., ::32] = rng.choice([5, 6, 7, 13, 14, 15], size=(e, n, k // 32))
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8)
    s = rng.integers(99, 127, size=(e, n, k // 32), dtype=np.uint8)
    w = dequant_mxfp4(packed, s)
    p2, s2 = quantize_mxfp4(w.astype(ml_dtypes.bfloat16))
    np.testing.assert_array_equal(s2, s)
    np.testing.assert_array_equal(p2, packed)
    np.testing.assert_array_equal(dequant_mxfp4(p2, s2), w)


def test_quantization_error_is_nearest():
    rng = np.random.default_rng(3)
    w = _bf16(rng.standard_normal((2, 8, 128)) * 0.01)
    p, s = quantize_mxfp4(w)
    d = dequant_mxfp4(p, s)
    scale = np.repeat(np.exp2(s.astype(np.float64) - 127), 32, -1)
    v = w / scale
    # nearest: no other e2m1 value is strictly closer
    grid = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -.5, -1, -1.5, -2, -3, -4, -6])
    best = np.min(np.abs(v[..., None] - grid), -1)
    np.testing.assert_array_equal(np.abs(d / scale - v), best)
    assert unpack_codes(p).max() < 16 and p.shape == (2, 8, 64) and s.shape == (2, 8, 4)


def test_rejects_bad_shapes():
    with pytest.raises(ValueError):
        quantize_mxfp4(np.zeros((1, 2, 48), np.float32))
