"""Group A: MXFP4 dequant and MXFP8 qdq helpers vs gmm_fp4, ml_dtypes and the vLLM torch formula."""
from __future__ import annotations

import ast
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from ergo_tpu.reference.mxfp import (E2M1, E2M1_ALL, dequant_mxfp4, e4m3fn_rne, e8m0_to_f32, mxfp8_qdq_np,
                                     mxfp8_scale_bits, pack_codes, unpack_codes)

REPO = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.filterwarnings("ignore:overflow encountered")


def _gmm_fp4_helpers() -> dict:
    """GROUP, E2M1, unpack_checkpoint_mxfp4 and dequant_reference from tests/fixtures/third_party/gmm_fp4.py, extracted with ast
    (the module itself imports tpu_inference, unavailable on CPU)."""
    src = (REPO / "tests" / "fixtures" / "third_party" / "gmm_fp4.py").read_text(encoding="utf-8")
    keep = []
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) in ("GROUP", "E2M1") for t in node.targets):
            keep.append(node)
        if isinstance(node, ast.FunctionDef) and node.name in ("unpack_checkpoint_mxfp4", "dequant_reference"):
            keep.append(node)
    ns: dict = {"np": np}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "gmm_fp4_extract", "exec"), ns)
    assert "dequant_reference" in ns and "unpack_checkpoint_mxfp4" in ns
    return ns


def bf16_all_finite() -> np.ndarray:
    v = np.arange(65536, dtype=np.uint32).astype(np.uint16).view(ml_dtypes.bfloat16).astype(np.float32)
    return v[np.isfinite(v)]


# ------------------------------------------------------------------------------------------------------------ MXFP4
def test_e8m0_exact():
    s = np.arange(256, dtype=np.uint8)
    v = e8m0_to_f32(s)
    assert v.dtype == np.float32
    np.testing.assert_array_equal(v[:255].astype(np.float64), np.ldexp(1.0, s[:255].astype(np.int64) - 127))
    assert np.isnan(v[255])


def test_e2m1_table_matches_ml_dtypes():
    codes = np.arange(16, dtype=np.uint8)
    ref = codes.view(ml_dtypes.float4_e2m1fn).astype(np.float32)
    np.testing.assert_array_equal(E2M1_ALL, ref)
    np.testing.assert_array_equal(np.signbit(E2M1_ALL), np.signbit(ref))
    np.testing.assert_array_equal(E2M1, ref[:8])


def test_pack_unpack_roundtrip():
    rng = np.random.default_rng(0)
    w = rng.integers(0, 256, size=(3, 5, 64), dtype=np.uint8)
    c = unpack_codes(w)
    assert c.shape == (3, 5, 128) and c.max() < 16
    np.testing.assert_array_equal(c[..., 0::2], w & 15)        # low nibble = even K
    np.testing.assert_array_equal(pack_codes(c), w)


def test_dequant_matches_gmm_fp4_reference():
    g = _gmm_fp4_helpers()
    rng = np.random.default_rng(1)
    e, n, k = 3, 40, 256
    w = rng.integers(0, 256, size=(e, n, k // 2), dtype=np.uint8)
    w.flat[:4] = [0x7F, 0xFF, 0x00, 0x88]                        # nibble bytes the loader must accept
    s = rng.integers(99, 127, size=(e, n, k // 32), dtype=np.uint8)
    s.flat[:6] = [2, 252, 1, 254, 127, 128]
    ours = dequant_mxfp4(w, s)
    codes, sexp = g["unpack_checkpoint_mxfp4"](w, s)            # [E, K, N], [E, K/32, N]
    ref = g["dequant_reference"](codes, sexp)                    # f32 [E, K, N]
    np.testing.assert_array_equal(ours, ref.transpose(0, 2, 1))
    assert ours.dtype == np.float32 and ours.shape == (e, n, k)
    # exact in bf16 for the gmm_fp4 validity window 2 <= s <= 252
    m = (s >= 2) & (s <= 252)
    blk = ours.reshape(e, n, k // 32, 32)[m]
    np.testing.assert_array_equal(blk.astype(ml_dtypes.bfloat16).astype(np.float32), blk)


def test_dequant_matches_ml_dtypes_fp4():
    rng = np.random.default_rng(2)
    w = rng.integers(0, 256, size=(2, 7, 32), dtype=np.uint8)
    s = rng.integers(99, 127, size=(2, 7, 2), dtype=np.uint8)
    codes = unpack_codes(w)
    vals = codes.view(ml_dtypes.float4_e2m1fn).astype(np.float32)
    ref = vals * np.repeat(np.exp2(s.astype(np.float64) - 127), 32, axis=-1)
    np.testing.assert_array_equal(dequant_mxfp4(w, s), ref.astype(np.float32))


def test_dequant_rejects_bad_scale_shape():
    with pytest.raises(ValueError):
        dequant_mxfp4(np.zeros((1, 2, 16), np.uint8), np.zeros((1, 2, 2), np.uint8))


# ------------------------------------------------------------------------------------------------------------ MXFP8
def torch_mxfp8_qdq(x: np.ndarray) -> np.ndarray:
    """vLLM `_mxfp8_e4m3_quantize_torch` (mxfp8_utils.py:61-71) followed by the dequant, verbatim formula."""
    import torch
    xt = torch.from_numpy(np.ascontiguousarray(x, np.float32))
    xb = xt.view(*xt.shape[:-1], xt.shape[-1] // 32, 32)
    amax = xb.abs().amax(dim=-1)
    amax = amax.clamp(min=torch.finfo(torch.float32).tiny)
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    scale_biased = torch.ceil(torch.log2(amax / fp8_max)) + 127.0
    scale_biased = scale_biased.clamp(0, 254)
    descale = torch.exp2(scale_biased - 127.0)
    x_fp8 = (xb / descale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return (x_fp8.float() * descale.unsqueeze(-1)).reshape(xt.shape).numpy(), scale_biased.numpy().astype(np.int32)


def ml_dtypes_mxfp8_qdq(x: np.ndarray) -> np.ndarray:
    xb = x.reshape(x.shape[:-1] + (x.shape[-1] // 32, 32)).astype(np.float32)
    sb = mxfp8_scale_bits(np.max(np.abs(xb), -1))
    descale = np.ldexp(np.float64(1.0), sb - 127)[..., None]
    q = (xb / descale).astype(np.float32).astype(ml_dtypes.float8_e4m3fn).astype(np.float64)
    return (q * descale).astype(np.float32).reshape(x.shape)


def _blocks_from(vals: np.ndarray, rng) -> list[np.ndarray]:
    n = len(vals) // 32 * 32
    sorted_blocks = np.sort(vals)[:n].reshape(-1, 32)                       # neighbours: amax ~ every element
    perm_blocks = rng.permutation(vals)[:n].reshape(-1, 32)                  # mixed magnitudes
    single = np.zeros((len(vals), 32), np.float32)                           # each value alone: amax == |x|
    single[:, 7] = vals
    return [sorted_blocks, perm_blocks, single]


def test_mxfp8_scale_bits_equal_torch_on_all_bf16_magnitudes():
    import torch
    v = bf16_all_finite()
    a = np.unique(np.abs(v))
    ours = mxfp8_scale_bits(a)
    at = torch.from_numpy(a).clamp(min=torch.finfo(torch.float32).tiny)
    ref = (torch.ceil(torch.log2(at / 448.0)) + 127.0).clamp(0, 254).numpy().astype(np.int32)
    assert len(a) >= 32640
    np.testing.assert_array_equal(ours, ref)


def test_mxfp8_qdq_all_bf16_patterns_vs_torch_and_ml_dtypes():
    rng = np.random.default_rng(3)
    vals = bf16_all_finite()
    for x in _blocks_from(vals, rng):
        ours, sb = mxfp8_qdq_np(x, return_scale=True)
        ref_t, sb_t = torch_mxfp8_qdq(x)
        np.testing.assert_array_equal(sb, sb_t)
        np.testing.assert_array_equal(ours, ref_t)
        np.testing.assert_array_equal(ours, ml_dtypes_mxfp8_qdq(x))
        np.testing.assert_array_equal(np.signbit(ours[ours == 0]), np.signbit(ref_t[ref_t == 0]))


def test_mxfp8_edge_blocks():
    b = np.float32
    blocks = [
        np.zeros(32, b),                                                   # all zero -> sb clamps to 0
        np.full(32, 448.0, b),                                             # exactly at the fp8 max
        np.r_[448.0 * (1 + 2.0 ** -7), np.linspace(-3, 3, 31)].astype(b),  # just above 448 -> next scale
        np.r_[448.0 * 2.0 ** -127, np.full(31, 2.0 ** -130)].astype(b),    # amax near 448 * 2^-127 (sb ~ 0)
        np.r_[2.0 ** -126, np.full(31, 2.0 ** -133)].astype(b),            # amax at the clamp
        np.r_[1.75, 1.75 * 2.0 ** -10, -0.0, np.full(29, 2.0 ** -12)].astype(b),
        np.r_[3.0e38, -1.0, np.zeros(30)].astype(b),                       # huge amax (sb near the top)
    ]
    x = np.stack([np.asarray(bl, np.float32).astype(ml_dtypes.bfloat16).astype(np.float32) for bl in blocks])
    ours = mxfp8_qdq_np(x)
    np.testing.assert_array_equal(ours, torch_mxfp8_qdq(x)[0])
    np.testing.assert_array_equal(ours, ml_dtypes_mxfp8_qdq(x))
    assert np.all(ours[0] == 0)
    np.testing.assert_array_equal(ours[1], x[1])


def test_e4m3fn_rne_int_path_vs_ml_dtypes():
    rng = np.random.default_rng(4)
    grid = np.arange(-448 * 512, 448 * 512 + 1, dtype=np.float64) / 512        # every multiple of 2^-9 (ties)
    mids = (grid[:-1] + grid[1:]) / 2
    rnd = rng.uniform(-448, 448, 200_000)
    small = rng.uniform(-2.0 ** -5, 2.0 ** -5, 200_000)
    tiny = np.ldexp(rng.uniform(1, 2, 50_000), rng.integers(-20, -5, 50_000)) * rng.choice([-1, 1], 50_000)
    # exact e4m3 halfway points between consecutive normals
    e4 = np.arange(256, dtype=np.uint8).view(ml_dtypes.float8_e4m3fn).astype(np.float64)
    e4 = np.sort(e4[np.isfinite(e4)])
    half = (e4[:-1] + e4[1:]) / 2
    y = np.concatenate([grid, mids, rnd, small, tiny, half, e4]).astype(np.float32)
    y = y[np.abs(y) <= 448]
    ours = e4m3fn_rne(y)
    ref = y.astype(ml_dtypes.float8_e4m3fn).astype(np.float32)
    np.testing.assert_array_equal(ours, ref)


def test_mxfp8_idempotent_and_bf16_representable():
    rng = np.random.default_rng(5)
    x = (rng.standard_normal((64, 256)) * np.exp2(rng.integers(-20, 20, (64, 1)))).astype(np.float32)
    x = x.astype(ml_dtypes.bfloat16).astype(np.float32)
    q = mxfp8_qdq_np(x)
    np.testing.assert_array_equal(mxfp8_qdq_np(q), q)
    np.testing.assert_array_equal(q.astype(ml_dtypes.bfloat16).astype(np.float32), q)
    rel = np.abs(q - x).sum() / np.abs(x).sum()
    assert 0 < rel < 0.05
