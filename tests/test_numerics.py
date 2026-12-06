"""ergo_tpu.numerics (group B, DESIGN §2.7) vs torch / float64."""
from __future__ import annotations

import numpy as np
import pytest

from ergo_tpu import numerics

torch = pytest.importorskip("torch")


def _ulps(a, b):
    a = np.asarray(a, np.float32).view(np.int32).astype(np.int64)
    b = np.asarray(b, np.float32).view(np.int32).astype(np.int64)
    return np.abs(a - b)


@pytest.mark.parametrize("d,theta", [(32, 1e6), (64, 1e6), (64, 1e4), (128, 1e6), (128, 1e4)])
def test_inv_freq_vs_torch(d, theta):
    ref = (1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float) / d))).numpy()
    ours = numerics.inv_freq(d, theta)
    assert ours.dtype == np.float32 and ours.shape == (d // 2,)
    # numerics uses a correctly rounded f32 pow; torch's CPU pow (Sleef, <= 1 ulp) differs in at most 1 ulp on
    # a few entries (D=128: index 37). Bitwise equal for D in {32, 64}.
    u = _ulps(ours, ref)
    assert u.max() <= 1, u
    if d < 128:
        assert u.max() == 0
    assert (u > 0).sum() <= 2


def test_residual_coefs_vs_s4_formula():
    x = np.concatenate([np.linspace(-8, 9, 20001), [0.0, 0.999999, 1.0, 1.000001, -30.0, 30.0]]).astype(np.float32)
    sc = torch.from_numpy(x)
    s = torch.sigmoid(sc)
    rc = torch.where(sc < 1.0, torch.sqrt(1.0 - s * s), s * torch.sqrt(2.0 * torch.exp(-sc) + torch.exp(-2.0 * sc)))
    bc, r = numerics.residual_coefs(x)
    assert bc.dtype == np.float32 and r.dtype == np.float32
    assert _ulps(bc, s.numpy()).max() <= 4          # torch's vectorized exp/sigmoid vs numpy: few-ulp level
    assert _ulps(r, rc.numpy()).max() <= 8
    # both branches exercised and variance preserving
    assert (x < 1).any() and (x >= 1).any()
    assert np.allclose(bc.astype(np.float64) ** 2 + r.astype(np.float64) ** 2, 1.0, atol=2e-6)
    # stable tail: no catastrophic cancellation for large scale
    big = numerics.residual_coefs(np.array([20.0], np.float32))[1][0]
    assert big > 0 and abs(big / np.exp(-10.0) - np.sqrt(2.0)) < 1e-3


def test_rope_table_vs_f64():
    S, D, theta = 2048, 32, 1e6
    cos, sin = numerics.rope_table(S, D, theta)
    assert cos.shape == (S, D // 2) and cos.dtype == np.float32
    inv = numerics.inv_freq(D, theta)
    ang = (np.arange(S, dtype=np.float32)[:, None] * inv[None, :]).astype(np.float32)   # one f32 multiply
    assert np.array_equal(cos, np.cos(ang.astype(np.float64)).astype(np.float32))
    assert np.array_equal(sin, np.sin(ang.astype(np.float64)).astype(np.float32))
    # close to the exact f64 angle for small positions (f32 angle rounding only)
    ex = np.arange(64)[:, None] * inv.astype(np.float64)[None, :]
    assert np.abs(cos[:64] - np.cos(ex)).max() < 1e-5
    # table rows at the probe positions of DESIGN §9.1
    big = numerics.rope_table(100001, 128, 1e6)
    assert big[0].shape == (100001, 64) and np.all(np.isfinite(big[0][[0, 1, 511, 512, 100000]]))


def test_numerics_imports_numpy_only():
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(numerics))
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert mods <= {"numpy", "__future__"}, mods
