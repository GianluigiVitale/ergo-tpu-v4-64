import numpy as np
import jax.numpy as jnp
from ergo_tpu.model.forward import embed_pert


def test_embed_pert_is_one_bf16_ulp_with_mixed_signs():
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.standard_normal((4, 256)).astype(np.float32))
    x = x.at[0, 0].set(0.0)
    y = np.asarray(embed_pert(x, 1234)); xn = np.asarray(x)
    d = y - xn
    _, e = np.frexp(np.abs(xn))
    ulp = np.ldexp(1.0, e - 8)
    nz = xn != 0
    assert np.allclose(np.abs(d[nz]), ulp[nz], rtol=1e-4) and d[0, 0] == 0   # f32 rounding at a binade crossing
    up = (np.sign(d) == np.sign(xn))[nz].mean()
    assert 0.4 < up < 0.6
    assert np.array_equal(np.asarray(embed_pert(x, 1234)), y)          # deterministic
    assert not np.array_equal(np.asarray(embed_pert(x, 99)), y)        # seed matters
