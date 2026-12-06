"""KV1: the Pallas local-ring decode (flash_decode_global over the ring prefix) == the XLA ring decode."""
import dataclasses

import numpy as np
import jax.numpy as jnp
import pytest

from ergo_tpu.config import KernelConfig
from ergo_tpu.kernels.attention import api


@pytest.mark.parametrize("pos", [[0, 3, 7, 9], [511, 512, 700, 1500], [5, 600, 511, 2047]])
def test_pallas_local_ring_decode_matches_xla(pos):
    rng = np.random.default_rng(1)
    B, W, D, G, b = 6, 512, 128, 8, 4
    k = jnp.asarray(rng.standard_normal((B, W, D)), jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((B, W, D)), jnp.bfloat16)
    q = jnp.asarray(rng.standard_normal((b, G, D)), jnp.bfloat16)
    lanes = jnp.asarray([4, 0, 5, 2], jnp.int32)
    p = jnp.asarray(pos, jnp.int32)
    ref = api.attend_decode_local(q, k, v, lanes, p, window=W, scale=D ** -0.5)
    kc = dataclasses.replace(KernelConfig(), attn_decode_local="pallas", interpret=True, attn_decode_block_kv=1024)
    got = api.attend_decode_local(q, k, v, lanes, p, window=W, scale=D ** -0.5, cfg=kc)
    np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(ref, np.float32), rtol=0, atol=8e-3)   # ~1 bf16 ulp at |o| < 1
