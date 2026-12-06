"""Loader test fixtures (group E): synthetic checkpoint, meshes from the synthetic v4 topology, simulated hosts, and
minimal test doubles for not-yet-landed dependencies (B numerics, C repack). A double is installed only while the
real function still raises NotImplementedError, so the same tests run against the real code once it lands."""
from __future__ import annotations

import numpy as np
import pytest

from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
from tests.fixtures.topology import synthetic_coords, synthetic_host

TINY4 = dict(TINY, num_hidden_layers=4)          # layer 0 dense, 1-2 local MoE, 3 global MoE


def make_cfg(mesh_shape=(8, 4), cfg_dict=None, **over):
    from ergo_tpu.config import Config
    rt = dict(TINY_RUNTIME)
    rt["kernels"] = dict(TINY_RUNTIME["kernels"])
    rt["mesh_shape"] = tuple(mesh_shape)
    rt.update(over)
    return Config.load(cfg_dict or TINY4, **rt)


def make_mesh(shape):
    """Test double for runtime.mesh.build_mesh: synthetic coords, key (y//2, z, y%2, x) (DESIGN §3.1)."""
    import jax
    from jax.sharding import Mesh

    from ergo_tpu.runtime.mesh import device_sort_key
    devs = sorted(jax.devices(), key=lambda d: device_sort_key(synthetic_coords(d.id)))
    assert len(devs) == shape[0] * shape[1]
    return Mesh(np.array(devs, dtype=object).reshape(shape), ("expert", "feature"))


def sim_host(d) -> int:
    return synthetic_host(d.id)


# ------------------------------------------------------------------------------------------------ test doubles
def _double_repack_np(w, s, *, tk):
    """Bijective stand-in for C's repack_np with the contract shapes:
    [E,N,K/2] u8 + [E,N,K/32] u8 -> data int32 [E,K/8,N], scale int32 [E,K/tk,tk/128,N]."""
    E, N, kh = w.shape
    K = 2 * kh
    wt = np.transpose(np.asarray(w), (0, 2, 1)).reshape(E, K // 8, 4, N).astype(np.uint32)
    data = (wt[:, :, 0] | (wt[:, :, 1] << 8) | (wt[:, :, 2] << 16) | (wt[:, :, 3] << 24)).view(np.int32)
    st = np.transpose(np.asarray(s), (0, 2, 1)).reshape(E, K // tk, tk // 128, 4, N).astype(np.uint32)
    scale = (st[:, :, :, 0] | (st[:, :, :, 1] << 8) | (st[:, :, :, 2] << 16) | (st[:, :, :, 3] << 24)).view(np.int32)
    return np.ascontiguousarray(data), np.ascontiguousarray(scale)


def _double_repack_device(w, s, *, tk, expert_chunk=4):
    import jax
    import jax.numpy as jnp
    E, N, kh = w.shape
    K = 2 * kh
    wt = jnp.transpose(w, (0, 2, 1)).reshape(E, K // 8, 4, N).astype(jnp.uint32)
    data = wt[:, :, 0] | (wt[:, :, 1] << 8) | (wt[:, :, 2] << 16) | (wt[:, :, 3] << 24)
    st = jnp.transpose(s, (0, 2, 1)).reshape(E, K // tk, tk // 128, 4, N).astype(jnp.uint32)
    scale = st[:, :, :, 0] | (st[:, :, :, 1] << 8) | (st[:, :, :, 2] << 16) | (st[:, :, :, 3] << 24)
    return jax.lax.bitcast_convert_type(data, jnp.int32), jax.lax.bitcast_convert_type(scale, jnp.int32)


def _double_residual_coefs(scale):
    s32 = np.asarray(scale, np.float32)
    s = (np.float32(1) / (np.float32(1) + np.exp(-s32))).astype(np.float32)
    rc = np.where(s32 < 1, np.sqrt(np.float32(1) - s * s),
                  s * np.sqrt(np.float32(2) * np.exp(-s32) + np.exp(np.float32(-2) * s32))).astype(np.float32)
    return s, rc


def _double_rope_table(max_seq, head_dim, theta):
    inv = (1.0 / (np.float32(theta) ** (np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim))))
    ang = np.arange(max_seq, dtype=np.float32)[:, None] * inv.astype(np.float32)[None, :]
    return np.cos(ang.astype(np.float64)).astype(np.float32), np.sin(ang.astype(np.float64)).astype(np.float32)


def _missing(fn, *args, **kw) -> bool:
    try:
        fn(*args, **kw)
        return False
    except NotImplementedError:
        return True


@pytest.fixture(scope="session", autouse=True)
def deps():
    """Install doubles for dependencies that are still stubs; yields the names of the doubled functions."""
    import jax.numpy as jnp

    from ergo_tpu import numerics
    from ergo_tpu.kernels.mxfp4 import format as mxf
    mp = pytest.MonkeyPatch()
    doubled = []
    w = np.zeros((1, 128, 256), np.uint8)
    s = np.full((1, 128, 16), 120, np.uint8)
    if _missing(mxf.repack_np, w, s, tk=512):
        mp.setattr(mxf, "repack_np", _double_repack_np)
        doubled.append("repack_np")
    if _missing(mxf.repack_device, jnp.asarray(w), jnp.asarray(s), tk=512):
        mp.setattr(mxf, "repack_device", _double_repack_device)
        doubled.append("repack_device")
    if _missing(numerics.residual_coefs, np.zeros(4, np.float32)):
        mp.setattr(numerics, "residual_coefs", _double_residual_coefs)
        doubled.append("residual_coefs")
    if _missing(numerics.rope_table, 8, 32, 1e6):
        mp.setattr(numerics, "rope_table", _double_rope_table)
        doubled.append("rope_table")
    yield doubled
    mp.undo()


@pytest.fixture(scope="session")
def tiny_ckpt(tmp_path_factory):
    from tests.loader.ckpt import write_checkpoint
    d, state = write_checkpoint(tmp_path_factory.mktemp("tiny4"), TINY4, seed=1234)
    return d, state
