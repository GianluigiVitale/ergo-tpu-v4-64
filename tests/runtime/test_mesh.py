"""Mesh construction from synthetic v4-64 coords (DESIGN §3.1)."""
from __future__ import annotations

import jax
import numpy as np
import pytest

from ergo_tpu.runtime.mesh import build_mesh, describe_mesh, device_sort_key
from tests.fixtures.topology import synthetic_coords, synthetic_host
from tests.runtime.conftest import tiny_cfg

CO = lambda d: synthetic_coords(d.id)  # noqa: E731
HO = lambda d: synthetic_host(d.id)    # noqa: E731


def _mesh(shape, devices=None):
    cfg = tiny_cfg(mesh_shape=shape)
    devs = devices if devices is not None else jax.devices()[:32]
    return build_mesh(cfg, devs, coords_fn=CO, host_fn=HO)


def test_default_mesh_feature_is_one_host():
    m = _mesh((8, 4))
    assert m.axis_names == ("expert", "feature")
    grid = m.devices
    assert grid.shape == (8, 4)
    hosts_per_row = [{HO(d) for d in grid[e]} for e in range(8)]
    assert all(len(h) == 1 for h in hosts_per_row)                     # feature group = one host
    assert sorted(next(iter(h)) for h in hosts_per_row) == list(range(8))   # expert axis spans the 8 hosts
    for e in range(8):
        for f in range(4):
            x, y, z = CO(grid[e, f])
            assert e == (y // 2) * 4 + z and f == (y % 2) * 2 + x
    desc = describe_mesh(m, coords_fn=CO, host_fn=HO)
    assert desc["feature_host_local"] and desc["shape"] == [8, 4]


def test_device_order_ignores_input_order():
    devs = list(jax.devices()[:32])
    rng = np.random.default_rng(0)
    perm = [devs[i] for i in rng.permutation(32)]
    a, b = _mesh((8, 4)), _mesh((8, 4), perm)
    assert [d.id for d in a.devices.flat] == [d.id for d in b.devices.flat]


def test_other_shapes_use_the_same_order():
    flat = [d.id for d in _mesh((8, 4)).devices.flat]
    m48 = _mesh((4, 8))
    assert [d.id for d in m48.devices.flat] == flat
    for e in range(4):                                                   # feature = 2 hosts adjacent in z
        hosts = sorted({HO(d) for d in m48.devices[e]})
        zs = sorted({CO(d)[2] for d in m48.devices[e]})
        assert len(hosts) == 2 and zs[1] - zs[0] == 1
    m32 = _mesh((32, 1))
    assert [d.id for d in m32.devices.flat] == flat
    keys = [device_sort_key(CO(d)) for d in m32.devices.flat]
    assert keys == sorted(keys)


def test_mesh_rejects_wrong_device_count_and_split_hosts():
    with pytest.raises(ValueError):
        _mesh((8, 4), jax.devices()[:16])
    cfg = tiny_cfg()
    bad_host = lambda d: d.id % 8  # noqa: E731  (every feature group spans hosts)
    with pytest.warns(UserWarning):
        build_mesh(cfg, jax.devices()[:32], coords_fn=CO, host_fn=bad_host)
    with pytest.raises(ValueError):
        build_mesh(cfg, jax.devices()[:32], coords_fn=CO, host_fn=bad_host, strict=True)
