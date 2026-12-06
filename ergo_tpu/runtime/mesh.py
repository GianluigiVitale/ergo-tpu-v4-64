"""build_mesh from device coords with the BRIEF mapping (group F, DESIGN §3.1): device key (y//2, z, y%2, x) reshaped
to (ME, MF) -> feature group = the 4 chips of one host, expert axis across the 8 hosts. Never process order."""
from __future__ import annotations

import warnings
from typing import Any, Callable, Sequence

from ergo_tpu.config import EXPERT, FEATURE


def device_sort_key(coords: tuple[int, int, int]) -> tuple[int, int, int, int]:
    x, y, z = coords
    return (y // 2, z, y % 2, x)


def _device_coords(d: Any) -> tuple[int, int, int]:
    c = getattr(d, "coords", None)
    if c is None:
        raise ValueError(f"device {d} has no coords; pass coords_fn= (CPU tests use tests/fixtures/topology.py)")
    c = tuple(int(v) for v in c)
    return (c + (0, 0, 0))[:3]


def _device_host(d: Any) -> int:
    return int(getattr(d, "process_index", 0))


def order_devices(devices: Sequence[Any], coords_fn: Callable[[Any], tuple[int, int, int]] | None = None) -> list:
    """Devices sorted by the BRIEF key; ties (should not happen on TPU) broken by device id."""
    fn = coords_fn or _device_coords
    return sorted(devices, key=lambda d: (device_sort_key(fn(d)), int(getattr(d, "id", 0))))


def build_mesh(cfg, devices=None, *, coords_fn: Callable[[Any], tuple[int, int, int]] | None = None,
               host_fn: Callable[[Any], int] | None = None, strict: bool = False):
    """-> jax.sharding.Mesh with axes ("expert", "feature"); asserts feature groups are host-local when MF <= 4.

    `devices` defaults to `jax.devices()`. `coords_fn(device) -> (x, y, z)` and `host_fn(device) -> host id` override
    the TPU attributes (fake CPU devices carry no coords). `strict=True` turns the host-locality warning into an error.
    """
    import jax
    import numpy as np
    from jax.sharding import Mesh

    if devices is None:
        devices = jax.devices()
    devices = list(devices)
    me, mf = (cfg.runtime.mesh_shape if hasattr(cfg, "runtime") else tuple(cfg))
    if me * mf != len(devices):
        raise ValueError(f"mesh {(me, mf)} needs {me * mf} devices, have {len(devices)}")
    ordered = order_devices(devices, coords_fn)
    grid = np.array(ordered, dtype=object).reshape(me, mf)
    hostf = host_fn or _device_host
    if mf <= 4:
        bad = [e for e in range(me) if len({hostf(d) for d in grid[e]}) != 1]
        if bad:
            msg = f"feature groups {bad} span several hosts (mesh {(me, mf)}): feature collectives leave the host"
            if strict:
                raise ValueError(msg)
            warnings.warn(msg)
    return Mesh(grid, (EXPERT, FEATURE))


def describe_mesh(mesh, *, coords_fn=None, host_fn=None) -> dict:
    """Host of each axis group, for logs and receipts."""
    hostf = host_fn or _device_host
    coordf = coords_fn or (lambda d: tuple(getattr(d, "coords", (-1, -1, -1))))
    grid = mesh.devices
    me, mf = grid.shape
    rows = []
    for e in range(me):
        rows.append({
            "expert": e,
            "hosts": sorted({hostf(d) for d in grid[e]}),
            "devices": [int(d.id) for d in grid[e]],
            "coords": [list(coordf(d)) for d in grid[e]],
        })
    cols = [{"feature": f, "hosts": sorted({hostf(d) for d in grid[:, f]})} for f in range(mf)]
    return {"shape": [me, mf], "axes": list(mesh.axis_names), "expert_rows": rows, "feature_cols": cols,
            "feature_host_local": all(len(r["hosts"]) == 1 for r in rows)}
