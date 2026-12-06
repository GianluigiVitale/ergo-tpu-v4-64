"""Load verification (group E, DESIGN §7.4): header dtype/shape, finite checks, MXFP4 scale range (no nibble-byte
rejection), crc32 manifests, post-load device checksums.

* Finite: exponent-bit test on the u16 (BF16) / u32 (F32) patterns, no float conversion.
* MXFP4 scales (`*_scale` U8 tensors of the experts): bytes must be in [2, 252] (error; 255 = NaN is never valid);
  outside [90, 130] is a warning (Ergo is 99..126, u6 B1).
* MXFP4 data nibbles are NOT checked: 0x7F (-6, +6) and 0xFF (-6, -6) are legal e2m1 pairs (prior GLM engine's U8
  0x7F/0xFF rejection must not be copied).
* Device checksum: per leaf and per chip, the uint32-wrapping sum of the element bit patterns, computed on device
  in one shard_map per leaf, compared with the same sum over the host block (catches zeroed/misplaced buffers).
"""
from __future__ import annotations

import json
import logging
import os
import warnings
import zlib
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SCALE_MIN, SCALE_MAX = 2, 252          # fp4_bf16 decode validity window (gmm_fp4)
SCALE_WARN_LO, SCALE_WARN_HI = 90, 130


class VerifyError(ValueError):
    pass


def check_header(cfg, infos) -> None:
    """Every expected tensor exists with the exact dtype/shape (u6 B2 names). Without `num_layers_override` the index
    must contain exactly the expected names; with it, tensors of layers >= L are ignored."""
    from ergo_tpu.loader.layout import expected_tensors
    exp = expected_tensors(cfg)
    errs = []
    for name, (dt, shp) in exp.items():
        t = infos.get(name)
        if t is None:
            errs.append(f"missing {name}")
        elif t.dtype != dt or tuple(t.shape) != tuple(shp):
            errs.append(f"{name}: {t.dtype}{list(t.shape)} != expected {dt}{list(shp)}")
    partial = getattr(getattr(cfg, "runtime", None), "num_layers_override", None)
    if not partial:
        extra = sorted(set(infos) - set(exp))
        if extra:
            errs.append(f"{len(extra)} unexpected tensors, e.g. {extra[:3]}")
    if errs:
        raise VerifyError(f"checkpoint header mismatch ({len(errs)}): " + "; ".join(errs[:8]))


def nonfinite_count(dtype: str, buf: np.ndarray) -> int:
    b = np.asarray(buf).reshape(-1).view(np.uint8)
    if dtype == "BF16":
        u = b.view("<u2")
        return int(np.count_nonzero((u & 0x7F80) == 0x7F80))
    if dtype == "F32":
        u = b.view("<u4")
        return int(np.count_nonzero((u & 0x7F800000) == 0x7F800000))
    return 0


def is_scale_tensor(name: str) -> bool:
    return name.endswith("_proj_scale")


def check_scale_bytes(name: str, buf) -> tuple[int, int]:
    u = np.asarray(buf).reshape(-1).view(np.uint8)
    if u.size == 0:
        return (0, 0)
    lo, hi = int(u.min()), int(u.max())
    if lo < SCALE_MIN or hi > SCALE_MAX:
        raise VerifyError(f"{name}: MXFP4 scale bytes {lo}..{hi} outside [{SCALE_MIN}, {SCALE_MAX}]")
    if lo < SCALE_WARN_LO or hi > SCALE_WARN_HI:
        warnings.warn(f"{name}: MXFP4 scale bytes {lo}..{hi} outside the expected [{SCALE_WARN_LO}, "
                      f"{SCALE_WARN_HI}] (Ergo: 99..126)", stacklevel=2)
    return lo, hi


def check_block(name: str, dtype: str, buf) -> None:
    """Raw (pre-transform) block bytes of checkpoint tensor `name` with safetensors dtype `dtype`."""
    if dtype in ("BF16", "F32"):
        n = nonfinite_count(dtype, buf)
        if n:
            raise VerifyError(f"{name}: {n} non-finite {dtype} values")
    elif dtype == "U8":
        if is_scale_tensor(name):
            check_scale_bytes(name, buf)
        # MXFP4 nibble bytes: every value 0..255 is a legal pair of e2m1 codes (no check).
    else:
        raise VerifyError(f"{name}: unexpected dtype {dtype}")


def crc32(buf) -> int:
    return zlib.crc32(memoryview(np.ascontiguousarray(np.asarray(buf)).reshape(-1).view(np.uint8))) & 0xFFFFFFFF


def write_manifest(path, entries) -> None:
    """entries: list of {target, chip, device_id, nbytes, crc32}; written atomically, sorted."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(entries, key=lambda r: (r["target"], tuple(r["chip"])))
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps({"version": 1, "blocks": rows}, indent=0), encoding="utf-8")
    os.replace(tmp, p)


def read_manifest(path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["blocks"]


def compare_manifest(entries, golden) -> list[str]:
    """-> list of mismatch descriptions (empty = identical crcs for every block present in both)."""
    g = {(r["target"], tuple(r["chip"])): r for r in (read_manifest(golden) if not isinstance(golden, list)
                                                     else golden)}
    out = []
    for r in entries:
        k = (r["target"], tuple(r["chip"]))
        if k not in g:
            out.append(f"{k}: not in golden manifest")
        elif g[k]["crc32"] != r["crc32"] or g[k]["nbytes"] != r["nbytes"]:
            out.append(f"{k}: crc {r['crc32']:#010x} != golden {g[k]['crc32']:#010x}")
    return out


# ---------------------------------------------------------------------------------------------------- device check
def host_bitsum(a: np.ndarray, pool=None, chunk_bytes: int = 64 << 20) -> int:
    """uint32-wrapping sum of the element bit patterns (zero-extended), matching `_device_bitsum`.
    `pool` (a concurrent.futures executor, `model.load.host_threads`): the same sum over `chunk_bytes` chunks in
    parallel, combined mod 2**32 (addition mod 2**32 is associative, so the value is identical). Call it from a
    thread that is not one of `pool`'s workers."""
    a = np.ascontiguousarray(np.asarray(a))
    isz = a.dtype.itemsize
    u = a.reshape(-1).view({1: np.uint8, 2: np.uint16, 4: np.uint32}[isz])
    if pool is None or u.nbytes <= chunk_bytes:
        return int(np.sum(u, dtype=np.uint32))
    step = max(1, int(chunk_bytes) // isz)
    futs = [pool.submit(np.sum, u[i:i + step], dtype=np.uint32) for i in range(0, u.size, step)]
    tot = 0
    for f in futs:
        tot = (tot + int(f.result())) & 0xFFFFFFFF
    return tot


def _device_bitsum(x):
    import jax
    import jax.numpy as jnp
    isz = jnp.dtype(x.dtype).itemsize
    if isz == 4:
        u = jax.lax.bitcast_convert_type(x, jnp.uint32)
    else:
        u = jax.lax.bitcast_convert_type(x, {1: jnp.uint8, 2: jnp.uint16}[isz]).astype(jnp.uint32)
    return jnp.sum(u, dtype=jnp.uint32)


_SUM_CACHE: dict = {}


def chip_bitsums(arr, mesh) -> dict[tuple[int, int], int]:
    """{(e, f): bitsum of the chip's local block} for the addressable chips of a global array (one dispatch)."""
    import jax
    from jax.sharding import PartitionSpec as P

    from ergo_tpu.config import EXPERT, FEATURE
    spec = arr.sharding.spec
    key = (id(mesh), arr.shape, str(arr.dtype), tuple(spec))
    fn = _SUM_CACHE.get(key)
    if fn is None:
        def body(x):
            return _device_bitsum(x).reshape(1, 1)
        fn = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(spec,), out_specs=P(EXPERT, FEATURE),
                                   check_vma=False))
        _SUM_CACHE[key] = fn
    out = fn(arr)
    devs = mesh.devices
    pos = {devs[e, f].id: (e, f) for e in range(devs.shape[0]) for f in range(devs.shape[1])}
    res = {}
    for sh in out.addressable_shards:
        res[pos[sh.device.id]] = int(np.asarray(sh.data).reshape(-1)[0])
    return res


def host_bitsums(arrays, pool, chunk_bytes: int = 64 << 20) -> list[int]:
    """[host_bitsum(a) for a in arrays], every chunk of every array summed in `pool` at once (identical values)."""
    plan = []
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a))
        isz = a.dtype.itemsize
        u = a.reshape(-1).view({1: np.uint8, 2: np.uint16, 4: np.uint32}[isz])
        step = max(1, int(chunk_bytes) // isz)
        plan.append([pool.submit(np.sum, u[i:i + step], dtype=np.uint32) for i in range(0, max(u.size, 1), step)])
    out = []
    for futs in plan:
        tot = 0
        for f in futs:
            tot = (tot + int(f.result())) & 0xFFFFFFFF
        out.append(tot)
    return out


_LOCAL_SUM: list = []
_LOCAL_PROGS: dict = {}


def local_bitsum(x):
    """Device bitsum of ONE single-device array (an addressable shard's `.data`), dispatched asynchronously and
    host-local. Compiles once per (shape, dtype, DEVICE): use `local_bitsums` for many shards."""
    import jax
    if not _LOCAL_SUM:
        _LOCAL_SUM.append(jax.jit(_device_bitsum))
    return _LOCAL_SUM[0](x)


def local_bitsums(datas):
    """Device bitsums of equal-shape single-device arrays on distinct devices of THIS process (the addressable shards
    of one leaf), in one host-local program: the shards are wrapped zero-copy as one array over a 1-D mesh of their
    own devices and summed per device in a shard_map. No global-mesh program, so no cross-host launch (audit #6
    lock-step), and one compile per (devices, shape, dtype) instead of one per device. Returns a device uint32
    vector [len(datas)] in the order of `datas` (async; fetch many at once with `jax.device_get`)."""
    import jax
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P
    datas = list(datas)
    shape, dtype = tuple(datas[0].shape), datas[0].dtype
    if not shape or any(tuple(x.shape) != shape or x.dtype != dtype for x in datas):   # rare: per-shard programs
        return np.array([int(np.asarray(jax.device_get(local_bitsum(x)))) for x in datas], np.uint32)
    devs = [next(iter(x.devices())) for x in datas]
    key = (tuple(d.id for d in devs), shape, str(dtype))
    hit = _LOCAL_PROGS.get(key)
    if hit is None:
        mesh = Mesh(np.array(devs, dtype=object), ("local",))

        def body(x):
            return _device_bitsum(x).reshape(1)
        fn = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(P("local"),), out_specs=P("local"), check_vma=False))
        hit = _LOCAL_PROGS[key] = (mesh, fn)
    mesh, fn = hit
    g = jax.make_array_from_single_device_arrays((len(datas) * shape[0],) + shape[1:],
                                                 NamedSharding(mesh, P("local")), datas)
    return fn(g)


def mesh_positions(mesh) -> dict[int, tuple[int, int]]:
    devs = mesh.devices
    return {devs[e, f].id: (e, f) for e in range(devs.shape[0]) for f in range(devs.shape[1])}


def device_checksums(weights, mesh=None) -> dict:
    """{leaf path: {(e, f): bitsum}} for every array leaf of an ErgoWeights (or any pytree of global arrays)."""
    import jax
    if mesh is None:
        leaves = jax.tree_util.tree_leaves(weights)
        mesh = leaves[0].sharding.mesh
    out = {}
    for path, leaf in jax.tree_util.tree_flatten_with_path(weights)[0]:
        out[jax.tree_util.keystr(path)] = chip_bitsums(leaf, mesh)
    return out


__all__ = ["VerifyError", "check_header", "check_block", "check_scale_bytes", "nonfinite_count", "crc32",
           "write_manifest", "read_manifest", "compare_manifest", "host_bitsum", "chip_bitsums", "device_checksums",
           "local_bitsum", "mesh_positions", "host_bitsums"]
