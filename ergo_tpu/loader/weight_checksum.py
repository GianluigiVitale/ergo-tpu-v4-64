"""Final on-device weight checksum on the serve load path (track serve-checksum; PB proven-paths/
fail-closed-load-integrity; audit 2026-12-03 row 9).

After the worker has loaded the target (routed experts AFTER the on-device repack, hot-expert replica slots, which are
slots of the same up/down leaves, expert_norm, attention / dense / shared weights, embed, lm_head, rope tables) and,
with spec on, the draft weights, every rank checksums the bytes resident in HBM of its OWN chips and compares them
with a golden file keyed by (checkpoint identity, model config, layout, placement file, mesh + rank, draft pin).

* Checksum per (leaf, chip): two uint32 words over the element bit patterns (zero-extended to u32, bool as 0/1,
  8-byte split in two words): s1 = wrapping sum (the `verify._device_bitsum` of load_check / device_checksums) and
  s2 = wrapping sum of fmix32(u[i] ^ h(i)), h(i) = fmix32(i * GOLD + SEED). A bare sum is permutation invariant, so a
  repack or placement bug that swaps two experts (or two rows) on one chip keeps s1; s2 catches it. s2 is NON-linear
  in the value (v1 used u[i] * mix32(i): a change confined to bit 31 then only counted the parity of mix32(i), so a
  negated 8192-element f32 norm or two sign flips cancelled; review finding 1). fmix32 is a bijection: any single
  changed word always moves s2; a multi-word pattern cancels with probability about 2**-32.
* Host-local programs only (as `verify.local_bitsums`): the addressable shards of a leaf are wrapped zero-copy over a
  1-D mesh of this process's devices. No global-mesh program, no cross-host launch, no collective. One compile per
  (local devices, shard shape, dtype) and `chunk` leaves per dispatch (default 1: compile time grows superlinearly
  with the leaves per program, about 0.09 s at 1-8 and 0.4-0.7 s at 64 on CPU, while a cached dispatch costs about
  0.2 ms; the 55B / 8x4 tree is 1405 leaves in 17 (shape, dtype) groups, 20.6 GB per chip). The shard is not
  reshaped (N-D iota position) and every program passes a memory admission (temp <= CHECKSUM_TEMP_LIMIT) before it
  is dispatched (review finding 3).
* Golden per rank: `<golden_dir>/<key_sha>.rank<r>.json`. Modes (run.json `model.weight_checksum`):
    off      nothing (THE DEFAULT everywhere, serve included, until the handover's TPU GO rule passes)
    auto     compare when the golden for this key exists; mismatch -> WeightChecksumError (no READY); missing ->
             alarm + receipt status "no_golden", serve continues. Any OTHER failure of the check itself (an
             unsupported leaf, admission refusal, OOM, compile error) -> alarm + status "error", serve continues.
    require  as auto, but a missing golden refuses and a failure of the check itself propagates (fail closed)
    write    write the golden when missing; an existing golden is compared and NEVER overwritten (delete it to
             re-baseline), so a corrupt load cannot silently replace a good golden. Check failures propagate.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

SCHEMA = "ergo-weight-checksum/v2"       # v2: non-linear s2 (v1 goldens get another key_sha -> no_golden)
MODES = ("off", "auto", "require", "write")
GOLDEN_SUBDIR = "weight_golden"
CHECKSUM_TEMP_LIMIT = 256 << 20          # memory admission per checksum program (cf. load.REPACK_TEMP_LIMIT)
_M1, _M2, _GOLD, _SEED = 0x85EBCA6B, 0xC2B2AE35, 0x9E3779B1, 0x7F4A7C15


class WeightChecksumError(RuntimeError):
    """Resident weights differ from the golden (or the golden is required and missing): refuse READY."""


# ------------------------------------------------------------------------------------------------------- config
def resolve(run_mode: str, m: dict | None, paths: dict | None = None) -> dict:
    """run.json `model.weight_checksum` (a mode string or {"mode", "golden_dir"}) -> {"mode", "golden_dir"}.
    Default: "off" in every run mode (serve included): the check stays opt-in until the TPU GO rule in
    notes/serve-checksum-handover.md passes (review finding 2).
    Unknown modes / keys raise (fail closed before the load)."""
    raw = (m or {}).get("weight_checksum")
    d = {"mode": raw} if isinstance(raw, str) or raw is None else dict(raw)
    bad = set(d) - {"mode", "golden_dir"}
    if bad:
        raise ValueError(f"model.weight_checksum: unknown keys {sorted(bad)}")
    mode = d.get("mode") or "off"
    if mode not in MODES:
        raise ValueError(f"model.weight_checksum mode {mode!r} not in {MODES}")
    gd = d.get("golden_dir") or f"{(paths or {}).get('root', '.')}/{GOLDEN_SUBDIR}"
    return {"mode": mode, "golden_dir": str(gd)}


# ------------------------------------------------------------------------------------------------------- checksum
def _fmix32(h, xp):
    """murmur3 fmix32 (a bijection of uint32) on a numpy or jax uint32 array."""
    h = h ^ (h >> xp.uint32(16))
    h = h * xp.uint32(_M1)
    h = h ^ (h >> xp.uint32(13))
    h = h * xp.uint32(_M2)
    return h ^ (h >> xp.uint32(16))


def _words_np(a) -> np.ndarray:
    """Element bit patterns as uint32 words, C order: 1/2-byte (and bool) zero-extended, 8-byte split low word first."""
    a = np.ascontiguousarray(np.asarray(a))
    if a.dtype.itemsize == 8:
        return a.reshape(-1).view(np.uint32)
    return a.reshape(-1).view({1: np.uint8, 2: np.uint16, 4: np.uint32}[a.dtype.itemsize]).astype(np.uint32)


def host_checksum(a) -> tuple[int, int]:
    """Numpy reference of `_device_checksum` (s1, s2) for one host block (tests / offline ground truth)."""
    u = _words_np(a)
    with np.errstate(over="ignore"):
        h = _fmix32(np.arange(u.size, dtype=np.uint32) * np.uint32(_GOLD) + np.uint32(_SEED), np)
        return int(np.sum(u, dtype=np.uint32)), int(np.sum(_fmix32(u ^ h, np), dtype=np.uint32))


def _device_checksum(x):
    """(s1, s2) of one shard. s2 = sum fmix32(u[i] ^ h(i)): non-linear in the value, so a change confined to the high
    bits (a sign flip) moves the term pseudo-randomly; fmix32 is a bijection, so any single-word change always moves
    s2. The C-order position i comes from an N-D iota (sum iota_d * stride_d): no reshape of the shard, so no
    relayout copy of a tiled array on TPU (review finding 3)."""
    import jax
    import jax.numpy as jnp
    if x.dtype == jnp.bool_:
        u = x.astype(jnp.uint32)
    else:
        isz = jnp.dtype(x.dtype).itemsize
        if isz in (4, 8):
            u = jax.lax.bitcast_convert_type(x, jnp.uint32)          # 8-byte: trailing dim 2, low word first
        else:
            u = jax.lax.bitcast_convert_type(x, {1: jnp.uint8, 2: jnp.uint16}[isz]).astype(jnp.uint32)
    if u.size >= 1 << 32:
        raise ValueError(f"shard of {u.size} words: the uint32 position index would wrap")
    idx = jnp.zeros(u.shape, jnp.uint32)
    stride = 1
    for d in reversed(range(u.ndim)):
        idx = idx + jax.lax.broadcasted_iota(jnp.uint32, u.shape, d) * jnp.uint32(stride)
        stride *= u.shape[d]
    h = _fmix32(idx * jnp.uint32(_GOLD) + jnp.uint32(_SEED), jnp)
    return jnp.stack([jnp.sum(u, dtype=jnp.uint32), jnp.sum(_fmix32(u ^ h, jnp), dtype=jnp.uint32)])


class ChecksumAdmissionError(RuntimeError):
    """A checksum program needs more temp HBM than CHECKSUM_TEMP_LIMIT: not dispatched."""


_PROGS: dict = {}


def _group_program(devs: tuple, shape: tuple, dtype, k: int, args: list):
    """Compiled host-local checksum program for k leaves of one (devices, shard shape, dtype); memory admission like
    load._repack_program: compile, read memory_analysis().temp_size_in_bytes, refuse above CHECKSUM_TEMP_LIMIT."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P
    key = (tuple(d.id for d in devs), shape, str(dtype), k)
    hit = _PROGS.get(key)
    if hit is None:
        mesh = args[0].sharding.mesh

        def body(*xs):
            return jnp.stack([_device_checksum(x) for x in xs])[None]     # [1, k, 2] per device
        fn = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(P("local"),) * k, out_specs=P("local"),
                                   check_vma=False))
        compiled = fn.lower(*args).compile()
        temp = None
        try:
            ma = compiled.memory_analysis()
            temp = getattr(ma, "temp_size_in_bytes", None) if ma is not None else None
        except Exception:  # noqa: BLE001 - some backends do not implement it
            temp = None
        if temp is not None and temp > CHECKSUM_TEMP_LIMIT:
            raise ChecksumAdmissionError(f"weight checksum program {shape} {dtype} x{k} needs {temp / 1e6:.1f} MB "
                                         f"temp > admission limit {CHECKSUM_TEMP_LIMIT / 1e6:.1f} MB")
        hit = _PROGS[key] = (compiled, temp)
    return hit


def _local_mesh(devs: tuple):
    from jax.sharding import Mesh
    return Mesh(np.array(devs, dtype=object), ("local",))


def _positions(mesh) -> dict[int, str]:
    """device id -> its mesh index as "i,j[,...]" ("e,f" on the 2-D production mesh)."""
    devs = np.asarray(mesh.devices)
    return {devs[ix].id: ",".join(str(i) for i in ix) for ix in np.ndindex(devs.shape)}


def _leaf_positions(leaf, cache: dict) -> dict[int, str]:
    mesh = getattr(leaf.sharding, "mesh", None)
    if mesh is None or not hasattr(mesh, "devices"):         # SingleDeviceSharding and other mesh-less shardings
        return {s.device.id: f"dev{s.device.id}" for s in leaf.addressable_shards}
    pos = cache.get(id(mesh))
    if pos is None:
        pos = cache[id(mesh)] = _positions(mesh)
    return pos


def leaf_checksums(tree, chunk: int = 1) -> tuple[dict, dict]:
    """({leaf path: {"e,f": [s1, s2]}} over THIS process's chips, stats) for every array leaf of a pytree of global
    arrays (ErgoWeights, SpecWeights, ...). Host-local: safe to call on every rank independently. A non-jax leaf
    (numpy / python scalar) is hashed on the host under chip "host"."""
    import jax
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P
    t0 = time.perf_counter()
    groups: dict = {}
    pos_cache: dict = {}
    sums: dict = {}
    nbytes = 0
    flat = jax.tree_util.tree_flatten_with_path(tree)[0]
    for path, leaf in flat:
        name = jax.tree_util.keystr(path)
        if not hasattr(leaf, "addressable_shards"):
            sums[name] = {"host": list(host_checksum(leaf))}
            continue
        pos = _leaf_positions(leaf, pos_cache)
        shards = sorted(leaf.addressable_shards, key=lambda s: s.device.id)
        datas = [s.data if s.data.ndim else s.data.reshape(1) for s in shards]
        shape, dtype = tuple(datas[0].shape), datas[0].dtype
        devs = tuple(s.device for s in shards)
        nbytes += sum(int(x.nbytes) for x in datas)
        groups.setdefault((tuple(d.id for d in devs), shape, str(dtype)), (devs, shape, dtype, []))[3].append(
            (name, [pos[d.id] for d in devs], datas))
    pending, progs, temps = [], set(), []
    chunk = max(1, int(chunk))
    for devs, shape, dtype, all_items in groups.values():
        sh = NamedSharding(_local_mesh(devs), P("local"))
        for i in range(0, len(all_items), chunk):
            items = all_items[i:i + chunk]
            gs = [jax.make_array_from_single_device_arrays((len(devs) * shape[0],) + shape[1:], sh, datas)
                  for _, _, datas in items]
            fn, temp = _group_program(devs, shape, dtype, len(items), gs)
            pk = (tuple(d.id for d in devs), shape, str(dtype), len(items))
            if pk not in progs and temp is not None:
                temps.append(int(temp))
            progs.add(pk)
            pending.append((items, fn(*gs)))
    t_disp = time.perf_counter()
    outs = jax.device_get([o for _, o in pending])
    for (items, _), out in zip(pending, outs):
        out = np.asarray(out).reshape(-1, len(items), 2)
        for j, (name, chips, _) in enumerate(items):
            sums[name] = {c: [int(out[d, j, 0]), int(out[d, j, 1])] for d, c in enumerate(chips)}
    t1 = time.perf_counter()
    return sums, {"leaves": len(flat), "groups": len(groups), "programs": len(progs), "bytes": nbytes,
                  "max_temp_bytes": max(temps) if temps else None,
                  "dispatch_s": round(t_disp - t0, 4), "wall_s": round(t1 - t0, 4)}


# ------------------------------------------------------------------------------------------------------- golden key
def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def ckpt_identity(source, ckpt_sha: str | None = None) -> dict:
    """Intended checkpoint identity, NOT the bytes this load read (a read error must not change the key): sha of the
    safetensors index, per-file size and (GCS) the object crc32c pinned by the source; `model.ckpt_sha` if given."""
    from ergo_tpu.loader.safetensors_index import HeaderError, index_sha, read_index_json
    out: dict = {"ckpt_sha": ckpt_sha}
    try:
        idx, raw = read_index_json(source)
        out["index_sha"] = index_sha(raw)
        files = sorted(set(idx["weight_map"].values()))
    except (HeaderError, OSError, KeyError, ValueError):
        out["index_sha"] = None
        files = ["model.safetensors"]
    meta = getattr(source, "metadata", None)
    fl = {}
    for f in files:
        try:
            fl[f] = [int(source.size(f)), (meta(f).get("crc32c") if meta else None)]
        except Exception:  # noqa: BLE001 - recorded as unknown: the key then differs from a golden that knew it
            fl[f] = None
    out["files"] = fl
    return out


def tree_signature(tree) -> str:
    import jax
    rows = [[jax.tree_util.keystr(p), list(x.shape), str(x.dtype), str(x.sharding.spec)]
            for p, x in jax.tree_util.tree_flatten_with_path(tree)[0]]
    return _sha(rows)[:16]


def golden_key(cfg, mesh, source, tree, *, rank: int, draft: dict | None = None, ckpt_sha: str | None = None) -> dict:
    from ergo_tpu import placement as xplace
    import jax
    pl = xplace.get(cfg)
    rt = cfg.runtime
    pos = _positions(mesh)
    mine = sorted(pos[d.id] for d in mesh.devices.flat if d.process_index == jax.process_index())
    key = {
        "schema": SCHEMA,
        "ckpt": ckpt_identity(source, ckpt_sha),
        "model": dataclasses.asdict(cfg.model),
        "layout": {"tk_up": cfg.tk_up, "tk_down": cfg.tk_down, "num_layers": cfg.num_layers,
                   "mesh_shape": list(rt.mesh_shape), "max_seq": rt.max_seq,
                   "shared_expert_layout": getattr(rt, "shared_expert_layout", None),
                   "tree": tree_signature(tree)},
        "placement": None if pl is None else {"sha256": pl.sha256, "replicated_layers": pl.replicated_layers()},
        "mesh": {"device_ids": [int(d.id) for d in mesh.devices.flat], "rank": int(rank), "chips": mine},
        "draft": draft,
    }
    return json.loads(json.dumps(key, sort_keys=True, default=str))     # the form a golden file round-trips to


def golden_path(golden_dir: str | Path, key_sha: str, rank: int) -> Path:
    return Path(golden_dir) / f"{key_sha}.rank{int(rank)}.json"


def compare(sums: dict, golden: dict, limit: int = 8) -> tuple[int, list[str]]:
    """(number of differing (leaf, chip) entries, first `limit` descriptions)."""
    n, out = 0, []
    for name in sorted(set(sums) | set(golden)):
        a, b = sums.get(name), golden.get(name)
        if a is None or b is None:
            n += 1
            if len(out) < limit:
                out.append(f"{name}: {'missing on device' if a is None else 'not in golden'}")
            continue
        for c in sorted(set(a) | set(b)):
            if a.get(c) != b.get(c):
                n += 1
                if len(out) < limit:
                    out.append(f"{name} chip ({c}): {a.get(c)} != golden {b.get(c)}")
    return n, out


def check_weights(weights, cfg, mesh, source, *, rank: int, mode: str, golden_dir: str | Path,
                  draft: dict | None = None, ckpt_sha: str | None = None, meta: dict | None = None) -> dict:
    """The serve-path check. -> receipt dict; raises WeightChecksumError on a mismatch (any mode) or on a missing
    golden in mode "require". mode "off" returns {"mode": "off"} without touching the device. In mode "auto" a
    failure of the check ITSELF (anything but WeightChecksumError: unsupported leaf, admission refusal, OOM, compile
    error, unreadable golden) returns status "error" (the caller alarms, serve continues); require / write re-raise."""
    if mode == "off":
        return {"mode": "off"}
    if mode not in MODES:
        raise ValueError(f"weight checksum mode {mode!r} not in {MODES}")
    t0 = time.perf_counter()
    try:
        sums, stats = leaf_checksums(weights)
        key = golden_key(cfg, mesh, source, weights, rank=rank, draft=draft, ckpt_sha=ckpt_sha)
        ksha = _sha(key)[:16]
        path = golden_path(golden_dir, ksha, rank)
        g = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except WeightChecksumError:
        raise
    except Exception as e:  # noqa: BLE001 - auto must never turn a broken check into a refused READY
        if mode != "auto":
            raise
        return {"mode": mode, "status": "error", "error": f"{type(e).__name__}: {e}"[:500],
                "total_s": round(time.perf_counter() - t0, 4)}
    rep = {"mode": mode, "key_sha": ksha, "golden": str(path), **stats,
           "sums_sha": _sha(sums)[:16], "key_s": round(time.perf_counter() - t0 - stats["wall_s"], 4)}
    if g is not None:
        if g.get("key") != key:
            raise WeightChecksumError(f"{path}: golden key differs from this load's key (file renamed / edited?)")
        n, bad = compare(sums, g["sums"])
        rep.update(status="mismatch" if n else "match", mismatches=n, examples=bad)
        if n:
            raise WeightChecksumError(f"rank {rank}: {n} (leaf, chip) weight checksums differ from the golden "
                                      f"{path}, e.g. {bad[:3]}; refusing READY")
    elif mode == "write":
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps({"schema": SCHEMA, "key": key, "key_sha": ksha, "rank": int(rank),
                                   "written": {"ts": time.time(), **(meta or {})}, "sums": sums}, indent=0),
                       encoding="utf-8")
        os.replace(tmp, path)
        rep["status"] = "written"
    elif mode == "require":
        raise WeightChecksumError(f"rank {rank}: no golden weight checksum {path} (mode require); write one with "
                                  "model.weight_checksum=write on a load that passed parity")
    else:
        rep["status"] = "no_golden"
    rep["total_s"] = round(time.perf_counter() - t0, 4)
    return rep


__all__ = ["SCHEMA", "MODES", "CHECKSUM_TEMP_LIMIT", "WeightChecksumError", "ChecksumAdmissionError", "resolve", "host_checksum", "leaf_checksums", "ckpt_identity",
           "tree_signature", "golden_key", "golden_path", "compare", "check_weights"]
