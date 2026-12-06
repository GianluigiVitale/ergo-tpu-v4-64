"""Index json + ranged safetensors header parse -> TensorInfo (group E, DESIGN §7.1).

Per shard: one 8-byte ranged read (little-endian u64 header length N) and one N-byte read (JSON header). Validation:
every indexed tensor exists in its shard, dtype in {U8, BF16, F32}, nbytes == prod(shape) * itemsize, no overlapping
data ranges, data ends inside the file (catches truncated shards). Parsed headers can be cached as
`<cache_dir>/headers-<index_sha>.json` (default cache dir on the pod: /dev/shm/ergo/cache).
"""
from __future__ import annotations

import concurrent.futures as cf
import dataclasses
import hashlib
import json
import math
import struct
from pathlib import Path

from ergo_tpu.loader.source import INDEX_FILE

ITEMSIZE = {"U8": 1, "BF16": 2, "F32": 4}
MAX_HEADER_BYTES = 100 << 20


class HeaderError(ValueError):
    """Malformed index / header / shard."""


@dataclasses.dataclass(frozen=True)
class TensorInfo:
    name: str
    file: str
    dtype: str            # "U8" | "BF16" | "F32"
    shape: tuple[int, ...]
    data_offset: int      # absolute byte offset in the file
    nbytes: int


def read_index_json(source) -> tuple[dict, bytes]:
    n = source.size(INDEX_FILE)
    raw = source.read(INDEX_FILE, 0, n)
    idx = json.loads(raw.decode("utf-8"))
    if "weight_map" not in idx:
        raise HeaderError(f"{INDEX_FILE} has no weight_map")
    return idx, raw


def index_sha(raw_index: bytes) -> str:
    return hashlib.sha256(raw_index).hexdigest()[:16]


def parse_header(file: str, header: dict, base: int, file_size: int | None = None) -> dict[str, TensorInfo]:
    """safetensors header dict (+ data base offset 8+N) -> TensorInfo per tensor, validated."""
    out: dict[str, TensorInfo] = {}
    spans = []
    for name, ent in header.items():
        if name == "__metadata__":
            continue
        dt = ent.get("dtype")
        if dt not in ITEMSIZE:
            raise HeaderError(f"{file}:{name}: unsupported dtype {dt}")
        shape = tuple(int(s) for s in ent["shape"])
        b, e = (int(x) for x in ent["data_offsets"])
        nbytes = math.prod(shape) * ITEMSIZE[dt]
        if e - b != nbytes or b < 0:
            raise HeaderError(f"{file}:{name}: data_offsets {b}..{e} != {nbytes} B for {dt}{list(shape)}")
        out[name] = TensorInfo(name, file, dt, shape, base + b, nbytes)
        spans.append((b, e, name))
    spans.sort()
    for (b0, e0, n0), (b1, e1, n1) in zip(spans, spans[1:]):
        if b1 < e0:
            raise HeaderError(f"{file}: tensors {n0} and {n1} overlap")
    if file_size is not None and spans:
        end = base + max(e for _, e, _ in spans)
        if end > file_size:
            raise HeaderError(f"{file}: data ends at {end} B but the file has {file_size} B (truncated shard)")
    return out


def read_header(source, file: str, file_size: int | None = None) -> tuple[dict, int]:
    """Two ranged reads -> (header dict, base offset of the data section)."""
    head = source.read(file, 0, 8)
    (n,) = struct.unpack("<Q", head)
    if not 2 <= n <= MAX_HEADER_BYTES:
        raise HeaderError(f"{file}: implausible header length {n}")
    if file_size is not None and 8 + n > file_size:
        raise HeaderError(f"{file}: header length {n} beyond file size {file_size} (truncated shard)")
    hdr = json.loads(source.read(file, 8, n).decode("utf-8"))
    return hdr, 8 + n


def read_single(source, file: str = "model.safetensors") -> dict[str, TensorInfo]:
    """Single-file checkpoint without an index (the DSpark draft, SPEC-DECODE §1): the object size, then two ranged
    reads (8-byte header length, JSON header); same validation as the sharded path (dtype, sizes, overlaps, data
    inside the file)."""
    size = source.size(file)
    hdr, base = read_header(source, file, size)
    return parse_header(file, hdr, base, size)


def _infos_to_json(infos: dict[str, TensorInfo]) -> list:
    return [[t.name, t.file, t.dtype, list(t.shape), t.data_offset, t.nbytes] for t in infos.values()]


def _infos_from_json(rows: list) -> dict[str, TensorInfo]:
    return {r[0]: TensorInfo(r[0], r[1], r[2], tuple(r[3]), r[4], r[5]) for r in rows}


def read_index(source, *, cache_dir: str | Path | None = None, threads: int = 16,
               check_sizes: bool = True) -> dict[str, TensorInfo]:
    """Two ranged reads per shard (8-byte header length, then the JSON header); validates sizes and overlaps.
    Returns {name: TensorInfo} for every tensor of the index."""
    idx, raw = read_index_json(source)
    wmap: dict[str, str] = idx["weight_map"]
    files = sorted(set(wmap.values()))
    sizes = {}
    if check_sizes:
        with cf.ThreadPoolExecutor(max(1, min(threads, len(files)))) as ex:
            sizes = dict(zip(files, ex.map(source.size, files)))
    cache = Path(cache_dir) / f"headers-{index_sha(raw)}.json" if cache_dir else None
    infos: dict[str, TensorInfo] | None = None
    if cache is not None and cache.is_file():
        try:
            infos = _infos_from_json(json.loads(cache.read_text(encoding="utf-8"))["tensors"])
        except (ValueError, KeyError, IndexError, TypeError):
            infos = None
        if infos is not None and check_sizes:
            for t in infos.values():
                if t.data_offset + t.nbytes > sizes[t.file]:
                    raise HeaderError(f"{t.file}: {t.name} ends beyond the file size {sizes[t.file]} "
                                      "(truncated shard)")
    if infos is None:
        def one(f):
            hdr, base = read_header(source, f, sizes.get(f))
            return parse_header(f, hdr, base, sizes.get(f))
        with cf.ThreadPoolExecutor(max(1, min(threads, len(files)))) as ex:
            per_file = dict(zip(files, ex.map(one, files)))
        infos = {}
        for name, f in sorted(wmap.items()):
            t = per_file[f].get(name)
            if t is None:
                raise HeaderError(f"{name} is in the index but missing from {f}")
            infos[name] = t
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp")
            tmp.write_text(json.dumps({"index_sha": index_sha(raw), "tensors": _infos_to_json(infos)}),
                           encoding="utf-8")
            tmp.replace(cache)
    missing = set(wmap) - set(infos)
    if missing:
        raise HeaderError(f"{len(missing)} indexed tensors missing, e.g. {sorted(missing)[:3]}")
    return infos


__all__ = ["TensorInfo", "ITEMSIZE", "HeaderError", "read_index", "read_single", "read_index_json", "read_header", "parse_header",
           "index_sha"]
