"""Optional /dev/shm/ergo/cache raw chip-block cache with crc32 sidecars (group E, DESIGN §7.5). Off by default.

Layout: `<root>/<index_sha>/<plan_sha>/rank<r>/layer<x>.bin` + `layer<x>.json` (x = -1 for the global tensors).
The .bin holds the raw chip blocks of one layer group exactly as read (pre-transform), concatenated; the .json lists
`key, offset, nbytes, crc32` per block. A present, complete and crc-valid file replaces the source reads for that
layer; anything else (missing, truncated, crc mismatch, other plan) is a miss and the file is ignored. Writes are
atomic (tmp + rename). /dev/shm survives only while the user has Linger=yes or a live session on the host (u6 C2):
the launcher warns otherwise.

/dev/shm is SHARED with co-tenants and its pages count against user.slice / earlyoom (u5), so writes are guarded:
before each layer file the free space must cover the file plus `reserve_bytes` (default 64 GB); any failed or skipped
write removes its partial *.tmp files and disables the cache for the rest of the load; stale *.tmp files in this
rank's own cache directory are swept on open. Hits are memory-mapped copy-on-write (no second anonymous copy).
"""
from __future__ import annotations

import json
import logging
import os
import zlib
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)
DEFAULT_ROOT = Path("/dev/shm/ergo/cache")
ALIGN = 64
DEFAULT_RESERVE_BYTES = 64 * 10**9       # keep /dev/shm free above this (co-tenants, MemAvailable, earlyoom)


def free_bytes(path: Path) -> int:
    """Free bytes of the filesystem holding `path` (its nearest existing ancestor)."""
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    if hasattr(os, "statvfs"):
        st = os.statvfs(p)
        return int(st.f_bavail) * int(st.f_frsize)
    import shutil
    return int(shutil.disk_usage(p).free)


class ShmCache:
    def __init__(self, root, index_sha: str, plan_sha: str, rank: int, *,
                 reserve_bytes: int = DEFAULT_RESERVE_BYTES) -> None:
        self.dir = Path(root) / index_sha / plan_sha / f"rank{int(rank)}"
        self.reserve_bytes = int(reserve_bytes)
        self.disabled: str | None = None
        self.stats = {"hits": 0, "misses": 0, "corrupt": 0, "bytes_read": 0, "bytes_written": 0,
                      "stale_tmp_removed": 0, "disabled": None}
        self._sweep_tmp()

    def _sweep_tmp(self) -> None:
        """Remove leftover layer*.tmp files of an earlier failed write (only in this rank's own cache directory)."""
        if not self.dir.is_dir():
            return
        for t in self.dir.glob("layer*.tmp"):
            try:
                t.unlink()
                self.stats["stale_tmp_removed"] += 1
            except OSError:
                pass

    def _disable(self, why: str) -> None:
        self.disabled = why
        self.stats["disabled"] = why
        log.warning("shm cache %s disabled for the rest of this load: %s", self.dir, why)

    def _paths(self, layer: int) -> tuple[Path, Path]:
        return self.dir / f"layer{int(layer)}.bin", self.dir / f"layer{int(layer)}.json"

    def get(self, layer: int) -> dict[str, np.ndarray] | None:
        """{block key: u8 buffer} or None on a miss / corrupt entry."""
        binp, js = self._paths(layer)
        if not (binp.is_file() and js.is_file()):
            self.stats["misses"] += 1
            return None
        try:
            meta = json.loads(js.read_text(encoding="utf-8"))
            # copy-on-write map on POSIX: tmpfs pages are shared, not duplicated into anonymous memory (Windows keeps
            # fromfile: a mapped file there cannot be replaced / rewritten, which the CPU tests do)
            if os.name == "posix" and binp.stat().st_size:
                raw = np.memmap(binp, dtype=np.uint8, mode="c")
            else:
                raw = np.fromfile(binp, dtype=np.uint8)
            if raw.size != meta["total"]:
                raise ValueError(f"size {raw.size} != {meta['total']}")
            out = {}
            for ent in meta["blocks"]:
                o, n = ent["offset"], ent["nbytes"]
                buf = raw[o:o + n]
                if buf.size != n or (zlib.crc32(memoryview(buf)) & 0xFFFFFFFF) != ent["crc32"]:
                    raise ValueError(f"crc mismatch for {ent['key']}")
                out[ent["key"]] = buf
        except (ValueError, KeyError, OSError, TypeError) as exc:
            log.warning("shm cache %s layer %d unusable (%s); reading from the source", self.dir, layer, exc)
            self.stats["corrupt"] += 1
            return None
        self.stats["hits"] += 1
        self.stats["bytes_read"] += int(raw.size)
        return out

    def put(self, layer: int, blocks) -> None:
        """blocks: {block key: u8 buffer}. Best effort: skipped (cache disabled) when the free space would fall below
        the reserve; a failed write removes its tmp files and disables the cache. Never raises."""
        if self.disabled:
            return
        binp, js = self._paths(layer)
        tmpb, tmpj = binp.with_suffix(".bin.tmp"), js.with_suffix(".json.tmp")
        bufs = {k: np.ascontiguousarray(np.asarray(blocks[k])).reshape(-1).view(np.uint8) for k in blocks}
        total = sum(int(b.size) + ALIGN for b in bufs.values()) + 4096
        try:
            free = free_bytes(self.dir)
        except OSError as exc:
            self._disable(f"cannot stat free space: {exc}")
            return
        if free < total + self.reserve_bytes:
            self._disable(f"free {free / 1e9:.1f} GB < layer {total / 1e9:.2f} GB + reserve "
                          f"{self.reserve_bytes / 1e9:.0f} GB")
            return
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            ents, off = [], 0
            with open(tmpb, "wb") as fh:
                for key in sorted(bufs):
                    buf = bufs[key]
                    pad = -off % ALIGN                  # keep every block 64-byte aligned for typed views
                    if pad:
                        fh.write(bytes(pad))
                        off += pad
                    fh.write(memoryview(buf))
                    ents.append({"key": key, "offset": off, "nbytes": int(buf.size),
                                 "crc32": zlib.crc32(memoryview(buf)) & 0xFFFFFFFF})
                    off += int(buf.size)
            tmpj.write_text(json.dumps({"layer": int(layer), "total": off, "blocks": ents}), encoding="utf-8")
            os.replace(tmpb, binp)
            os.replace(tmpj, js)
            self.stats["bytes_written"] += off
        except Exception as exc:  # noqa: BLE001  (ENOSPC, EIO, ...: the load goes on from the source)
            for t in (tmpb, tmpj):
                try:
                    t.unlink()
                except OSError:
                    pass
            self._disable(f"write of layer {layer} failed: {exc!r}")


__all__ = ["ShmCache", "DEFAULT_ROOT", "DEFAULT_RESERVE_BYTES", "free_bytes"]
