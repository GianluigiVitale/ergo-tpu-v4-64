"""Byte and tensor sources (group E, DESIGN §7.1). GcsSource imports google.cloud.storage lazily and only allows
gs://YOUR_BUCKET/models/Ergo-mxfp4/ (target) and gs://YOUR_BUCKET/models/Ergo-dspark/ (DSpark draft,
SPEC-DECODE §1) (never lists the bucket: object names come from the index / the draft's single file name)."""
from __future__ import annotations

import logging
import os
import random
import threading
import time
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

ALLOWED_GCS_PREFIX = "gs://YOUR_BUCKET/models/Ergo-mxfp4/"
DRAFT_GCS_PREFIX = "gs://YOUR_BUCKET/models/Ergo-dspark/"
ALLOWED_GCS_PREFIXES = (ALLOWED_GCS_PREFIX, DRAFT_GCS_PREFIX)
INDEX_FILE = "model.safetensors.index.json"

log = logging.getLogger(__name__)


class SourceError(IOError):
    """Unrecoverable byte-source failure (short read, generation change, path outside the root)."""


class ByteSource(Protocol):
    def size(self, file: str) -> int: ...
    def read(self, file: str, offset: int, length: int) -> bytes: ...     # thread-safe


class TensorSource(Protocol):
    def info(self, name: str): ...
    def get(self, name: str, index: tuple[slice, ...] = ()) -> np.ndarray: ...


def _check_rel(file: str) -> str:
    p = file.replace("\\", "/")
    if not p or p.startswith("/") or ":" in p or any(part in ("", "..") for part in p.split("/")):
        raise SourceError(f"invalid object name {file!r}")
    return p


class LocalFileSource:
    """Positional reads on a directory (tests, /dev/shm copies). Thread-safe: os.pread where available, otherwise
    one open handle per (thread, file)."""

    def __init__(self, root: str | os.PathLike) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise SourceError(f"not a directory: {self.root}")
        self._tls = threading.local()
        self._fds: dict[str, int] = {}
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return f"LocalFileSource({str(self.root)!r})"

    def _path(self, file: str) -> Path:
        return self.root / _check_rel(file)

    def size(self, file: str) -> int:
        return self._path(file).stat().st_size

    def read(self, file: str, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0:
            raise SourceError(f"bad range {offset}+{length} in {file}")
        if length == 0:
            return b""
        if hasattr(os, "pread"):
            with self._lock:
                fd = self._fds.get(file)
                if fd is None:
                    fd = os.open(self._path(file), os.O_RDONLY)
                    self._fds[file] = fd
            chunks, got = [], 0
            while got < length:
                b = os.pread(fd, length - got, offset + got)
                if not b:
                    break
                chunks.append(b)
                got += len(b)
            data = b"".join(chunks)
        else:
            handles = getattr(self._tls, "handles", None)
            if handles is None:
                handles = self._tls.handles = {}
            fh = handles.get(file)
            if fh is None:
                fh = handles[file] = open(self._path(file), "rb")
            fh.seek(offset)
            data = fh.read(length)
        if len(data) != length:
            raise SourceError(f"short read {file}@{offset}: wanted {length}, got {len(data)} (truncated file?)")
        return data

    def close(self) -> None:
        with self._lock:
            for fd in self._fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._fds.clear()


def parse_gcs_url(url: str) -> tuple[str, str]:
    """-> (bucket, prefix) after enforcing the allowlist (DESIGN §7.1, BRIEF bucket guard)."""
    u = url if url.endswith("/") else url + "/"
    if not any(u.startswith(p) for p in ALLOWED_GCS_PREFIXES):
        raise SourceError(f"GCS url {url!r} is outside the allowlist {ALLOWED_GCS_PREFIXES}")
    rest = u[len("gs://"):]
    bucket, _, prefix = rest.partition("/")
    if ".." in prefix.split("/"):
        raise SourceError(f"invalid GCS prefix {prefix!r}")
    return bucket, prefix


class GcsSource:
    """Ranged blob reads (raw_download, retries with exponential backoff, generation pin).

    * no listing: object names come from the index; the first `size()`/`read()` of an object fetches its metadata
      once (one GET) and pins its generation + crc32c; all later reads ask for that exact generation, so a replaced
      object fails (NotFound) instead of silently mixing two versions;
    * thread-safe: one storage client per thread (or the injected `client`, which must be thread-safe);
    * `client` / `client_factory` are for tests (in-memory fake with injected failures).
    """

    def __init__(self, url: str, *, retries: int = 5, backoff_s: float = 0.5, client: Any = None,
                 client_factory: Callable[[], Any] | None = None) -> None:
        self.url = url
        self.bucket_name, self.prefix = parse_gcs_url(url)
        self.retries = int(retries)
        self.backoff_s = float(backoff_s)
        self._client = client
        self._factory = client_factory
        self._tls = threading.local()
        self._meta: dict[str, dict] = {}
        self._lock = threading.Lock()
        self.stats = {"reads": 0, "bytes": 0, "retries": 0}

    def __repr__(self) -> str:
        return f"GcsSource({self.url!r})"

    def _bucket(self):
        b = getattr(self._tls, "bucket", None)
        if b is None:
            if self._client is not None:
                client = self._client
            elif self._factory is not None:
                client = self._factory()
            else:
                from google.cloud import storage  # lazy: extra [pod]
                client = storage.Client()
            b = self._tls.bucket = client.bucket(self.bucket_name)
        return b

    @staticmethod
    def _fatal(exc: BaseException) -> bool:
        name = type(exc).__name__
        return isinstance(exc, (SourceError, PermissionError, FileNotFoundError)) or name in (
            "NotFound", "Forbidden", "Unauthorized", "PreconditionFailed")

    def _retry(self, what: str, fn: Callable[[], Any]) -> Any:
        delay = self.backoff_s
        for attempt in range(self.retries + 1):
            try:
                return fn()
            except Exception as exc:  # noqa: BLE001 - classified below
                if self._fatal(exc) or attempt == self.retries:
                    raise
                with self._lock:
                    self.stats["retries"] += 1
                log.warning("gcs %s failed (%s: %s); retry %d/%d in %.2fs", what, type(exc).__name__, exc,
                            attempt + 1, self.retries, delay)
                time.sleep(delay * (1.0 + 0.25 * random.random()))
                delay = min(delay * 2.0, 30.0)
        raise AssertionError("unreachable")

    def metadata(self, file: str) -> dict:
        """{size, generation, crc32c} of an object, fetched once and pinned."""
        f = _check_rel(file)
        with self._lock:
            m = self._meta.get(f)
        if m is not None:
            return m

        def get():
            blob = self._bucket().get_blob(self.prefix + f)
            if blob is None:
                raise SourceError(f"gs://{self.bucket_name}/{self.prefix}{f} does not exist")
            return {"size": int(blob.size), "generation": int(blob.generation), "crc32c": blob.crc32c}

        m = self._retry(f"stat {f}", get)
        with self._lock:
            m = self._meta.setdefault(f, m)
        return m

    def generations(self) -> dict[str, int]:
        with self._lock:
            return {k: v["generation"] for k, v in self._meta.items()}

    def size(self, file: str) -> int:
        return self.metadata(file)["size"]

    def read(self, file: str, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0:
            raise SourceError(f"bad range {offset}+{length} in {file}")
        if length == 0:
            return b""
        f = _check_rel(file)
        m = self.metadata(f)
        if offset + length > m["size"]:
            raise SourceError(f"range {offset}+{length} beyond end of {f} ({m['size']} B)")

        def get():
            blob = self._bucket().blob(self.prefix + f, generation=m["generation"])
            data = blob.download_as_bytes(start=offset, end=offset + length - 1, raw_download=True, checksum=None)
            if len(data) != length:
                raise IOError(f"short ranged read {f}@{offset}: {len(data)} of {length} B")
            return data

        data = self._retry(f"read {f}@{offset}+{length}", get)
        with self._lock:
            self.stats["reads"] += 1
            self.stats["bytes"] += length
        return data


def open_byte_source(spec: str | os.PathLike) -> ByteSource:
    """"local:/dir" | "/dir" | "gs://YOUR_BUCKET/models/Ergo-mxfp4/"."""
    s = os.fspath(spec)
    if s.startswith("gs://"):
        return GcsSource(s)
    if s.startswith("local:"):
        s = s[len("local:"):]
    return LocalFileSource(s)


_NP = {"U8": np.uint8, "F32": np.float32}


def st_numpy_dtype(dtype: str) -> np.dtype:
    if dtype == "BF16":
        import ml_dtypes
        return np.dtype(ml_dtypes.bfloat16)
    if dtype not in _NP:
        raise ValueError(f"unsupported safetensors dtype {dtype}")
    return np.dtype(_NP[dtype])


class IndexedTensorSource:
    """TensorSource over a ByteSource + parsed index: `get(name, (slice_dim0, ...))` does one ranged read of the
    leading-dim slice and applies the remaining index on the host (used by A's stream oracle and by tests)."""

    def __init__(self, byte_source: ByteSource, infos: dict | None = None) -> None:
        from ergo_tpu.loader.safetensors_index import read_index
        self.source = byte_source
        self.infos = infos if infos is not None else read_index(byte_source)

    def names(self) -> list[str]:
        return sorted(self.infos)

    def info(self, name: str):
        return self.infos[name]

    def get(self, name: str, index: tuple = ()) -> np.ndarray:
        ti = self.infos[name]
        dt = st_numpy_dtype(ti.dtype)
        shape = tuple(ti.shape)
        if not isinstance(index, tuple):
            index = (index,)
        lead = index[0] if index else slice(None)
        rest = index[1:]
        if not shape:
            raw = self.source.read(ti.file, ti.data_offset, ti.nbytes)
            return np.frombuffer(raw, dtype=dt).reshape(shape).copy()
        row = int(np.prod(shape[1:], dtype=np.int64)) * dt.itemsize
        squeeze = False
        if isinstance(lead, (int, np.integer)):
            i = int(lead) + (shape[0] if lead < 0 else 0)
            if not 0 <= i < shape[0]:
                raise IndexError(f"{name}: index {lead} out of range {shape[0]}")
            lead, squeeze = slice(i, i + 1), True
        if not isinstance(lead, slice):
            raise TypeError("leading index must be an int or a slice")
        start, stop, step = lead.indices(shape[0])
        n = max(0, stop - start)
        if step != 1:
            # read the covering contiguous range, then step on the host
            sub = self.get(name, (slice(start, stop),))
            out = sub[::step]
        else:
            raw = self.source.read(ti.file, ti.data_offset + start * row, n * row) if n else b""
            out = np.frombuffer(raw, dtype=dt).reshape((n,) + shape[1:]).copy()
        if squeeze:
            out = out[0]
            return out[rest] if rest else out
        return out[(slice(None),) + rest] if rest else out


def open_tensor_source(spec: str) -> TensorSource:
    """"local:/dir" | "/dir" | "gs://YOUR_BUCKET/models/Ergo-mxfp4/"."""
    return IndexedTensorSource(open_byte_source(spec))


__all__ = ["ALLOWED_GCS_PREFIX", "ALLOWED_GCS_PREFIXES", "DRAFT_GCS_PREFIX", "INDEX_FILE", "SourceError", "ByteSource", "TensorSource", "LocalFileSource",
           "GcsSource", "IndexedTensorSource", "parse_gcs_url", "open_byte_source", "open_tensor_source",
           "st_numpy_dtype"]
