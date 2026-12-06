"""B4 oracle result cache (PLAN §2 B4, docs/GATES.md §1; DR#4: never recompute the CPU oracle on a retry).

One `.npz` per (prompt, oracle variant), named `<key>.npz`, key = sha256 of (checkpoint index.json sha, ids sha,
mode, mxfp8_act, shared-expert layout, route-weight rounding, oracle code sha, perturbation, format version).
Written on the computing host (B6, w6) to `/dev/shm/ergo/oracle-cache/` and uploaded per file, as soon as written,
to `gs://YOUR_BUCKET/ergo-tpu/oracle-cache/`; a reader (rank 0 = w0) copies the one file it needs, by key,
into its own `/dev/shm/ergo/oracle-cache/`. A missing, unreadable or mismatching entry is a MISS (the gate is
INVALID; there is no inline fallback). Uploader / downloader / exists are injectable (tests never touch GCS).

Entry arrays (T = len(ids), k = top-k, rows = positions 0..T-1, row t predicts ids[t+1]):
  ids [T] i64; argmax, max_logprob, top2_gap [T]; topk_ids, topk_logprob [T, k] (logprob desc, then id asc);
  target_logprob [T-1]; special_ids [S] + special_logprob [T, S] (strict-thinking mask reconstruction);
  logits [T, V] f32 only when small (`full_rows_max_bytes`; TINY), router_margin [L, T] f32 (NaN on dense layers);
  layer-prompt taps: tap_layers, tap_embed (= h_in of layer 0), tap_h_out_L<i>, tap_xf_L<i>, tap_idx_L<i>
  (f32 values stored as bf16 when exact, `<name>__bf16`); `meta` = JSON (key fields, digest, k, created).
Log-probs are float64 from the f32 logits by the same formula as `runtime.gates.log_softmax` (tested bitwise).

numpy only (+ ml_dtypes); imports no ergo_tpu.model|kernels|runtime and no torch / JAX.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import ml_dtypes
import numpy as np

CACHE_FORMAT = 1
GCS_CACHE = "gs://YOUR_BUCKET/ergo-tpu/oracle-cache/"
GCS_ALLOWED_PREFIX = "gs://YOUR_BUCKET/ergo-tpu/"      # review:1 NIT 8: the only remote this cache touches
UPLOADED_SUFFIX = ".uploaded"     # marker next to an entry whose upload succeeded (shm-clean may then drop the entry)
LOCAL_CACHE = "/dev/shm/ergo/oracle-cache"
CKPT_ROOT = "/dev/shm/ergo/oracle-ckpt"
INDEX_FILE = "model.safetensors.index.json"
# the math the oracle numbers depend on (stream.py is orchestration: it is NOT hashed, its perturbation is versioned
# by stream.PERTURB_VERSION inside the key). Paths relative to the ergo_tpu package.
ORACLE_CODE_FILES = ("reference/naive.py", "reference/mxfp.py", "numerics.py")
FULL_ROWS_MAX_BYTES = 64 << 20
_PKG = Path(__file__).resolve().parents[1]
_BF16 = np.dtype(ml_dtypes.bfloat16)


# ------------------------------------------------------------------------------------------------ key
def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ids_sha(ids) -> str:
    return sha256_hex(json.dumps([int(i) for i in ids]).encode())


def oracle_code_sha(pkg_root: str | os.PathLike | None = None, files: Iterable[str] = ORACLE_CODE_FILES) -> str:
    """sha256 over (relative path, file bytes with CRLF -> LF) of the oracle math files: the same tree hashes the same
    on Windows and on the pod hosts."""
    root = Path(pkg_root) if pkg_root is not None else _PKG
    h = hashlib.sha256()
    for rel in files:
        h.update(rel.encode() + b"\0" + (root / rel).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def index_sha(byte_source: Any) -> str:
    """sha256 of the checkpoint's model.safetensors.index.json (ByteSource: size/read, or a local directory)."""
    if isinstance(byte_source, (str, os.PathLike)):
        return sha256_hex((Path(byte_source) / INDEX_FILE).read_bytes())
    return sha256_hex(bytes(byte_source.read(INDEX_FILE, 0, byte_source.size(INDEX_FILE))))


@dataclass(frozen=True)
class OracleKey:
    index_sha: str
    ids_sha: str
    n_ids: int
    mode: str                          # engine | fp32 | sglang
    mxfp8_act: bool
    shared_layout: str
    round_route_bf16: bool
    code_sha: str
    perturb_seed: int | None = None    # engine-pert
    perturb_version: int | None = None
    fmt: int = CACHE_FORMAT

    @classmethod
    def make(cls, *, ids, index_sha: str, mode: str, mxfp8_act: bool, shared_layout: str, round_route_bf16: bool,
             code_sha: str, perturb_seed: int | None = None, perturb_version: int | None = None) -> "OracleKey":
        """Normalized: MXFP8 and route-weight rounding only exist in mode "engine" (naive._Num), so they are False
        in the key of the other modes; a perturbation always carries its version."""
        if shared_layout not in ("in_out", "out_in"):
            raise ValueError(f"shared_layout {shared_layout!r}")
        eng = mode == "engine"
        if perturb_seed is not None and perturb_version is None:
            from ergo_tpu.reference.stream import PERTURB_VERSION
            perturb_version = PERTURB_VERSION
        return cls(index_sha=index_sha, ids_sha=ids_sha(ids), n_ids=len(list(ids)), mode=str(mode),
                   mxfp8_act=bool(mxfp8_act) and eng, shared_layout=shared_layout,
                   round_route_bf16=bool(round_route_bf16) and eng, code_sha=code_sha,
                   perturb_seed=None if perturb_seed is None else int(perturb_seed),
                   perturb_version=None if perturb_seed is None else int(perturb_version))

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def digest(self) -> str:
        return sha256_hex(json.dumps(self.as_dict(), sort_keys=True).encode())

    @property
    def filename(self) -> str:
        return f"{self.digest}.npz"


def key_params(*, source: Any, mode: str = "engine", mxfp8_act: bool = True, shared_layout: str = "in_out",
               round_route_bf16: bool = False, code_sha: str | None = None) -> dict:
    """Everything of the key except the ids (the gate reader and the B6 writer both build keys from this)."""
    return dict(index_sha=index_sha(source), mode=mode, mxfp8_act=bool(mxfp8_act), shared_layout=shared_layout,
                round_route_bf16=bool(round_route_bf16), code_sha=code_sha or oracle_code_sha())


# ------------------------------------------------------------------------------------------------ entry
def log_softmax(x) -> np.ndarray:
    """float64 log-softmax over the last axis: the formula of runtime.gates.log_softmax (bitwise; tested)."""
    x = np.asarray(x, np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def topk_rows(lsm: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k of each row by logprob descending, then id ascending (same algorithm as gates.rows_from_logprobs)."""
    n, v = lsm.shape
    k = min(int(k), v)
    part = np.argpartition(-lsm, k - 1, axis=-1)[:, :k] if k < v else np.tile(np.arange(k), (n, 1))
    order = np.lexsort((part, -np.take_along_axis(lsm, part, -1)), axis=-1)
    top = np.take_along_axis(part, order, -1)
    return top, np.take_along_axis(lsm, top, -1)


def _compact(name: str, a: np.ndarray) -> tuple[str, np.ndarray]:
    a = np.asarray(a)
    if a.dtype == np.float32 and a.size and np.array_equal(a.astype(_BF16).astype(np.float32), a):
        return name + "__bf16", a.astype(_BF16).view(np.uint16)
    return name, a


def _expand(name: str, a: np.ndarray) -> tuple[str, np.ndarray]:
    if name.endswith("__bf16"):
        return name[: -len("__bf16")], np.asarray(a).view(_BF16).astype(np.float32)
    return name, a


def build_entry(key: OracleKey, ids, logits, *, k: int = 20, special_ids=(), full_rows_max_bytes: int =
                FULL_ROWS_MAX_BYTES, router_margin=None, taps: Mapping | None = None, row_chunk: int = 256,
                extra_meta: dict | None = None) -> Iterable[tuple[str, np.ndarray]]:
    """(name, array) pairs of one cache entry (streamed: taps are read one layer at a time). logits f32 [T, V]."""
    ids = np.asarray([int(i) for i in ids], np.int64)
    logits = np.asarray(logits.numpy() if hasattr(logits, "numpy") else logits, np.float32)
    t, v = logits.shape
    if t != len(ids):
        raise ValueError(f"logits rows {t} != len(ids) {len(ids)}")
    sp = np.asarray(sorted({int(s) for s in special_ids if 0 <= int(s) < v}), np.int64)
    kk = min(int(k), v)
    am = np.empty(t, np.int64)
    mx = np.empty(t, np.float64)
    gap2 = np.empty(t, np.float64)
    tk_i = np.empty((t, kk), np.int64)
    tk_l = np.empty((t, kk), np.float64)
    tgt = np.empty(max(t - 1, 0), np.float64)
    spl = np.empty((t, len(sp)), np.float64)
    for r0 in range(0, t, row_chunk):
        r1 = min(t, r0 + row_chunk)
        lsm = log_softmax(logits[r0:r1])
        am[r0:r1] = lsm.argmax(-1)
        mx[r0:r1] = lsm.max(-1)
        tk_i[r0:r1], tk_l[r0:r1] = topk_rows(lsm, kk)
        gap2[r0:r1] = (tk_l[r0:r1, 0] - tk_l[r0:r1, 1]) if kk > 1 else np.inf
        spl[r0:r1] = lsm[:, sp]
        rr = np.arange(r0, min(r1, t - 1))
        tgt[rr] = lsm[rr - r0, ids[rr + 1]]
    meta = dict(key=key.as_dict(), digest=key.digest, k=kk, vocab=v, created=time.time(),
                full_rows=bool(t * v * 4 <= full_rows_max_bytes), **(extra_meta or {}))
    yield "meta", np.frombuffer(json.dumps(meta, sort_keys=True).encode(), np.uint8)
    yield "ids", ids
    yield "argmax", am
    yield "max_logprob", mx
    yield "top2_gap", gap2
    yield "topk_ids", tk_i
    yield "topk_logprob", tk_l
    yield "target_logprob", tgt
    yield "special_ids", sp
    yield "special_logprob", spl
    if meta["full_rows"]:
        yield "logits", logits
    if router_margin is not None:
        yield "router_margin", np.asarray(router_margin, np.float32)
    if taps is not None:
        layers = sorted(int(i) for i in taps)
        yield "tap_layers", np.asarray(layers, np.int64)
        for i in layers:
            ti = taps[i]
            if i == layers[0] == 0:
                yield _compact("tap_embed", np.asarray(ti["h_in"], np.float32))
            elif i == layers[0]:
                yield _compact(f"tap_h_in_L{i}", np.asarray(ti["h_in"], np.float32))
            yield _compact(f"tap_h_out_L{i}", np.asarray(ti["h_out"], np.float32))
            yield _compact(f"tap_xf_L{i}", np.asarray(ti["xf"], np.float32))
            if "idx" in ti and ti["idx"] is not None:
                yield f"tap_idx_L{i}", np.asarray(ti["idx"], np.int32)


def write_npz(path: str | os.PathLike, items: Iterable[tuple[str, np.ndarray]]) -> Path:
    """Streamed, atomic .npz writer (uncompressed, zip64; one array in memory at a time): tmp file + os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
            for name, arr in items:
                with zf.open(name + ".npy", "w", force_zip64=True) as f:
                    np.lib.format.write_array(f, np.asarray(arr), allow_pickle=False)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


class Entry:
    """A loaded cache entry: lazy array access by name (bf16-compacted arrays expanded), `meta`, `taps(layers)`."""

    def __init__(self, path: str | os.PathLike) -> None:
        self.path = Path(path)
        self._z = np.load(self.path, allow_pickle=False)
        self._names = {raw.removesuffix("__bf16"): raw for raw in self._z.files}
        self.meta = json.loads(bytes(self._z["meta"]).decode()) if "meta" in self._z.files else {}

    def __contains__(self, name: str) -> bool:
        return name in self._names

    def __getitem__(self, name: str) -> np.ndarray:
        raw = self._names[name]
        return _expand(raw, self._z[raw])[1]

    def get(self, name: str, default=None):
        return self[name] if name in self else default

    def tap_layers(self) -> list[int]:
        return [int(i) for i in self["tap_layers"]] if "tap_layers" in self else []

    def taps(self, layers) -> dict | None:
        """{layer: {"h_in", "h_out", "xf", "idx"?}} (f32 / i32 numpy) or None when any layer is not stored."""
        have = set(self.tap_layers())
        layers = [int(i) for i in layers]
        if not layers or any(i not in have for i in layers):
            return None
        first = min(have)
        out: dict[int, dict] = {}
        h_out: dict[int, np.ndarray] = {}           # h_in of layer i IS h_out of layer i-1 (one array, not two)

        def h_out_of(i: int) -> np.ndarray:
            if i not in h_out:
                h_out[i] = self[f"tap_h_out_L{i}"]
            return h_out[i]
        for i in sorted(layers):
            if i == first:
                h_in = self["tap_embed"] if i == 0 and "tap_embed" in self else self.get(f"tap_h_in_L{i}")
            else:
                h_in = h_out_of(i - 1) if f"tap_h_out_L{i - 1}" in self else None
            if h_in is None:
                return None
            t = {"h_in": h_in, "h_out": h_out_of(i), "xf": self[f"tap_xf_L{i}"]}
            if f"tap_idx_L{i}" in self:
                t["idx"] = self[f"tap_idx_L{i}"]
            out[i] = t
        return out

    def close(self) -> None:
        self._z.close()


# ------------------------------------------------------------------------------------------------ store (local + GCS)
def _gcloud(args: list[str], timeout: float = 3600) -> subprocess.CompletedProcess:
    return subprocess.run(["gcloud", "storage", *args], capture_output=True, text=True, timeout=timeout)


def gcs_upload(local: str, url: str) -> bool:
    return _gcloud(["cp", str(local), url]).returncode == 0


def gcs_download(url: str, local: str) -> bool:
    return _gcloud(["cp", url, str(local)]).returncode == 0


def gcs_exists(url: str) -> bool:
    return _gcloud(["ls", url], timeout=120).returncode == 0


class OracleCache:
    """Local directory + optional remote prefix (gs://...). `get` copies a remote entry by key into the local dir.
    `fetch(url, local) -> bool`, `upload(local, url) -> bool`, `exists(url) -> bool` default to `gcloud storage`."""

    def __init__(self, local_dir: str | os.PathLike, remote: str | None = None, *,
                 fetch: Callable[[str, str], bool] | None = None, upload: Callable[[str, str], bool] | None = None,
                 exists: Callable[[str], bool] | None = None, drop_local_after_upload: bool = False) -> None:
        self.local = Path(local_dir)
        self.remote = (remote.rstrip("/") + "/") if remote else None
        if self.remote and not self.remote.startswith(GCS_ALLOWED_PREFIX):
            raise ValueError(f"oracle cache remote {remote!r} is outside {GCS_ALLOWED_PREFIX}")
        self.drop_local_after_upload = bool(drop_local_after_upload)
        self.fetch = fetch or gcs_download
        self.upload = upload or gcs_upload
        self.exists = exists or gcs_exists
        self.errors: list[str] = []
        self.uploads: list[dict] = []

    def local_path(self, key: OracleKey) -> Path:
        return self.local / key.filename

    def remote_url(self, key: OracleKey) -> str | None:
        return self.remote + key.filename if self.remote else None

    def has(self, key: OracleKey, *, remote: bool = True) -> bool:
        if self.local_path(key).exists():
            return True
        url = self.remote_url(key)
        return bool(remote and url and self.exists(url))

    def get(self, key: OracleKey) -> Entry | None:
        """The verified entry for `key`, or None (a miss: absent, download failed, unreadable or another key)."""
        p = self.local_path(key)
        if not p.exists() and self.remote:
            self.local.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.name + ".part")
            try:
                ok = self.fetch(self.remote_url(key), str(tmp))
            except Exception as e:  # noqa: BLE001
                ok = False
                self.errors.append(f"fetch {key.filename}: {e!r}")
            if ok and tmp.exists():
                os.replace(tmp, p)
            else:
                tmp.unlink(missing_ok=True)
        if not p.exists():
            return None
        try:
            e = Entry(p)
        except Exception as ex:  # noqa: BLE001
            self.errors.append(f"unreadable {p.name}: {ex!r}")
            return None
        if e.meta.get("key") != key.as_dict():
            self.errors.append(f"{p.name}: stored key {e.meta.get('key')} != requested")
            e.close()
            return None
        return e

    def put(self, key: OracleKey, items: Iterable[tuple[str, np.ndarray]], *, upload: bool = True) -> Path:
        """Write the entry atomically; then (remote set) upload it at once and record size / seconds / MB/s."""
        p = write_npz(self.local_path(key), items)
        if upload and self.remote:
            t0 = time.perf_counter()
            ok = bool(self.upload(str(p), self.remote_url(key)))
            dt = time.perf_counter() - t0
            size = p.stat().st_size
            self.uploads.append({"file": p.name, "bytes": size, "s": round(dt, 3), "ok": ok,
                                 "mb_s": round(size / 1e6 / dt, 1) if dt > 0 else None})
            if not ok:
                self.errors.append(f"upload {p.name} -> {self.remote_url(key)} failed")
            else:
                # review:1 MED 1: mark the verified upload, so shm-clean may reclaim the RAM-backed local copy;
                # with drop_local_after_upload the copy goes at once (a later get() fetches it back by key)
                p.with_name(p.name + UPLOADED_SUFFIX).write_text(self.remote_url(key) or "", encoding="utf-8")
                if self.drop_local_after_upload:
                    p.unlink(missing_ok=True)
                    p.with_name(p.name + UPLOADED_SUFFIX).unlink(missing_ok=True)
        return p


class GateStore:
    """What the gates read (runtime/gates.CacheOracle): `entry(ids)` and `taps(ids, layers)` under fixed key
    parameters (the gate's oracle: mode engine, the run's mxfp8 / rounding, ORACLE_SHARED_LAYOUT)."""

    def __init__(self, cache: OracleCache, params: dict) -> None:
        self.cache = cache
        self.params = dict(params)

    def key(self, ids) -> OracleKey:
        return OracleKey.make(ids=list(ids), **self.params)

    def entry(self, ids) -> Entry | None:
        e = self.cache.get(self.key(ids))
        if e is not None and [int(i) for i in e["ids"]] != [int(i) for i in ids]:
            self.cache.errors.append("entry ids differ from the request")
            return None
        return e

    def taps(self, ids, layers) -> dict | None:
        e = self.entry(ids)
        return None if e is None else e.taps(layers)


def open_cache(location: str, *, local_dir: str | None = None, fetch=None, upload=None, exists=None) -> OracleCache:
    """`location`: a gs:// prefix (local copy dir = `local_dir` or LOCAL_CACHE) or a local directory."""
    if str(location).startswith("gs://"):
        return OracleCache(local_dir or LOCAL_CACHE, str(location), fetch=fetch, upload=upload, exists=exists)
    return OracleCache(location, None)


__all__ = ["OracleKey", "OracleCache", "GateStore", "Entry", "key_params", "build_entry", "write_npz",
           "oracle_code_sha", "index_sha", "ids_sha", "log_softmax", "topk_rows", "open_cache", "GCS_CACHE",
           "LOCAL_CACHE", "CKPT_ROOT"]
