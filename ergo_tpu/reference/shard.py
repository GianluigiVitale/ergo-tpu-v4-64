"""Sharded CPU oracle (audit 2026-12-03 #10): split the oracle jobs of one B6 precompute or one deferred seal
(`scripts/oracle_precompute.py --todo`) over N CPU hosts by SEQUENCE, then merge.

Why by sequence (not by layer range): every job of `StreamOracle.prefill_many` is an independent forward of one
(ids, mode) through all layers (`naive.layer_forward` per job; the layer-major pass only shares the weight reads and
the dequantized experts, both bitwise the same values for any job set, tested). So a job computed on shard k is the
same computation as in the unsharded pass: same M (= len(ids)), same code. A layer-range pipeline would move hidden
states between hosts and keep one host idle per stage; it buys nothing here. What CAN change the bits is the CPU
math library: BLAS blocking depends on M and the thread count, and kernels dispatch on the CPU flags (playbook
incidents/numerics-parity/006). Each shard therefore records its `provenance()` and the merge refuses shards that
disagree (pin `--torch-threads` on every host and run the same venv).

Plan: a deterministic longest-processing-time assignment over ALL sequences of the todo (cache hits included, so a
cache that changes between host starts cannot move a sequence to two shards or to none), wave by wave (wave 0 = the
priority gates of `--priority`, wave 1 = the rest, with `--waves 2`). `cost()` is an estimate [E]; it only balances
the hosts, it never changes a result.

Shard output directory (local; optionally mirrored under gs://YOUR_BUCKET/ergo-tpu/):
  manifest.json            this file's MANIFEST_FORMAT, the todo sha, the plan, the key params, the provenance, and per
                           finished sequence its logits file + sha256 (rewritten atomically after every sequence)
  logits/<ids_sha>.npy     f32 [T, V] full logits of one sequence (exactly what the unsharded checker keeps in RAM)
The merge reads the manifests, checks plan / key params / provenance / file sha256 / coverage and hands the same
f32 logits to the same `runtime.gates.complete_deferred` as the unsharded checker: the verdict is the same bytes.

numpy + stdlib only (no torch / JAX import at module level).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

MANIFEST_FORMAT = 1
MANIFEST = "manifest.json"
LOGITS_DIR = "logits"
# provenance fields that may differ between shards (everything else must be equal for a bitwise merge)
PROVENANCE_FREE = ("host", "pid", "argv", "dequant_cache_gb")
# env vars that select / size the CPU math kernels (recorded; the documented `env -i` launch clears them)
PROVENANCE_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "ATEN_CPU_CAPABILITY",
                  "MKL_ENABLE_INSTRUCTIONS", "MKL_CBWR", "DNNL_MAX_CPU_ISA", "KMP_AFFINITY", "GOMP_CPU_AFFINITY")
# cost() [E]: a routed-expert touch (the f32 copy of one expert pair, 2 x 8192 x 4096 floats) ~ 3 token-layers of
# math; it only balances the shards
EXPERT_TOUCH_COST = 3.0


def ids_sha(ids) -> str:
    """Same digest as reference.cache.ids_sha (the cache key's ids field)."""
    return hashlib.sha256(json.dumps([int(i) for i in ids]).encode()).hexdigest()


def todo_sha(todo: dict) -> str:
    """Canonical digest of an oracle_todo.json (formatting-independent)."""
    return hashlib.sha256(json.dumps(todo, sort_keys=True).encode()).hexdigest()


def parse_shard(spec: str | None) -> tuple[int, int] | None:
    """"i/n" (0-based, 0 <= i < n) -> (i, n); None / "" -> None (no sharding)."""
    if not spec:
        return None
    try:
        a, b = str(spec).split("/")
        i, n = int(a), int(b)
    except ValueError:
        raise ValueError(f"--shard {spec!r}: expected i/n, e.g. 0/4") from None
    if n < 1 or not 0 <= i < n:
        raise ValueError(f"--shard {spec!r}: need 0 <= i < n")
    return i, n


def cost(n_tokens: int, n_experts: int = 256, top_k: int = 8) -> float:
    """[E] relative CPU cost of one job: its token-layers plus the expected routed experts it touches per layer."""
    t = int(n_tokens)
    touched = n_experts * (1.0 - (1.0 - top_k / n_experts) ** t) if n_experts else 0.0
    return float(t) + EXPERT_TOUCH_COST * touched


def assign(lengths: list[int], n: int, waves: list[int] | None = None, **cost_kw) -> list[int]:
    """Shard index per item: LPT (largest cost first, ties by item index) onto the least-loaded shard (ties: lowest
    index), wave by wave (loads carried over, so the total stays balanced). Deterministic for a given input."""
    waves = [0] * len(lengths) if waves is None else list(waves)
    if len(waves) != len(lengths):
        raise ValueError("assign: waves and lengths differ in length")
    out = [-1] * len(lengths)
    load = [0.0] * int(n)
    for w in sorted(set(waves)):
        items = sorted((i for i in range(len(lengths)) if waves[i] == w),
                       key=lambda i: (-cost(lengths[i], **cost_kw), i))
        for i in items:
            k = min(range(int(n)), key=lambda s: (load[s], s))
            out[i] = k
            load[k] += cost(lengths[i], **cost_kw)
    return out


def priority_waves(item_gates: list[set[str]], priority: list[str], waves: int) -> list[int]:
    """Wave per item: 0 when any of its gates is a priority gate, else 1 (waves == 2); all 0 with waves == 1."""
    if int(waves) not in (1, 2):
        raise ValueError("--waves must be 1 or 2")
    if int(waves) == 1:
        return [0] * len(item_gates)
    pr = set(priority)
    return [0 if (g & pr) else 1 for g in item_gates]


def priority_order(item_gates: list[set[str]], priority: list[str]) -> list[int]:
    """Item indices in job order: items of priority[0] first, then priority[1], ..., then the rest; stable."""
    rank = {g: r for r, g in enumerate(priority)}

    def r(i):
        return min((rank[g] for g in item_gates[i] if g in rank), default=len(rank))
    return sorted(range(len(item_gates)), key=lambda i: (r(i), i))


def make_plan(seqs: list[tuple], item_gates: list[set[str]], n: int, *, waves: int = 1,
              priority: list[str] = (), **cost_kw) -> list[dict]:
    """The plan every shard and the merge compute identically: per sequence (in todo order) its ids_sha, length,
    gates, wave and shard."""
    wv = priority_waves(item_gates, list(priority), waves)
    sh = assign([len(s) for s in seqs], n, wv, **cost_kw)
    return [{"ids_sha": ids_sha(s), "len": len(s), "gates": sorted(g), "wave": w, "shard": k}
            for s, g, w, k in zip(seqs, item_gates, wv, sh)]


# ------------------------------------------------------------------------------------------------ provenance
def _cpuinfo(path: str = "/proc/cpuinfo") -> dict:
    out: dict[str, Any] = {}
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {"cpu_model": platform.processor() or None, "cpu_flags_sha": None, "cpus": os.cpu_count()}
    model = flags = None
    for line in text.splitlines():
        k, _, v = line.partition(":")
        k = k.strip()
        if k == "model name" and model is None:
            model = v.strip()
        elif k == "flags" and flags is None:
            flags = " ".join(sorted(v.split()))
    out["cpu_model"] = model
    out["cpu_flags_sha"] = hashlib.sha256(flags.encode()).hexdigest()[:16] if flags else None
    out["cpus"] = os.cpu_count()
    return out


def provenance(*, code_sha: str | None = None, cpuinfo: str = "/proc/cpuinfo", extra: dict | None = None) -> dict:
    """What the oracle bits may depend on besides the inputs: library versions, torch thread count, torch's CPU kernel
    dispatch level, the math-library env vars, CPU model and flags, Python, the oracle code sha; `extra` adds the
    run's job_threads / store_f32 (strict) and dequant_cache_gb (informational). `host` / `pid` / `argv` are
    informational (PROVENANCE_FREE)."""
    import socket
    p: dict[str, Any] = {"python": sys.version.split()[0], "machine": platform.machine(), "numpy": np.__version__,
                         "code_sha": code_sha}
    try:
        import ml_dtypes
        p["ml_dtypes"] = ml_dtypes.__version__
    except Exception:  # noqa: BLE001
        p["ml_dtypes"] = None
    try:
        import torch
        p["torch"] = torch.__version__
        p["torch_threads"] = int(torch.get_num_threads())
    except Exception:  # noqa: BLE001
        p["torch"] = p["torch_threads"] = None
    try:
        import torch
        p["torch_cpu_capability"] = str(torch.backends.cpu.get_cpu_capability())
    except Exception:  # noqa: BLE001
        p["torch_cpu_capability"] = None
    p["env"] = {k: os.environ[k] for k in PROVENANCE_ENV if k in os.environ}
    p.update(_cpuinfo(cpuinfo))
    p["host"] = socket.gethostname()
    p["pid"] = os.getpid()
    p.update(extra or {})
    return p


def provenance_diff(a: dict, b: dict) -> list[str]:
    keys = sorted((set(a) | set(b)) - set(PROVENANCE_FREE))
    return [f"{k}: {a.get(k)!r} != {b.get(k)!r}" for k in keys if a.get(k) != b.get(k)]


# ------------------------------------------------------------------------------------------------ shard writer
def _atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str), encoding="utf-8")
    os.replace(tmp, path)


def file_sha256(path: str | os.PathLike, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class ShardWriter:
    """Writes one shard's results: logits/<ids_sha>.npy (atomic) + manifest.json after every sequence; `upload`
    (local, url) mirrors each file under `remote` (a gs:// prefix under the allowed bucket). Resumable: sequences
    already in a manifest of the same header (and with an intact file) are `done()` and are not recomputed.

    Mirror repair (review 2026-12-03 HIGH): each sequence records `pushed` = the URL its file was uploaded to (None
    until an upload succeeded). A resumed writer, and `finish()`, re-push every done file whose `pushed` is not this
    writer's remote URL, so rerunning a shard after a failed upload repairs the gs mirror. `errors` lists only the
    failures still unresolved (a failed push that a retry repaired is in `push_log`, not in `errors`)."""

    def __init__(self, out_dir: str | os.PathLike, header: dict, *, remote: str | None = None,
                 upload: Callable[[str, str], bool] | None = None) -> None:
        self.dir = Path(out_dir)
        self.header = dict(header, format=MANIFEST_FORMAT, kind="oracle-shard")
        self.remote = (remote.rstrip("/") + "/") if remote else None
        self.upload = upload
        self._fail: dict[str, str] = {}         # rel path -> unresolved push failure
        self.push_log: list[dict] = []
        (self.dir / LOGITS_DIR).mkdir(parents=True, exist_ok=True)
        self.seqs: dict[str, dict] = {}
        mf = self.dir / MANIFEST
        if mf.exists():
            try:
                old = json.loads(mf.read_text(encoding="utf-8"))
            except ValueError:
                old = {}
            same = all(old.get(k) == self.header[k] for k in ("todo_sha", "shard", "n_shards", "plan", "key_params",
                                                               "kind", "format"))
            if same and not provenance_diff(old.get("provenance") or {}, self.header.get("provenance") or {}):
                for s, d in (old.get("sequences") or {}).items():
                    f = self.dir / d["file"]
                    if f.exists() and file_sha256(f) == d["sha256"]:
                        self.seqs[s] = d
        self.repush()
        self._write_manifest(complete=False)

    @property
    def errors(self) -> list[str]:
        return list(self._fail.values())

    def done(self, sha: str) -> bool:
        return sha in self.seqs

    def _push(self, path: Path) -> bool:
        """Upload one file to its mirror URL; True when there is no mirror or the upload succeeded."""
        if not self.remote or self.upload is None:
            return True
        rel = path.relative_to(self.dir).as_posix()
        ok = bool(self.upload(str(path), self.remote + rel))
        self.push_log.append({"file": rel, "ok": ok, "t": time.time()})
        if ok:
            self._fail.pop(rel, None)
        else:
            self._fail[rel] = f"upload {rel} -> {self.remote + rel} failed"
        return ok

    def _pushed_url(self, d: dict) -> str | None:
        return self.remote + d["file"] if self.remote and self.upload is not None else None

    def repush(self) -> list[str]:
        """Re-upload every done file not yet mirrored at this writer's remote; -> the sequences re-pushed."""
        out = []
        if not self.remote or self.upload is None:
            return out
        for s, d in self.seqs.items():
            want = self._pushed_url(d)
            if d.get("pushed") == want:
                continue
            if self._push(self.dir / d["file"]):
                d["pushed"] = want
                out.append(s)
        return out

    def _write_manifest(self, complete: bool) -> None:
        m = dict(self.header, sequences=self.seqs, complete=bool(complete), t=time.time())
        _atomic_json(self.dir / MANIFEST, m)
        self._push(self.dir / MANIFEST)

    def put(self, ids, logits, *, wave: int, source: str) -> dict:
        sha = ids_sha(ids)
        a = np.ascontiguousarray(np.asarray(logits.numpy() if hasattr(logits, "numpy") else logits, np.float32))
        if a.ndim != 2 or a.shape[0] != len(ids):
            raise ValueError(f"shard logits shape {a.shape} for {len(ids)} ids")
        rel = f"{LOGITS_DIR}/{sha}.npy"
        p = self.dir / rel
        tmp = p.with_name(p.name + ".tmp.npy")
        np.save(tmp, a)
        os.replace(tmp, p)
        d = {"len": len(ids), "file": rel, "sha256": file_sha256(p), "shape": list(a.shape), "wave": int(wave),
             "source": source, "t": time.time(), "pushed": None}
        if self._pushed_url(d) and self._push(p):
            d["pushed"] = self._pushed_url(d)
        self.seqs[sha] = d
        self._write_manifest(complete=False)
        return d

    def finish(self) -> None:
        self.repush()
        self._write_manifest(complete=True)


# ------------------------------------------------------------------------------------------------ merge
def fetch_shard(spec: str, local_root: str | os.PathLike, *,
                download: Callable[[str, str], bool] | None = None) -> Path:
    """A shard directory: local -> itself; gs://<prefix> -> copied (manifest, then every listed logits file) into
    <local_root>/<last path component>."""
    if not str(spec).startswith("gs://"):
        return Path(spec)
    if download is None:
        raise ValueError("gs:// shard needs a downloader")
    url = str(spec).rstrip("/") + "/"
    dst = Path(local_root) / url.rstrip("/").rsplit("/", 1)[-1]
    (dst / LOGITS_DIR).mkdir(parents=True, exist_ok=True)
    if not download(url + MANIFEST, str(dst / MANIFEST)):
        raise FileNotFoundError(f"{url + MANIFEST} not downloadable")
    m = json.loads((dst / MANIFEST).read_text(encoding="utf-8"))
    for d in (m.get("sequences") or {}).values():
        f = dst / d["file"]
        if f.exists() and file_sha256(f) == d["sha256"]:
            continue
        if not download(url + d["file"], str(f)):
            raise FileNotFoundError(f"{url + d['file']} not downloadable")
    return dst


def load_shards(dirs: Iterable[str | os.PathLike], *, todo_digest: str, key_params: dict, plan: list[dict] | None,
                partial: bool = False, mmap: bool = True) -> dict:
    """Read and check shard directories (key_params: the todo's; every key param a shard recorded must equal it).
    -> {"table": {ids_sha: f32 logits}, "problems": [...], "shards": [...],
    "missing": [ids_sha...], "provenance": {...}, "n_shards", "waves", "priority"}. Problems (refuse the merge): a
    manifest of another todo / key params / plan / format, provenance that differs between shards, a file whose
    sha256 differs from its manifest, the same sequence with different bytes in two shards, a shard index twice or
    missing (unless partial), a sequence missing (unless partial). mmap (default): the logits stay memory-mapped
    copy-on-write (review 2026-12-03: no second heap copy of several GB; keep the files until the seal is done)."""
    problems: list[str] = []
    table: dict[str, np.ndarray] = {}
    shards: list[dict] = []
    prov0: dict | None = None
    head0: dict | None = None
    seen_idx: dict[int, str] = {}
    for d in dirs:
        d = Path(d)
        mf = d / MANIFEST
        if not mf.exists():
            problems.append(f"{d}: no {MANIFEST}")
            continue
        m = json.loads(mf.read_text(encoding="utf-8"))
        tag = f"shard {m.get('shard')}/{m.get('n_shards')} ({d})"
        if m.get("kind") != "oracle-shard" or m.get("format") != MANIFEST_FORMAT:
            problems.append(f"{tag}: not an oracle shard manifest of format {MANIFEST_FORMAT}")
            continue
        if m.get("todo_sha") != todo_digest:
            problems.append(f"{tag}: todo sha {m.get('todo_sha')} != {todo_digest} (another todo)")
        kp = m.get("key_params") or {}
        if not kp or any(key_params.get(k) != v for k, v in kp.items()):
            problems.append(f"{tag}: key params differ from the todo's")
        if plan is not None and m.get("plan") != plan:
            problems.append(f"{tag}: plan differs from the merge's plan (another --shard n / --waves / --priority "
                            f"or another assign())")
        head = {k: m.get(k) for k in ("n_shards", "waves", "priority", "plan")}
        if head0 is None:
            head0 = head
        elif head != head0:
            problems.append(f"{tag}: n_shards / waves / priority / plan differ from the first shard's")
        if prov0 is None:
            prov0 = m.get("provenance") or {}
        else:
            diff = provenance_diff(prov0, m.get("provenance") or {})
            if diff:
                problems.append(f"{tag}: provenance differs from the first shard's (bits may differ): {diff}")
        idx = m.get("shard")
        if idx in seen_idx:
            problems.append(f"{tag}: shard index {idx} given twice ({seen_idx[idx]})")
        seen_idx[idx] = str(d)
        if not m.get("complete") and not partial:
            problems.append(f"{tag}: not complete (still running, or killed: rerun the same shard command)")
        shards.append({"dir": str(d), "shard": idx, "n_shards": m.get("n_shards"), "complete": bool(m.get("complete")),
                       "n_sequences": len(m.get("sequences") or {}), "host": (m.get("provenance") or {}).get("host")})
        for sha, e in (m.get("sequences") or {}).items():
            f = d / e["file"]
            if not f.exists():
                problems.append(f"{tag}: {e['file']} missing")
                continue
            if file_sha256(f) != e["sha256"]:
                problems.append(f"{tag}: {e['file']} sha256 differs from the manifest (corrupt or edited)")
                continue
            a = np.load(f, allow_pickle=False, mmap_mode="c" if mmap else None)
            if a.dtype != np.float32 or a.ndim != 2 or a.shape[0] != int(e["len"]):
                problems.append(f"{tag}: {e['file']} is {a.dtype} {a.shape}, expected f32 [{e['len']}, V]")
                continue
            if sha in table and not np.array_equal(table[sha].view(np.uint32), a.view(np.uint32)):
                problems.append(f"{tag}: sequence {sha[:12]} differs bitwise from another shard's copy")
                continue
            table[sha] = a
    n = (head0 or {}).get("n_shards")
    if n is not None and not partial:
        miss_idx = sorted(set(range(int(n))) - set(seen_idx))
        if miss_idx:
            problems.append(f"shards {miss_idx} of {n} not given")
    want = [p["ids_sha"] for p in (plan or (head0 or {}).get("plan") or [])]
    missing = [s for s in want if s not in table]
    if missing and not partial:
        problems.append(f"{len(missing)} sequences missing from the shards: {[s[:12] for s in missing]}")
    return {"table": table, "problems": problems, "shards": shards, "missing": missing, "provenance": prov0,
            "n_shards": n, "waves": (head0 or {}).get("waves"), "priority": (head0 or {}).get("priority")}


def tables_bitwise_equal(a: dict, b: dict) -> list[str]:
    """Differences between two {key: f32 array} tables (keys, shapes, bits); [] = bitwise equal."""
    out = []
    for k in sorted(set(a) | set(b), key=str):
        if k not in a or k not in b:
            out.append(f"{str(k)[:24]}: only in {'a' if k in a else 'b'}")
            continue
        x, y = np.asarray(a[k], np.float32), np.asarray(b[k], np.float32)
        if x.shape != y.shape:
            out.append(f"{str(k)[:24]}: shape {x.shape} != {y.shape}")
        elif not np.array_equal(x.view(np.uint32), y.view(np.uint32)):
            out.append(f"{str(k)[:24]}: {int((x.view(np.uint32) != y.view(np.uint32)).sum())} elements differ")
    return out


def entry_dirs_bitwise_equal(a_dir: str | os.PathLike, b_dir: str | os.PathLike,
                             names: Iterable[str] | None = None) -> dict:
    """Oracle cache entries (<key>.npz) of two directories compared array by array (meta excluded) -> {"compared":
    [names], "only_in_a": [...], "diffs": [...]}; diffs == [] and compared != [] = bitwise the same. Used for the
    real-weight cross-check of a sharded run against an existing seal (docs/ORACLE-SHARDING.md)."""
    a_dir, b_dir = Path(a_dir), Path(b_dir)
    names = sorted(names) if names is not None else sorted(p.name for p in a_dir.glob("*.npz"))
    out: dict[str, list] = {"compared": [], "only_in_a": [], "diffs": []}
    for nm in names:
        if not (b_dir / nm).exists():
            out["only_in_a"].append(nm)
            continue
        with np.load(a_dir / nm, allow_pickle=False) as za, np.load(b_dir / nm, allow_pickle=False) as zb:
            ka, kb = sorted(set(za.files) - {"meta"}), sorted(set(zb.files) - {"meta"})
            if ka != kb:
                out["diffs"].append(f"{nm}: arrays {ka} != {kb}")
            for k in sorted(set(ka) & set(kb)):
                x, y = za[k], zb[k]
                if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                    out["diffs"].append(f"{nm}:{k}: {x.dtype}{x.shape} vs {y.dtype}{y.shape}, bytes differ")
        out["compared"].append(nm)
    return out


__all__ = ["entry_dirs_bitwise_equal", "parse_shard", "cost", "assign", "priority_waves", "priority_order",
           "make_plan", "provenance",
           "provenance_diff", "ShardWriter", "fetch_shard", "load_shards", "tables_bitwise_equal", "todo_sha",
           "ids_sha", "MANIFEST"]
