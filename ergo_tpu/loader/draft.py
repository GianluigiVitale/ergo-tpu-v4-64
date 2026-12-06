"""Load the DSpark draft `Amazon-FMR/Ergo-dspark` sharded on the mesh (SPEC-DECODE §1 "Staging", §9 S2).

The draft is a second, single-file checkpoint (`model.safetensors` + `config.json` + `SHA256SUMS`, staged under
gs://YOUR_BUCKET/models/Ergo-dspark/, allowlisted in loader.source). Same pipeline as the target loader,
reusing its code: header (2 ranged reads, `read_single`) -> exact header check (62 tensors) -> per-host plan of this
host's chip blocks (`plan_draft_host`, `layout.DraftLayout`) -> ranged reads -> finite checks / crc32 manifest ->
device_put per local device -> post-load per-chip device checksums -> `DraftWeights`.

Integrity (DR#2, fail closed): `expect_sha256` pins the `model.safetensors` line of the staged SHA256SUMS (the
launcher passes DRAFT_SHA256 for the real draft); `verify="full"` additionally hashes the whole file through the
source (one full read per host) and compares it with SHA256SUMS. The report records revision, SHA256SUMS, plan sha.
"""
from __future__ import annotations

import collections
import concurrent.futures as cf
import hashlib
import time
from pathlib import Path
from typing import Any, Callable

from ergo_tpu.config import Config
from ergo_tpu.loader import verify as vf
from ergo_tpu.loader.layout import GLOBAL_GROUP, DraftLayout
from ergo_tpu.loader.load import (LoadError, VerifyLevel, _check_mesh, _ByteBudget, _GroupRead, assemble_group,
                                  host_group_arrays, state_group_arrays)
from ergo_tpu.loader.plan import host_chips, plan_draft_host, plan_sha, plan_summary
from ergo_tpu.loader.safetensors_index import read_single

DRAFT_FILE = "model.safetensors"
SUMS_FILE = "SHA256SUMS"
DRAFT_REVISION = "dd6ea892381880c614a3b6167efb37ebd6dc781f"          # docs/reference/DSPARK-FACTS.md §1, HF tree API
DRAFT_SHA256 = "810d1b73e35a941ed39f85b8531ece1ba4e3dc279b6c1328a52e760e87efae84"   # LFS oid of model.safetensors


def check_draft_header(cfg: Config, infos) -> None:
    """Exactly the expected draft tensors with exact dtype/shape (incl. the confidence head, not loaded)."""
    from ergo_tpu.loader.layout import draft_expected_tensors
    exp = draft_expected_tensors(cfg)
    errs = []
    for name, (dt, shp) in exp.items():
        t = infos.get(name)
        if t is None:
            errs.append(f"missing {name}")
        elif t.dtype != dt or tuple(t.shape) != tuple(shp):
            errs.append(f"{name}: {t.dtype}{list(t.shape)} != expected {dt}{list(shp)}")
    extra = sorted(set(infos) - set(exp))
    if extra:
        errs.append(f"{len(extra)} unexpected tensors, e.g. {extra[:3]}")
    if errs:
        raise vf.VerifyError(f"draft checkpoint header mismatch ({len(errs)}): " + "; ".join(errs[:8]))


def read_sums(source) -> dict[str, str] | None:
    """{file: sha256} from the staged SHA256SUMS (`<hex>  <name>` / `<hex> *<name>` lines); None if absent."""
    try:
        n = source.size(SUMS_FILE)
    except (OSError, ValueError):
        return None
    out = {}
    for line in source.read(SUMS_FILE, 0, n).decode("utf-8").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and len(parts[0]) == 64:
            out[parts[1].lstrip("*")] = parts[0].lower()
    return out


def _check_sums(source, sums: dict | None, expect_sha256: str | None, verify: VerifyLevel, threads: int) -> str | None:
    have = (sums or {}).get(DRAFT_FILE)
    if expect_sha256 is not None and have != expect_sha256.lower():
        raise LoadError(f"draft {SUMS_FILE}: {DRAFT_FILE} sha {have} != pinned {expect_sha256} (DR#2)")
    if verify == "full":
        if have is None:
            raise LoadError(f"verify=full needs {SUMS_FILE} with a {DRAFT_FILE} line")
        size, step = source.size(DRAFT_FILE), 64 << 20
        offs = list(range(0, size, step))
        h = hashlib.sha256()
        with cf.ThreadPoolExecutor(max(1, min(threads, 8))) as ex:          # ordered: map keeps the offsets order
            for data in ex.map(lambda o: source.read(DRAFT_FILE, o, min(step, size - o)), offs):
                h.update(data)
        if h.hexdigest() != have:
            raise LoadError(f"draft {DRAFT_FILE}: content sha {h.hexdigest()} != {SUMS_FILE} {have}")
    return have


def build_draft_weights(cfg: Config, arrs: dict[str, Any]):
    from ergo_tpu.model import draft_weights as DW
    layers = tuple(DW.DraftLayerWeights(**{n: arrs[f"draft.layers.{i}.{n}"] for n in DW.LAYER_LEAVES})
                   for i in range(cfg.draft.num_hidden_layers))
    return DW.DraftWeights(layers=layers, **{n: arrs["draft." + n] for n in DW.GLOBAL_LEAVES})


def load_draft_weights(cfg: Config, mesh, source, *, verify: VerifyLevel = "standard", threads: int = 16,
                       max_inflight_bytes: int = 2 << 30, expect_sha256: str | None = None,
                       manifest_dir: Path | None = None, report: dict | None = None,
                       host_of: Callable | None = None, rank: int | None = None):
    """-> DraftWeights placed per model.draft_weights.draft_weight_specs(cfg); reads only this process's chip blocks.
    `host_of` / `rank`: tests simulate one host of 8 (as in load_weights)."""
    import jax
    t0 = time.perf_counter()
    _check_mesh(cfg, mesh)
    if cfg.draft is None:
        raise LoadError("cfg.draft is None (Config.load(..., draft_hf_config=...))")
    infos = read_single(source, DRAFT_FILE)
    if verify != "none":
        check_draft_header(cfg, infos)
    sums = read_sums(source)
    sha = _check_sums(source, sums, expect_sha256, verify, threads)
    layout = DraftLayout(cfg)
    r = jax.process_index() if rank is None else int(rank)
    chips = host_chips(mesh) if host_of is None else host_chips(mesh, host_of=host_of, rank=r)
    plan = plan_draft_host(cfg, infos, chips, rank=r)
    stats = collections.Counter()
    manifest: list | None = [] if manifest_dir is not None else None
    budget = _ByteBudget(max_inflight_bytes)
    arrs: dict[str, Any] = {}
    with cf.ThreadPoolExecutor(max(1, threads), thread_name_prefix="ergo-draft-read") as ex:
        reads = {g: _GroupRead(plan, g, source, ex, budget, None, stats) for g in layout.groups}
        for g in layout.groups:
            bufs = reads.pop(g).result()
            host = host_group_arrays(layout, plan, g, bufs, verify=verify, manifest=manifest)
            arrs.update(assemble_group(cfg, mesh, layout, g, host, check=verify != "none", stats=stats))
            del host, bufs
    w = build_draft_weights(cfg, arrs)
    jax.block_until_ready(w)
    if manifest is not None:
        vf.write_manifest(Path(manifest_dir) / f"load_manifest_draft.rank{r}.json", manifest)
    if report is not None:
        summ = plan_summary(plan)
        summ.pop("per_file", None)
        report.update({"rank": r, "wall_s": time.perf_counter() - t0, "read_bytes": int(stats["read_bytes"]),
                       "device_checks": int(stats["device_checks"]), "plan": summ, "plan_sha": plan_sha(plan),
                       "sha256": sha, "sums": sums, "pinned_sha256": expect_sha256, "verify": verify,
                       "groups": [GLOBAL_GROUP] + list(range(cfg.draft.num_hidden_layers)), "label": "M"})
    return w


def draft_from_state_dict(cfg: Config, mesh, state: dict, *, check: bool = False):
    """Tests: the same select / assemble code from an in-memory {name: np.ndarray} dict."""
    import jax
    _check_mesh(cfg, mesh)
    layout = DraftLayout(cfg)
    chips = sorted(host_chips(mesh, host_of=lambda d: d.process_index, rank=jax.process_index()))
    stats = collections.Counter()
    arrs: dict[str, Any] = {}
    for g in layout.groups:
        arrs.update(assemble_group(cfg, mesh, layout, g, state_group_arrays(layout, g, state, chips), check=check,
                                   stats=stats))
    return build_draft_weights(cfg, arrs)


__all__ = ["DRAFT_FILE", "DRAFT_REVISION", "DRAFT_SHA256", "check_draft_header", "read_sums", "load_draft_weights",
           "draft_from_state_dict", "build_draft_weights"]
