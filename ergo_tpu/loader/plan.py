"""Per-host byte-range plan with merging (group E, DESIGN §7.2).

A host plans only the chip blocks of its local devices. A block is a list of `Segment`s: contiguous row runs of the
source tensor are one segment; a column slice is one *strided* segment (`count` rows of `length` bytes, `stride`
apart), which keeps the real-model plan small (one segment per down_proj chip block instead of 262,144). Reads are
the union of the segments per (layer group, file), merged when the gap is <= `merge_gap` (4 MiB) and split at
`max_read` (64 MiB). With the BRIEF mesh the 4 chips of a host are one feature group, so the down_proj K-column
segments of the 4 chips tile whole rows and merge into contiguous whole-expert reads (no read amplification).
"""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import math
from typing import Any, Iterable, Mapping

from ergo_tpu.loader.layout import GLOBAL_GROUP, Layout
from ergo_tpu.loader.safetensors_index import ITEMSIZE, TensorInfo

MERGE_GAP = 4 << 20
MAX_READ = 64 << 20


@dataclasses.dataclass(frozen=True)
class Segment:
    file: str
    offset: int
    length: int
    dst_offset: int       # bytes into the block buffer
    count: int = 1        # strided segment: `count` runs of `length` bytes at offset + i*stride -> dst + i*length
    stride: int = 0

    @property
    def nbytes(self) -> int:
        return self.length * self.count

    @property
    def end(self) -> int:     # end of the envelope
        return self.offset + (self.count - 1) * self.stride + self.length


@dataclasses.dataclass(frozen=True)
class ChipBlock:
    target: str
    chip: tuple[int, int]
    device_id: int
    parts: tuple[Segment, ...]
    nbytes: int = 0       # dense block size (pre-transform)
    group: int = GLOBAL_GROUP


@dataclasses.dataclass(frozen=True)
class Read:
    file: str
    offset: int
    length: int           # merged, <= 64 MiB
    group: int = GLOBAL_GROUP


@dataclasses.dataclass(frozen=True)
class HostPlan:
    rank: int
    blocks: tuple[ChipBlock, ...]
    reads: tuple[Read, ...]
    total_bytes: int      # bytes read by this host (sum of reads)


def host_chips(mesh, host_of=None, rank: int | None = None) -> dict[tuple[int, int], Any]:
    """{(e, f): device} of the mesh positions owned by one host. Default: devices of this process
    (`jax.process_index()`); tests pass `host_of(device) -> host` and `rank` to simulate 8 hosts on one process."""
    import jax
    if host_of is None:
        host_of = lambda d: d.process_index   # noqa: E731
        rank = jax.process_index() if rank is None else rank
    devs = mesh.devices
    out = {}
    for e in range(devs.shape[0]):
        for f in range(devs.shape[1]):
            d = devs[e, f]
            if rank is None or host_of(d) == rank:
                out[(e, f)] = d
    return out


def _segments(info: TensorInfo, sel, itemsize: int) -> tuple[Segment, ...]:
    shp = info.shape
    last = shp[-1] if shp else 1
    rowb = last * itemsize
    c0, c1 = sel.col0 * itemsize, sel.col1 * itemsize
    w = c1 - c0
    segs, dst = [], 0
    full = c0 == 0 and c1 == rowb
    for r0, r1 in sel.rows:
        n = r1 - r0
        if n <= 0:
            continue
        if full:
            segs.append(Segment(info.file, info.data_offset + r0 * rowb, n * rowb, dst))
            dst += n * rowb
        elif n == 1:
            segs.append(Segment(info.file, info.data_offset + r0 * rowb + c0, w, dst))
            dst += w
        else:
            segs.append(Segment(info.file, info.data_offset + r0 * rowb + c0, w, dst, n, rowb))
            dst += n * w
    # merge adjacent contiguous segments (e.g. consecutive expert row ranges)
    merged: list[Segment] = []
    for s in segs:
        p = merged[-1] if merged else None
        if (p is not None and p.count == 1 and s.count == 1 and p.offset + p.length == s.offset
                and p.dst_offset + p.length == s.dst_offset):
            merged[-1] = Segment(p.file, p.offset, p.length + s.length, p.dst_offset)
        else:
            merged.append(s)
    return tuple(merged)


def _intervals(seg: Segment, merge_gap: int) -> list[tuple[int, int]]:
    if seg.count == 1:
        return [(seg.offset, seg.offset + seg.length)]
    if seg.stride - seg.length <= merge_gap:
        return [(seg.offset, seg.end)]          # envelope; internal gaps are below the merge gap
    return [(seg.offset + i * seg.stride, seg.offset + i * seg.stride + seg.length) for i in range(seg.count)]


def merge_reads(segs: Iterable[Segment], group: int, *, merge_gap: int = MERGE_GAP,
                max_read: int = MAX_READ) -> list[Read]:
    by_file: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
    for s in segs:
        by_file[s.file].extend(_intervals(s, merge_gap))
    reads: list[Read] = []
    for f in sorted(by_file):
        iv = sorted(by_file[f])
        cur0, cur1 = iv[0]
        spans = []
        for a, b in iv[1:]:
            if a - cur1 <= merge_gap:
                cur1 = max(cur1, b)
            else:
                spans.append((cur0, cur1))
                cur0, cur1 = a, b
        spans.append((cur0, cur1))
        for a, b in spans:
            o = a
            while o < b:
                n = min(max_read, b - o)
                reads.append(Read(f, o, n, group))
                o += n
    return reads


def plan_host(cfg, infos: Mapping[str, TensorInfo], layout: Layout, mesh_devices_of_host, *, rank: int = 0,
              merge_gap: int = MERGE_GAP, max_read: int = MAX_READ) -> HostPlan:
    """mesh_devices_of_host: {(e, f): device or device_id} of this host's chips (see `host_chips`)."""
    chips = dict(mesh_devices_of_host)
    blocks: list[ChipBlock] = []
    for leaf in layout.leaves:
        if leaf.source is None:
            continue
        info = infos[leaf.source]
        if info.dtype != leaf.src_dtype or tuple(info.shape) != tuple(leaf.src_shape):
            raise ValueError(f"{leaf.source}: checkpoint {info.dtype}{list(info.shape)} != expected "
                             f"{leaf.src_dtype}{list(leaf.src_shape)}")
        isz = ITEMSIZE[info.dtype]
        for chip in sorted(chips):
            sel = layout.select(leaf, chip)
            parts = _segments(info, sel, isz)
            dev = chips[chip]
            did = dev if isinstance(dev, int) else int(dev.id)
            blocks.append(ChipBlock(leaf.target, chip, did, parts, math.prod(sel.shape) * isz, leaf.group))
    by_group: dict[int, list[Segment]] = collections.defaultdict(list)
    for b in blocks:
        by_group[b.group].extend(b.parts)
    reads: list[Read] = []
    for g in sorted(by_group):
        reads.extend(merge_reads(by_group[g], g, merge_gap=merge_gap, max_read=max_read))
    return HostPlan(rank, tuple(blocks), tuple(reads), sum(r.length for r in reads))


def plan_draft_host(cfg, infos: Mapping[str, TensorInfo], mesh_devices_of_host, *, rank: int = 0,
                    merge_gap: int = MERGE_GAP, max_read: int = MAX_READ) -> HostPlan:
    """SPEC-DECODE §1: the plan of the second, single-file checkpoint (the DSpark draft) for this host's chips, with the
    draft table (`layout.DraftLayout`); same segments / merge / split rules as the target plan."""
    from ergo_tpu.loader.layout import DraftLayout
    return plan_host(cfg, infos, DraftLayout(cfg), mesh_devices_of_host, rank=rank, merge_gap=merge_gap,
                     max_read=max_read)


def plan_sha(plan: HostPlan) -> str:
    h = hashlib.sha256()
    for b in plan.blocks:
        h.update(json.dumps([b.target, list(b.chip), [dataclasses.astuple(s) for s in b.parts]]).encode())
    return h.hexdigest()[:16]


def unique_parts(plan: HostPlan, group: int | None = None) -> dict[tuple[Segment, ...], ChipBlock]:
    """First block per distinct `parts` (replicated leaves are read and held once per host)."""
    out: dict[tuple[Segment, ...], ChipBlock] = {}
    for b in plan.blocks:
        if group is None or b.group == group:
            out.setdefault(b.parts, b)
    return out


def plan_summary(plan: HostPlan) -> dict:
    """Bytes per file / target kind, read count, useful vs read bytes (amplification)."""
    per_file: dict[str, int] = collections.Counter()
    for r in plan.reads:
        per_file[r.file] += r.length
    per_target: dict[str, int] = collections.Counter()
    for b in unique_parts(plan).values():
        key = b.target.split(".", 2)[-1] if b.target.startswith("layers.") else b.target
        per_target[key] += b.nbytes
    # distinct block bytes (blocks of different chips may overlap in the file, e.g. the shared kv rows of wqkv,
    # so read_bytes can be slightly below this with merge_gap 0)
    useful = sum(b.nbytes for b in unique_parts(plan).values())
    device_bytes = sum(b.nbytes for b in plan.blocks)
    expert = sum(v for k, v in per_target.items() if ".raw_" in k)
    return {
        "rank": plan.rank,
        "blocks": len(plan.blocks),
        "segments": sum(len(b.parts) for b in plan.blocks),
        "reads": len(plan.reads),
        "read_bytes": plan.total_bytes,
        "useful_bytes": useful,
        "device_bytes": device_bytes,
        "amplification": plan.total_bytes / useful if useful else 0.0,
        "expert_bytes": expert,
        "non_expert_bytes": useful - expert,
        "max_read": max((r.length for r in plan.reads), default=0),
        "files": len(per_file),
        "per_file": dict(sorted(per_file.items())),
        "per_target": dict(sorted(per_target.items())),
    }


__all__ = ["Segment", "ChipBlock", "Read", "HostPlan", "plan_host", "plan_draft_host", "plan_summary", "plan_sha", "host_chips",
           "merge_reads", "unique_parts", "MERGE_GAP", "MAX_READ"]
