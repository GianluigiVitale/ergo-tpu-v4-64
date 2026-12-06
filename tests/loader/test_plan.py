"""Per-host byte-range plans (group E, DESIGN §7.2): 8 simulated hosts x 4 devices reconstruct every chip block
bit-exactly from ranged reads; merge/split rules; real-model plan summary from the real index [E]."""
from __future__ import annotations

import concurrent.futures as cf
import json
import math

import numpy as np
import pytest

from ergo_tpu.config import Config
from ergo_tpu.loader.convert import select_np
from ergo_tpu.loader.layout import build_layout, expected_tensors
from ergo_tpu.loader.load import _ByteBudget, _copy_overlap, _GroupRead
from ergo_tpu.loader.plan import MAX_READ, MERGE_GAP, Segment, merge_reads, plan_host, plan_sha, plan_summary
from ergo_tpu.loader.safetensors_index import ITEMSIZE, TensorInfo, read_index
from ergo_tpu.loader.source import LocalFileSource
from ergo_tpu.runtime.mesh import device_sort_key
from tests.fixtures.topology import synthetic_coords, synthetic_host
from tests.loader.conftest import make_cfg


def fake_mesh_ids(shape) -> np.ndarray:
    ids = sorted(range(32), key=lambda d: device_sort_key(synthetic_coords(d)))
    return np.array(ids).reshape(shape)


def host_chip_ids(shape, rank) -> dict:
    ids = fake_mesh_ids(shape)
    return {(e, f): int(ids[e, f]) for e in range(shape[0]) for f in range(shape[1])
            if synthetic_host(int(ids[e, f])) == rank}


@pytest.mark.parametrize("mesh_shape", [(8, 4), (4, 8), (32, 1)])
def test_hosts_reconstruct_every_block(tiny_ckpt, mesh_shape):
    d, st = tiny_ckpt
    cfg = make_cfg(mesh_shape)
    src = LocalFileSource(d)
    infos = read_index(src)
    lay = build_layout(cfg)
    seen = set()
    with cf.ThreadPoolExecutor(8) as ex:
        for rank in range(8):
            chips = host_chip_ids(mesh_shape, rank)
            assert len(chips) == 4
            plan = plan_host(cfg, infos, lay, chips, rank=rank, merge_gap=64 << 10, max_read=1 << 20)
            assert all(r.length <= (1 << 20) for r in plan.reads)
            stats = {"read_bytes": 0, "read_s": 0.0}
            for g in lay.groups:
                bufs = _GroupRead(plan, g, src, ex, _ByteBudget(4 << 20), None, stats).result()
                for b in plan.blocks:
                    if b.group != g:
                        continue
                    leaf = lay.by_target[b.target]
                    want = select_np(st[leaf.source], lay.select(leaf, b.chip))
                    assert np.array_equal(bufs[b.parts], want.reshape(-1).view(np.uint8)), (b.target, b.chip)
                    seen.add((b.target, b.chip))
            assert stats["read_bytes"] == plan.total_bytes
    # the 8 host plans together cover every (leaf, chip) exactly
    want = {(lf.target, c) for lf in lay.leaves if lf.source for c in lay.chips()}
    assert seen == want


def test_feature_group_merges_to_whole_rows(tiny_ckpt):
    """(8,4): a host's 4 chips are one feature group -> down_proj K-column segments tile whole expert rows: the
    reads of a down_proj tensor are exactly its contiguous expert-row range (no amplification)."""
    d, _ = tiny_ckpt
    cfg = make_cfg((8, 4))
    infos = read_index(LocalFileSource(d))
    lay = build_layout(cfg)
    for rank in (0, 5):
        plan = plan_host(cfg, infos, lay, host_chip_ids((8, 4), rank), rank=rank, merge_gap=0)
        t = infos["layers.1.feed_forward.down_proj"]
        el, rowb = 32 // 8, t.shape[2]
        e = rank
        lo, hi = t.data_offset + e * el * t.shape[1] * rowb, t.data_offset + (e + 1) * el * t.shape[1] * rowb
        rs = [r for r in plan.reads if r.file == t.file and r.offset < hi and r.offset + r.length > lo]
        assert len(rs) == 1 and rs[0].offset <= lo and rs[0].offset + rs[0].length >= hi
        blocks = [b for b in plan.blocks if b.target == "layers.1.ffn.down.raw_weight"]
        assert len(blocks) == 4 and all(len(b.parts) == 1 and b.parts[0].count == t.shape[1] * el for b in blocks)
        summ = plan_summary(plan)
        assert summ["read_bytes"] <= summ["useful_bytes"]        # merge_gap 0: no gap bytes at all
        assert plan_sha(plan) == plan_sha(plan_host(cfg, infos, lay, host_chip_ids((8, 4), rank), rank=rank,
                                                    merge_gap=0))


def test_merge_rules():
    s = [Segment("a", 0, 100, 0), Segment("a", 100 + MERGE_GAP, 50, 100), Segment("a", 200 + 2 * MERGE_GAP + 1, 10, 150),
         Segment("b", 5, 5, 0)]
    rs = merge_reads(s, 3)
    assert [(r.file, r.offset, r.length, r.group) for r in rs] == [
        ("a", 0, 150 + MERGE_GAP, 3), ("a", 200 + 2 * MERGE_GAP + 1, 10, 3), ("b", 5, 5, 3)]
    big = merge_reads([Segment("a", 0, 2 * MAX_READ + 7, 0)], 0)
    assert [r.length for r in big] == [MAX_READ, MAX_READ, 7] and big[1].offset == MAX_READ
    # strided: envelope when the inner gaps are small, row runs when they are large
    assert [(r.offset, r.length) for r in merge_reads([Segment("a", 10, 4, 0, count=3, stride=16)], 0)] == [(10, 36)]
    far = merge_reads([Segment("a", 0, 4, 0, count=3, stride=MERGE_GAP + 100)], 0)
    assert len(far) == 3 and all(r.length == 4 for r in far)


def test_copy_overlap_partial_rows():
    rng = np.random.default_rng(0)
    data = rng.integers(0, 256, 4000, dtype=np.uint8)
    seg = Segment("a", 37, 11, 5, count=200, stride=19)
    want = np.zeros(5 + 11 * 200, np.uint8)
    for i in range(200):
        want[5 + i * 11:5 + (i + 1) * 11] = data[37 + i * 19:37 + i * 19 + 11]
    for cuts in ([0, 4000], [0, 1000, 1001, 2500, 4000], list(range(0, 4001, 97)) + [4000], [0, 40, 41, 4000]):
        dst = np.zeros_like(want)
        n = 0
        for a, b in zip(cuts, cuts[1:]):
            n += _copy_overlap(a, data[a:b], seg, dst)
        assert n == 11 * 200 and np.array_equal(dst[5:], want[5:])


def synthetic_real_infos(repo_root):
    """TensorInfo for the real checkpoint from the real index names + expected dtypes/shapes, tensors laid out in
    sorted order per shard (exact sizes; offsets approximate real headers, which are not in the repo)."""
    idx = json.loads((repo_root / "tests/fixtures/ergo_index.json").read_text())["weight_map"]
    cfgd = json.loads((repo_root / "fixtures/tokenizer/config.json").read_text())
    cfg = Config.load(cfgd)
    exp = expected_tensors(cfg)
    infos, off = {}, {}
    for name in sorted(idx):
        f = idx[name]
        dt, shp = exp[name]
        o = off.get(f, 8 + 4096)
        nb = math.prod(shp) * ITEMSIZE[dt]
        infos[name] = TensorInfo(name, f, dt, shp, o, nb)
        off[f] = o + nb
    return cfg, infos


def test_real_model_plan_summary(repo_root, capsys):
    cfg, infos = synthetic_real_infos(repo_root)
    lay = build_layout(cfg)
    out = []
    for rank in (0, 7):
        plan = plan_host(cfg, infos, lay, host_chip_ids((8, 4), rank), rank=rank)
        s = plan_summary(plan)
        out.append(s)
        # experts per host: 63 layers x 32 experts x (up 4096 rows x 4096 B + 256 B scale, down 8192 x 2048 + 128)
        exp_bytes = 63 * 32 * (4096 * (4096 + 256) + 8192 * (2048 + 128))
        assert s["expert_bytes"] == exp_bytes
        assert s["amplification"] < 1.35         # column slices (wo, shared_up, dense down) read whole tensors
        assert s["max_read"] <= MAX_READ
        assert len(plan.blocks) < 10000 and s["segments"] < 50000
    with capsys.disabled():
        for s in out:
            print(f"\n[E] real plan rank {s['rank']}: read {s['read_bytes'] / 1e9:.2f} GB "
                  f"(experts {s['expert_bytes'] / 1e9:.2f} GB, non-expert {s['non_expert_bytes'] / 1e9:.2f} GB, "
                  f"amplification {s['amplification']:.3f}), {s['reads']} reads, {s['blocks']} blocks, "
                  f"{s['segments']} segments")
