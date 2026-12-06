"""serve-checksum (ergo_tpu/loader/weight_checksum.py): the post-load on-device weight checksum vs a per-rank golden.

Positive control: write -> match on an identical reload. Negative controls (each must refuse): one flipped bit in a
routed expert AFTER the repack on one chip, a hot-expert replica slot holding another expert, expert_norm on one chip,
attention wqkv, and a pure permutation (two expert slots swapped on one chip), which the plain bitsum of
device_checksums cannot see. CPU, 32 devices, TINY4 on the (8, 4) mesh."""
from __future__ import annotations

import json

import jax
import numpy as np
import pytest

from ergo_tpu import placement as xplace
from ergo_tpu.loader import load as L
from ergo_tpu.loader import weight_checksum as WC
from ergo_tpu.loader.source import LocalFileSource
from ergo_tpu.loader.verify import host_bitsum
from tests.loader.conftest import TINY4, make_cfg, make_mesh


# --------------------------------------------------------------------------------------------- helpers
def replace_leaf(tree, name: str, fn, chip: str = "0,0"):
    """tree with leaf `name` rebuilt so that the shard on mesh position `chip` ("e,f") is fn(host copy)."""
    flat, tdef = jax.tree_util.tree_flatten_with_path(tree)
    out, hit = [], False
    for p, x in flat:
        if jax.tree_util.keystr(p) == name:
            pos = WC._positions(x.sharding.mesh)
            datas = []
            for s in x.addressable_shards:
                d = s.data
                if pos[s.device.id] == chip:
                    d = jax.device_put(fn(np.array(d)), s.device)
                    hit = True
                datas.append(d)
            x = jax.make_array_from_single_device_arrays(x.shape, x.sharding, datas)
        out.append(x)
    assert hit, name
    return jax.tree_util.tree_unflatten(tdef, out)


def flip_bit(h):
    u = h.reshape(-1).view({1: np.uint8, 2: np.uint16, 4: np.uint32}[h.dtype.itemsize])
    u[u.size // 3] ^= 1 << 4
    return h


@pytest.fixture(scope="module")
def placed(tiny_ckpt, tmp_path_factory):
    """TINY4 loaded through load_weights with a v2 placement (permuted slots + hot-expert replicas)."""
    from tests.model.test_expert_placement import perm_slots
    from tests.model.test_expert_replicas import rep_plan, write2
    d, _ = tiny_ckpt
    tmp = tmp_path_factory.mktemp("wc")
    E, rows, epr = 32, 8, 4
    layers = [i for i in range(TINY4["num_hidden_layers"]) if i >= TINY4["num_dense_blocks"]]
    slots = perm_slots(E, rows, layers, seed=41)
    reps = rep_plan(slots, E, rows, 8, seed=42)
    cfg = make_cfg(expert_placement=write2(tmp, "wc", slots, reps, E, epr, (8, 4)))
    mesh = make_mesh((8, 4))
    src = LocalFileSource(d)
    w = L.load_weights(cfg, mesh, src, threads=16)
    assert xplace.get(cfg).replicated_layers()
    return cfg, mesh, src, w, tmp


# --------------------------------------------------------------------------------------------- pure
def test_resolve_defaults_and_fail_closed():
    # default off in EVERY mode, serve included, until the TPU GO rule passes (review finding 2)
    assert WC.resolve("serve", {}, {"root": "/r"}) == {"mode": "off", "golden_dir": "/r/weight_golden"}
    assert WC.resolve("serve", None)["mode"] == "off"
    assert WC.resolve("serve", {"weight_checksum": "auto"})["mode"] == "auto"
    assert WC.resolve("bench", {})["mode"] == "off"
    assert WC.resolve("gate:prefill_prompts", None)["mode"] == "off"
    assert WC.resolve("serve", {"weight_checksum": "off"})["mode"] == "off"
    assert WC.resolve("bench", {"weight_checksum": {"mode": "write", "golden_dir": "/g"}}) == \
        {"mode": "write", "golden_dir": "/g"}
    with pytest.raises(ValueError):
        WC.resolve("serve", {"weight_checksum": "compare"})
    with pytest.raises(ValueError):
        WC.resolve("serve", {"weight_checksum": {"mode": "auto", "dir": "/g"}})


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.int32, "bfloat16"])
def test_device_checksum_equals_host_reference(dtype):
    import ml_dtypes
    from jax.sharding import NamedSharding, PartitionSpec as P
    mesh = make_mesh((8, 4))
    dt = np.dtype(ml_dtypes.bfloat16) if dtype == "bfloat16" else np.dtype(dtype)
    ut = {1: np.uint8, 2: np.uint16, 4: np.uint32}[dt.itemsize]
    a = np.random.default_rng(0).integers(0, np.iinfo(ut).max, size=(8, 16, 96), dtype=ut, endpoint=True).view(dt)
    x = jax.device_put(a, NamedSharding(mesh, P("expert", None, "feature")))
    sums, st = WC.leaf_checksums({"x": x})
    assert st["leaves"] == 1 and len(sums["['x']"]) == 32
    pos = WC._positions(mesh)
    for s in x.addressable_shards:
        assert sums["['x']"][pos[s.device.id]] == list(WC.host_checksum(np.asarray(s.data)))


def test_permutation_is_invisible_to_bitsum_but_caught():
    a = np.random.default_rng(1).integers(0, 1 << 32, size=(4, 64), dtype=np.uint64).astype(np.uint32)
    b = a[[1, 0, 2, 3]].copy()                       # two "expert slabs" swapped
    assert host_bitsum(a) == host_bitsum(b)          # device_checksums / load_check would not see it
    assert WC.host_checksum(a)[0] == WC.host_checksum(b)[0]
    assert WC.host_checksum(a)[1] != WC.host_checksum(b)[1]
    c = a.copy()                                      # a power-of-two-distance slab swap (the linear-weight hole)
    c[[0, 2]] = c[[2, 0]]
    assert WC.host_checksum(a)[1] != WC.host_checksum(c)[1]


def test_compare_reports_leaf_and_chip():
    g = {"a": {"0,0": [1, 2], "0,1": [3, 4]}, "b": {"0,0": [5, 6]}}
    assert WC.compare(g, json.loads(json.dumps(g))) == (0, [])
    n, ex = WC.compare({"a": {"0,0": [1, 2], "0,1": [3, 5]}}, g)
    assert n == 2 and "a chip (0,1)" in ex[0] and "b: missing on device" in ex[1]


# --------------------------------------------------------------------------------------------- review fixes
@pytest.mark.parametrize("n", [512, 7168, 8192, 14336])
def test_negated_f32_leaf_is_caught(n):
    """Finding 1: with s2 = sum u*mix32(i), a change confined to bit 31 only counted the parity of mix32(i), so
    negating a whole f32 leaf of these sizes (8192 = hidden_size: every replicated norm) kept (s1, s2)."""
    a = np.random.default_rng(n).standard_normal(n).astype(np.float32)
    assert WC.host_checksum(a) != WC.host_checksum(-a)


def test_negated_norm_on_device_is_caught():
    from jax.sharding import NamedSharding, PartitionSpec as P
    mesh = make_mesh((8, 4))
    a = np.random.default_rng(3).standard_normal(8192).astype(np.float32)
    sa, _ = WC.leaf_checksums({"norm": jax.device_put(a, NamedSharding(mesh, P()))})
    sb, _ = WC.leaf_checksums({"norm": jax.device_put(-a, NamedSharding(mesh, P()))})
    assert WC.compare(sa, sb)[0] == 32                     # every chip of the replicated leaf differs


def test_sign_and_exponent_flip_pairs_are_caught():
    """Two sign flips (bit 31) or opposite flips of exponent bit 30 in one 4096-element f32 array: v1 missed about
    55 % / 25 % of them; s1 cancels by construction, so s2 alone must catch every one."""
    rng = np.random.default_rng(7)
    misses, tried = {31: 0, 30: 0}, {31: 0, 30: 0}
    for t in range(300):
        a = rng.standard_normal(4096).astype(np.float32)
        u = a.view(np.uint32)
        for bit in (31, 30):
            i, j = rng.choice(4096, 2, replace=False)
            b = u.copy()
            if bit == 30:                                  # one word gains bit 30, the other loses it: s1 unchanged
                has = (u >> 30) & 1
                i, j = rng.choice(np.flatnonzero(has == 0)), rng.choice(np.flatnonzero(has == 1))
                b[i] |= np.uint32(1 << 30)
                b[j] &= ~np.uint32(1 << 30)
            else:
                b[i] ^= np.uint32(1 << 31)
                b[j] ^= np.uint32(1 << 31)
            assert WC.host_checksum(a)[0] == WC.host_checksum(b.view(np.float32))[0]
            tried[bit] += 1
            misses[bit] += WC.host_checksum(a) == WC.host_checksum(b.view(np.float32))
    assert misses == {31: 0, 30: 0} and tried == {31: 300, 30: 300}, tried


def test_element_zero_has_weight_in_s2():
    """v1 mix32(0) == 0: element 0 had zero weight in s2, so a sign flip of element 0 together with one of any element
    j whose mix32(j) is even kept both words. Every j must be caught now."""
    a = np.random.default_rng(11).standard_normal(64).astype(np.float32)
    for j in range(1, 64):
        b = a.copy()
        b[0], b[j] = -b[0], -b[j]
        assert WC.host_checksum(a)[0] == WC.host_checksum(b)[0]
        assert WC.host_checksum(a)[1] != WC.host_checksum(b)[1], j


def test_unusual_leaves_are_checksummed_not_crashed():
    """Finding 2: bool (bitcast TypeError), SingleDeviceSharding (no .mesh), a 3-D mesh (_positions IndexError), an
    8-byte dtype (KeyError) and a host numpy leaf. Device words equal the host reference."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    devs = np.array(jax.devices()[:8])
    m2, m3 = Mesh(devs.reshape(2, 4), ("e", "f")), Mesh(devs.reshape(2, 2, 2), ("a", "b", "c"))
    rng = np.random.default_rng(5)
    tree = {"b": jax.device_put(rng.integers(0, 2, (8, 4)).astype(bool), NamedSharding(m2, P("e"))),
            "s": jax.device_put(rng.standard_normal((8, 4)).astype(np.float32), jax.devices()[3]),
            "m3": jax.device_put(rng.standard_normal((8, 4)).astype(np.float32), NamedSharding(m3, P("a", "b"))),
            "h": rng.standard_normal(16).astype(np.float32)}
    sums, st = WC.leaf_checksums(tree)
    assert st["leaves"] == 4 and sums["['h']"] == {"host": list(WC.host_checksum(tree["h"]))}
    assert set(sums["['s']"]) == {"dev3"} and len(sums["['m3']"]) == 8 and "1,0,1" in sums["['m3']"]
    for k in ("b", "s", "m3"):
        x = tree[k]
        pos = {3: "dev3"} if k == "s" else WC._positions(x.sharding.mesh)
        for s in x.addressable_shards:
            assert sums[f"['{k}']"][pos[s.device.id]] == list(WC.host_checksum(np.asarray(s.data))), k
    with jax.enable_x64(True):
        v = jax.device_put(np.arange(32, dtype=np.int64).reshape(8, 4) << 33, NamedSharding(m2, P("e")))
        s8, _ = WC.leaf_checksums({"x": v})
        for s in v.addressable_shards:
            assert s8["['x']"][WC._positions(m2)[s.device.id]] == list(WC.host_checksum(np.asarray(s.data)))


class _Boom(Exception):
    pass


def test_auto_reports_a_broken_check_as_error_require_and_write_raise(monkeypatch, tmp_path):
    """Finding 2: a failure of the check itself (not a mismatch) must not block READY in auto; it is reported as
    status "error" (the worker alarms). require / write fail closed."""
    def boom(*a, **k):
        raise _Boom("leaf of an unsupported kind")
    monkeypatch.setattr(WC, "leaf_checksums", boom)
    rep = WC.check_weights({}, None, None, None, rank=0, mode="auto", golden_dir=tmp_path)
    assert rep["status"] == "error" and "_Boom: leaf of an unsupported kind" in rep["error"]
    for mode in ("require", "write"):
        with pytest.raises(_Boom):
            WC.check_weights({}, None, None, None, rank=0, mode=mode, golden_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_admission_refuses_an_oversized_checksum_program(monkeypatch, tmp_path):
    """Finding 3: every checksum program is compiled and its temp checked against CHECKSUM_TEMP_LIMIT before it is
    dispatched; in auto the refusal is a status "error", in require it propagates."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    mesh = make_mesh((8, 4))
    x = jax.device_put(np.ones((8, 32, 96), np.uint8), NamedSharding(mesh, P("expert", None, "feature")))
    monkeypatch.setattr(WC, "_PROGS", {})
    _, st = WC.leaf_checksums({"x": x})
    assert st["max_temp_bytes"] is not None and st["max_temp_bytes"] <= WC.CHECKSUM_TEMP_LIMIT
    monkeypatch.setattr(WC, "_PROGS", {})
    monkeypatch.setattr(WC, "CHECKSUM_TEMP_LIMIT", -1)
    with pytest.raises(WC.ChecksumAdmissionError, match="admission limit"):
        WC.leaf_checksums({"x": x})
    rep = WC.check_weights({"x": x}, None, None, None, rank=0, mode="auto", golden_dir=tmp_path)
    assert rep["status"] == "error" and "ChecksumAdmissionError" in rep["error"]
    with pytest.raises(WC.ChecksumAdmissionError):
        WC.check_weights({"x": x}, None, None, None, rank=0, mode="require", golden_dir=tmp_path)


def test_checksum_program_does_not_flatten_the_shard():
    """Finding 3: no reshape of the (tiled) shard inside the program: the position comes from an N-D iota."""
    import re
    import jax.numpy as jnp
    x = jnp.ones((4, 32, 96), jnp.bfloat16)
    txt = jax.jit(WC._device_checksum).lower(x).as_text()
    big = [m for m in re.findall(r"stablehlo\.reshape[^\n]*?\(tensor<([0-9x]+)x", txt)
           if int(np.prod([int(d) for d in m.split("x")])) > 2]
    assert not big, big
    assert list(np.asarray(jax.jit(WC._device_checksum)(x))) == list(WC.host_checksum(np.asarray(x)))


# --------------------------------------------------------------------------------------------- TINY load path
def test_write_then_match_then_mutants_refuse(placed):
    cfg, mesh, src, w, tmp = placed
    gd = tmp / "golden"
    with pytest.raises(WC.WeightChecksumError, match="no golden"):
        WC.check_weights(w, cfg, mesh, src, rank=0, mode="require", golden_dir=gd)
    rep = WC.check_weights(w, cfg, mesh, src, rank=0, mode="auto", golden_dir=gd)
    assert rep["status"] == "no_golden" and not gd.exists()          # auto never writes
    rep = WC.check_weights(w, cfg, mesh, src, rank=0, mode="write", golden_dir=gd, meta={"verify": "standard"})
    assert rep["status"] == "written" and rep["leaves"] == len(jax.tree_util.tree_leaves(w))
    g = json.loads((gd / f"{rep['key_sha']}.rank0.json").read_text(encoding="utf-8"))
    assert g["key"]["placement"]["sha256"] == xplace.get(cfg).sha256 and g["key"]["mesh"]["rank"] == 0
    assert len(g["key"]["mesh"]["chips"]) == 32
    names = set(g["sums"])
    for want in (".layers[1].ffn.up.data", ".layers[1].ffn.down.scale", ".layers[1].ffn.expert_norm",
                 ".layers[0].attn.wqkv", ".layers[0].ffn.up", ".embed", ".lm_head"):
        assert want in names, (want, sorted(names)[:8])
    # positive control: an identical reload matches (a fresh load_weights, not the same arrays)
    w2 = L.load_weights(cfg, mesh, src, threads=16)
    for mode in ("auto", "require", "write"):
        assert WC.check_weights(w2, cfg, mesh, src, rank=0, mode=mode, golden_dir=gd)["status"] == "match"

    pl = xplace.get(cfg)
    g_rep = pl.replicated_layers()[0]
    e0, slots, _ = pl.copies(g_rep)[0]
    spr = pl.slots_per_row(g_rep)
    rep_slot = slots[1] % spr                     # local slot index of the first copy on its row's chips
    row = slots[1] // spr                          # expert row = mesh e; every f of that row holds a column block

    def replica_holds_other(h):
        h[rep_slot] = h[(rep_slot + 1) % h.shape[0]]
        return h

    def swap_slots(h):
        h[[0, 1]] = h[[1, 0]]
        return h

    def norm_on_one_chip(h):
        h[0, 0] = np.float32(h[0, 0] * np.float32(1.0000001) + np.float32(1e-6))
        return h

    mutants = {
        "routed expert bit flip after repack": (".layers[2].ffn.up.data", flip_bit, "1,2"),
        "hot-expert replica slot holds another expert": (f".layers[{g_rep}].ffn.down.data", replica_holds_other,
                                                         f"{row},3"),
        "two expert slots swapped on one chip": (".layers[1].ffn.up.scale", swap_slots, "7,1"),
        "expert_norm on one chip": (".layers[3].ffn.expert_norm", norm_on_one_chip, "5,0"),
        "attention wqkv bit flip": (".layers[0].attn.wqkv", flip_bit, "0,0"),
        "dense ffn bit flip": (".layers[0].ffn.up", flip_bit, "2,2"),
    }
    for what, (name, fn, chip) in mutants.items():
        bad = replace_leaf(w2, name, fn, chip)
        for mode in ("auto", "require", "write"):
            with pytest.raises(WC.WeightChecksumError, match="differ from the golden"):
                WC.check_weights(bad, cfg, mesh, src, rank=0, mode=mode, golden_dir=gd)
    assert len(list(gd.glob("*.json"))) == 1                   # write never replaced the good golden


def test_swap_mutant_keeps_the_bitsum(placed):
    """The permutation mutant is a real blind spot of device_checksums (s1 / chip_bitsums equal), caught by s2."""
    cfg, mesh, src, w, tmp = placed
    name = ".layers[1].ffn.up.scale"
    bad = replace_leaf(w, name, lambda h: h[[1, 0] + list(range(2, h.shape[0]))].copy(), "7,1")
    a, _ = WC.leaf_checksums(w)
    b, _ = WC.leaf_checksums(bad)
    diff = {c for c in a[name] if a[name][c] != b[name][c]}
    assert len(diff) == 1
    c = diff.pop()
    assert a[name][c][0] == b[name][c][0] and a[name][c][1] != b[name][c][1]


def test_key_changes_with_placement_mesh_ckpt_and_draft(placed, tiny_ckpt, tmp_path):
    cfg, mesh, src, w, _ = placed
    k0 = WC.golden_key(cfg, mesh, src, w, rank=0)
    assert WC.golden_key(cfg, mesh, src, w, rank=1) != k0
    assert WC.golden_key(cfg, mesh, src, w, rank=0, ckpt_sha="abc") != k0
    assert WC.golden_key(cfg, mesh, src, w, rank=0, draft={"revision": "r", "sha256": "s"}) != k0
    assert WC.golden_key(make_cfg(), mesh, src, w, rank=0)["placement"] is None
    d, _ = tiny_ckpt
    ident = WC.ckpt_identity(src)
    assert ident["index_sha"] and all(v[0] > 0 for v in ident["files"].values())
    # a checkpoint with one more byte in a shard file is a different checkpoint (size is part of the key)
    import shutil
    d2 = tmp_path / "ck2"
    shutil.copytree(d, d2)
    f = sorted(ident["files"])[0]
    with open(d2 / f, "ab") as fh:
        fh.write(b"\0")
    assert WC.ckpt_identity(LocalFileSource(d2)) != ident


def test_edited_golden_is_refused(placed):
    cfg, mesh, src, w, tmp = placed
    gd = tmp / "golden_edit"
    rep = WC.check_weights(w, cfg, mesh, src, rank=0, mode="write", golden_dir=gd)
    p = gd / f"{rep['key_sha']}.rank0.json"
    g = json.loads(p.read_text(encoding="utf-8"))
    leaf = ".layers[1].ffn.expert_norm"
    chip = sorted(g["sums"][leaf])[0]
    g["sums"][leaf][chip][1] ^= 1
    p.write_text(json.dumps(g), encoding="utf-8")
    with pytest.raises(WC.WeightChecksumError, match=r"expert_norm chip"):
        WC.check_weights(w, cfg, mesh, src, rank=0, mode="auto", golden_dir=gd)
    g["key"]["mesh"]["rank"] = 5
    p.write_text(json.dumps(g), encoding="utf-8")
    with pytest.raises(WC.WeightChecksumError, match="golden key differs"):
        WC.check_weights(w, cfg, mesh, src, rank=0, mode="auto", golden_dir=gd)
