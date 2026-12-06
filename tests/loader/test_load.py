"""load_weights on 32 CPU devices (group E, DESIGN §7.3): == load_from_state_dict leaf by leaf; placement values
vs the §3.2 rules; 8 simulated hosts; fake GCS; shared-expert orientation; num_layers_override; verify="full"."""
from __future__ import annotations

import concurrent.futures as cf
import time

import jax
import numpy as np
import pytest

from ergo_tpu import numerics
from ergo_tpu.kernels.mxfp4 import format as mxf
from ergo_tpu.loader import load as L
from ergo_tpu.loader.layout import build_layout
from ergo_tpu.loader.plan import host_chips, plan_host
from ergo_tpu.loader.safetensors_index import read_index
from ergo_tpu.loader.source import ALLOWED_GCS_PREFIX, GcsSource, LocalFileSource
from tests.loader.conftest import make_cfg, make_mesh, sim_host
from tests.loader.fake_gcs import FakeClient, FakeStore


def flat(tree):
    return {jax.tree_util.keystr(p): v for p, v in jax.tree_util.tree_flatten_with_path(tree)[0]}


def assert_same(a, b):
    fa, fb = flat(a), flat(b)
    assert fa.keys() == fb.keys()
    for k in fa:
        x, y = fa[k], fb[k]
        assert x.shape == y.shape and x.dtype == y.dtype, k
        assert x.sharding.is_equivalent_to(y.sharding, x.ndim), k
        assert np.array_equal(np.asarray(x).view(np.uint8), np.asarray(y).view(np.uint8)), k


def check_specs(cfg, w):
    from ergo_tpu.model import weights as W
    try:
        specs, shapes = flat(W.weight_specs(cfg)), flat(W.weight_shapes(cfg))
    except NotImplementedError:
        return
    fw = flat(w)
    assert fw.keys() == specs.keys()
    for k, v in fw.items():
        assert v.sharding.spec == specs[k], (k, v.sharding.spec, specs[k])
        assert v.shape == shapes[k].shape and v.dtype == shapes[k].dtype, k


@pytest.fixture(scope="module")
def loaded84(tiny_ckpt):
    d, state = tiny_ckpt
    cfg = make_cfg((8, 4))
    mesh = make_mesh((8, 4))
    rep = {}
    t0 = time.perf_counter()
    w = L.load_weights(cfg, mesh, LocalFileSource(d), report=rep, threads=32)
    dt = time.perf_counter() - t0
    return cfg, mesh, w, rep, dt


@pytest.fixture(scope="module")
def ref84(tiny_ckpt):
    _, state = tiny_ckpt
    cfg = make_cfg((8, 4))
    return L.load_from_state_dict(cfg, make_mesh((8, 4)), state)


def test_load_equals_state_dict(loaded84, ref84):
    cfg, mesh, w, rep, dt = loaded84
    assert_same(w, ref84)
    check_specs(cfg, w)
    assert len(w.layers) == 4
    assert dt < 30, f"TINY load took {dt:.1f} s"
    assert rep["read_bytes"] > 0 and rep["device_checks"] > 0 and rep["gb_per_s"] > 0
    assert set(rep["chips"]) == {(e, f) for e in range(8) for f in range(4)}
    print(f"\n[M, CPU] TINY4 load: {dt:.2f} s, {rep['read_bytes'] / 1e6:.1f} MB, repack temp "
          f"{rep['repack_temp_bytes']}")


def test_placement_values(loaded84, tiny_ckpt):
    """Device chip blocks vs the §3.2 rules written out with numpy (independent of Layout.select)."""
    cfg, mesh, w, _, _ = loaded84
    _, st = tiny_ckpt
    m = cfg.model
    H, D, Hq, Hkv, E, I = (m.hidden_size, m.head_dim, m.num_attention_heads, m.num_key_value_heads, m.num_experts,
                           m.moe_intermediate_size)
    C, me, mf = cfg.chips, cfg.me, cfg.mf
    G, el, i_f, V = Hq // C, E // me, I // mf, m.vocab_size
    np.testing.assert_array_equal(np.asarray(w.embed).reshape(V, H), st["tok_embeddings.weight"])
    assert np.asarray(w.lm_head).dtype == st["output.weight"].dtype
    np.testing.assert_array_equal(np.asarray(w.lm_head).reshape(V, H).view(np.uint16),
                                  st["output.weight"].view(np.uint16))
    cos, sin = numerics.rope_table(cfg.runtime.max_seq, D, m.rope_theta)
    np.testing.assert_array_equal(np.asarray(w.rope_cos), cos)
    np.testing.assert_array_equal(np.asarray(w.rope_sin), sin)
    for x in (0, 1, 3):
        lw, p = w.layers[x], f"layers.{x}."
        qkv = st[p + "attention.wqkv.weight"]
        wq = np.asarray(lw.attn.wqkv)
        wo = np.asarray(lw.attn.wo)
        for c in (0, 5, 31):
            kv = (c * G) // (Hq // Hkv)
            want = np.concatenate([qkv[c * G * D:(c + 1) * G * D], qkv[Hq * D + kv * D:Hq * D + (kv + 1) * D],
                                   qkv[Hq * D + Hkv * D + kv * D:Hq * D + Hkv * D + (kv + 1) * D]])
            assert np.array_equal(wq[c].view(np.uint16), want.view(np.uint16))
            assert np.array_equal(wo[c].view(np.uint16),
                                  st[p + "attention.wo.weight"][:, c * G * D:(c + 1) * G * D].view(np.uint16))
        bc, rc = numerics.residual_coefs(st[p + "post_ffn_residual.scale"])
        np.testing.assert_array_equal(np.asarray(lw.norms.ffn_bc), bc)
        np.testing.assert_array_equal(np.asarray(lw.norms.ffn_rc), rc)
        if x == 0:
            np.testing.assert_array_equal(np.asarray(lw.ffn.down).transpose(1, 0, 2).reshape(H, -1).view(np.uint16),
                                          st[p + "feed_forward.down.weight"].view(np.uint16))
            continue
        f_ = p + "feed_forward."
        up_w, up_s = st[f_ + "up_proj"], st[f_ + "up_proj_scale"]
        dn_w, dn_s = st[f_ + "down_proj"], st[f_ + "down_proj_scale"]
        ud, us = np.asarray(lw.ffn.up.data), np.asarray(lw.ffn.up.scale)
        dd, ds = np.asarray(lw.ffn.down.data), np.asarray(lw.ffn.down.scale)
        assert (lw.ffn.up.k, lw.ffn.up.n, lw.ffn.up.tk) == (H, I, cfg.tk_up)
        assert (lw.ffn.down.k, lw.ffn.down.n, lw.ffn.down.tk) == (I, H, cfg.tk_down)
        for e, f in ((0, 0), (3, 2), (7, 3)):
            ex = slice(e * el, (e + 1) * el)
            d_np, s_np = mxf.repack_np(up_w[ex, f * i_f:(f + 1) * i_f], up_s[ex, f * i_f:(f + 1) * i_f], tk=cfg.tk_up)
            np.testing.assert_array_equal(ud[ex, :, f * i_f:(f + 1) * i_f], d_np)
            np.testing.assert_array_equal(us[ex, ..., f * i_f:(f + 1) * i_f], s_np)
            # K-split down: byte columns f*I_f/2.., scale columns f*I_f/32..
            d_np, s_np = mxf.repack_np(dn_w[ex, :, f * i_f // 2:(f + 1) * i_f // 2],
                                       dn_s[ex, :, f * i_f // 32:(f + 1) * i_f // 32], tk=cfg.tk_down)
            kd = i_f // cfg.tk_down
            np.testing.assert_array_equal(dd[ex, f * i_f // 8:(f + 1) * i_f // 8], d_np)
            np.testing.assert_array_equal(ds[ex, f * kd:(f + 1) * kd], s_np)
        np.testing.assert_array_equal(np.asarray(lw.ffn.expert_norm), st[f_ + "expert_output_norm.scale"])
        su = st[f_ + "shared_up_proj"]
        sc = su.shape[1] // C
        np.testing.assert_array_equal(np.asarray(lw.ffn.shared_up)[9].view(np.uint16),
                                      su[:, 9 * sc:10 * sc].view(np.uint16))


def test_multi_host_simulation(tiny_ckpt, ref84):
    """8 hosts x 4 devices: each 'host' plans and reads only its chips; the union of their device blocks assembles
    the same global arrays as the in-memory path."""
    d, _ = tiny_ckpt
    cfg = make_cfg((8, 4))
    mesh = make_mesh((8, 4))
    src = LocalFileSource(d)
    infos = read_index(src)
    lay = build_layout(cfg)
    plans = []
    for r in range(8):
        chips = host_chips(mesh, host_of=sim_host, rank=r)
        assert len(chips) == 4 and {e for e, _ in chips} == {r}      # one host = one expert row on (8,4)
        plans.append(plan_host(cfg, infos, lay, chips, rank=r))
    arrs = {}
    with cf.ThreadPoolExecutor(8) as ex:
        for g in lay.groups:
            host = {}
            for p in plans:
                stats = {"read_bytes": 0, "read_s": 0.0}
                bufs = L._GroupRead(p, g, src, ex, L._ByteBudget(1 << 20), None, stats).result()
                part = L.host_group_arrays(lay, p, g, bufs)
                assert not set(part) & set(host)
                host.update(part)
            arrs_g = L.assemble_group(cfg, mesh, lay, g, host)
            L._finish_group(cfg, mesh, g, arrs_g, arrs, __import__("collections").Counter())
    assert_same(L.build_weights(cfg, arrs), ref84)


def test_mesh_32x1_and_gcs_fake(tiny_ckpt):
    d, state = tiny_ckpt
    cfg = make_cfg((32, 1))
    mesh = make_mesh((32, 1))
    store = FakeStore(d, "models/Ergo-mxfp4/", fail_every=13)
    src = GcsSource(ALLOWED_GCS_PREFIX, client=FakeClient(store), backoff_s=0.0)
    rep = {}
    w = L.load_weights(cfg, mesh, src, threads=32, report=rep)
    assert store.failures > 0 and rep["source_stats"]["retries"] == store.failures
    assert_same(w, L.load_from_state_dict(cfg, mesh, state))
    check_specs(cfg, w)


def test_shared_orientation(tiny_ckpt, tmp_path):
    """out_in: the stored shared tensors are [out, in]; the loader transposes so the device layout is unchanged.
    A checkpoint storing the transposes, loaded with out_in, gives exactly the in_out weights of the original."""
    from tests.loader.ckpt import write_checkpoint
    from tests.loader.conftest import TINY4
    d, st = tiny_ckpt
    st_t = dict(st)
    for x in range(1, 4):
        for n in ("shared_up_proj", "shared_down_proj"):
            k = f"layers.{x}.feed_forward.{n}"
            st_t[k] = np.ascontiguousarray(st[k].T)
    d_t, _ = write_checkpoint(tmp_path / "out_in", TINY4, state=st_t)
    mesh = make_mesh((8, 4))
    cfg_a = make_cfg((8, 4), shared_expert_layout="in_out", num_layers_override=2)
    cfg_b = make_cfg((8, 4), shared_expert_layout="out_in", num_layers_override=2)
    wa = L.load_weights(cfg_a, mesh, LocalFileSource(d))
    wb = L.load_weights(cfg_b, mesh, LocalFileSource(d_t))
    assert len(wa.layers) == 2
    assert_same(wa, wb)
    up = st["layers.1.feed_forward.shared_up_proj"]
    C, n = cfg_a.chips, up.shape[1] // cfg_a.chips
    assert np.array_equal(np.asarray(wb.layers[1].ffn.shared_up)[17].view(np.uint16),
                          st_t["layers.1.feed_forward.shared_up_proj"][17 * n:18 * n].T.view(np.uint16))
    assert_same(wb, L.load_from_state_dict(cfg_b, mesh, st_t))
    # the switch is effective: the in_out checkpoint does not load as out_in (non-square TINY shapes)
    from ergo_tpu.loader.verify import VerifyError
    with pytest.raises(VerifyError):
        L.load_weights(cfg_b, mesh, LocalFileSource(d))


def test_verify_full_and_manifest(tiny_ckpt, tmp_path):
    d, _ = tiny_ckpt
    cfg = make_cfg((8, 4), num_layers_override=2)
    mesh = make_mesh((8, 4))
    w = L.load_weights(cfg, mesh, LocalFileSource(d), verify="full", manifest_dir=tmp_path, rank=3)
    man = tmp_path / "load_manifest.rank3.json"           # rank labels the manifest; all local chips still load
    assert man.is_file()
    # second load against the golden manifest passes
    w2 = L.load_weights(cfg, mesh, LocalFileSource(d), golden_manifest=man)
    assert_same(w, w2)


def test_wrong_mesh_rejected(tiny_ckpt):
    d, _ = tiny_ckpt
    with pytest.raises(L.LoadError):
        L.load_weights(make_cfg((8, 4)), make_mesh((32, 1)), LocalFileSource(d))
