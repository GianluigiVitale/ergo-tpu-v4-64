"""Group A: torch oracle. mode="sglang" == the SGLang reference bitwise; mode="engine" taps follow every DESIGN §2.5
rounding point (spot-checked against direct numpy computations); flags and greedy/strict-thinking behaviour."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest
import torch

from ergo_tpu import numerics
from ergo_tpu.config import CTRL
from ergo_tpu.reference import naive
from ergo_tpu.reference.mxfp import dequant_mxfp4, mxfp8_qdq_np

REPO = Path(__file__).resolve().parents[2]
SGLANG_REF = REPO / "tests" / "fixtures" / "third_party" / "sglang" / "ergo_naive_reference.py"
EPS = np.float32(1e-12)

pytestmark = pytest.mark.filterwarnings("ignore:Mismatch dtype between input and weight")


# ------------------------------------------------------------------------------------------------------------ helpers
def bf(x) -> np.ndarray:
    return np.asarray(x, np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


def npy(t) -> np.ndarray:
    return t.detach().float().numpy() if isinstance(t, torch.Tensor) else np.asarray(t, np.float32)


def rms(x, w):
    x = np.asarray(x, np.float32)
    return (x * (np.float32(1) / np.sqrt(np.mean(x * x, -1, keepdims=True) + EPS)) * w).astype(np.float32)


def assert_bf16_close(tap, ref_f32, *, max_ulps: int = 1, min_exact: float = 0.9, scale=None):
    """tap is bf16-representable and within max_ulps bf16 ulps of bf16(ref) (plus an absolute 1e-6 * max|ref| for
    results that cancel to ~0, where f32 accumulation order dominates); at least min_exact of it is exact.
    `scale` (same shape): the magnitude the ulp is measured at, if larger than the result's own (a RoPE output
    x0 c - x1 s can cancel: its rounding error scales with the rotated pair's norm, not with the result)."""
    tap = npy(tap)
    r = bf(ref_f32)
    np.testing.assert_array_equal(bf(tap), tap)
    mag = np.maximum(np.abs(r), np.abs(tap))
    if scale is not None:
        mag = np.maximum(mag, np.abs(np.asarray(scale, np.float32)))
    ulp = np.exp2(np.floor(np.log2(np.where(mag > 0, mag, 1.0))) - 7)
    bad = np.abs(tap - r) > max_ulps * ulp + 1e-6 * np.abs(r).max()
    assert not bad.any(), f"{bad.sum()} elements beyond {max_ulps} ulp; max diff {np.abs(tap - r).max()}"
    assert np.mean(tap == r) >= min_exact, np.mean(tap == r)


@pytest.fixture(scope="session")
def engine_run(tiny_state, prompt):
    """{layer: (h_in, h_out, taps)} for the engine mode on the prompt."""
    cfg, st = tiny_state
    h = naive.embed(cfg, st, prompt)
    pos = np.arange(len(prompt))
    out = {}
    for i in range(cfg["num_hidden_layers"]):
        h2, taps = naive.layer_forward(cfg, st, i, h, pos, mode="engine")
        out[i] = (h, h2, taps)
        h = h2
    return out


# ------------------------------------------------------------------------------------------------------------ sglang
def _load_sglang():
    spec = importlib.util.spec_from_file_location("sglang_ergo_naive_reference", SGLANG_REF)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sglang_state(cfg, st):
    """The SGLang reference's state: stored dtypes, routed experts dequantized and transposed to [E, in, out]."""
    out = {}
    for k, a in st.items():
        if k.endswith("_scale") and a.dtype == np.uint8:
            continue
        if k.endswith(("up_proj", "down_proj")) and a.dtype == np.uint8:
            w = dequant_mxfp4(a, st[k + "_scale"]).transpose(0, 2, 1)
            out[k] = torch.from_numpy(np.ascontiguousarray(w)).to(torch.bfloat16)
        elif str(a.dtype) == "bfloat16":
            out[k] = torch.from_numpy(a.astype(np.float32)).to(torch.bfloat16)
        else:
            out[k] = torch.from_numpy(np.array(a))
    return out


def test_sglang_mode_bitwise_equal_to_sglang_reference(tiny_state, prompt):
    cfg, st = tiny_state
    ref = _load_sglang()
    rcfg = ref.NaiveErgoConfig(dict(cfg, max_position_embeddings=4096))
    want = ref.naive_forward_logits(rcfg, _sglang_state(cfg, st), prompt)
    got = naive.forward_logits(cfg, st, prompt, mode="sglang")
    assert got.dtype == torch.float32 and got.shape == (len(prompt), cfg["vocab_size"])
    assert torch.equal(got, want)


# ------------------------------------------------------------------------------------------------------------ engine
def test_engine_attention_taps(tiny_state, engine_run):
    cfg, st = tiny_state
    hq, hkv, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    t = 24
    for layer in (1, 3):                                       # local (rope) and global (NoPE)
        h_in, h_out, tp = engine_run[layer]
        p = f"layers.{layer}."
        xa_ref = rms(npy(h_in), st[p + "attention_norm.weight"])
        assert_bf16_close(tp["xa"], xa_ref)
        xa = npy(tp["xa"])
        qkv = bf(xa @ st[p + "attention.wqkv.weight"].astype(np.float32).T)
        q = bf(rms(qkv[:, : hq * d].reshape(t, hq, d), st[p + "attention.q_norm.weight"]))
        k = bf(rms(qkv[:, hq * d:(hq + hkv) * d].reshape(t, hkv, d), st[p + "attention.k_norm.weight"]))
        v = qkv[:, (hq + hkv) * d:].reshape(t, hkv, d)
        if (layer + 1) % 4:
            cos, sin = numerics.rope_table(t, d, cfg["rope_theta"])

            def rope(x):
                c, s = cos[:, None], sin[:, None]
                x0, x1 = x[..., 0::2], x[..., 1::2]
                return np.stack([x0 * c - x1 * s, x0 * s + x1 * c], -1).reshape(x.shape)
            def pair_norm(x):                                   # preserved by the rotation
                n = np.sqrt(x[..., 0::2] ** 2 + x[..., 1::2] ** 2)
                return np.repeat(n, 2, axis=-1)
            qs, ks = pair_norm(q), pair_norm(k)
            q, k = rope(q), rope(k)
        else:
            qs = ks = None
        assert_bf16_close(tp["q"], q, max_ulps=2, scale=qs)
        assert_bf16_close(tp["k"], k, max_ulps=2, scale=ks)
        assert_bf16_close(tp["v"], v)
        # attention from the tapped q, k, v: f32 scores, bf16 P, f32 accumulation / f32 row sum
        qq, kk, vv = npy(tp["q"]), npy(tp["k"]).repeat(hq // hkv, 1), npy(tp["v"]).repeat(hq // hkv, 1)
        s = np.einsum("thd,shd->hts", qq, kk).astype(np.float32) * np.float32(d ** -0.5)
        i, j = np.arange(t)[:, None], np.arange(t)[None, :]
        allowed = (j <= i) & (((i - j) < cfg["local_attention_window"]) if (layer + 1) % 4 else True)
        s = np.where(allowed[None], s, -np.inf)
        pm = np.exp(s - s.max(-1, keepdims=True)).astype(np.float32)
        o = np.einsum("hts,shd->htd", bf(pm), vv) / pm.sum(-1, keepdims=True)
        assert_bf16_close(tp["o"], o.transpose(1, 0, 2), max_ulps=2)
        a_ref = npy(tp["o"]).reshape(t, hq * d) @ st[p + "attention.wo.weight"].astype(np.float32).T
        assert_bf16_close(tp["a"], a_ref)
        bc, rc = numerics.residual_coefs(st[p + "post_attention_residual.scale"])
        h_mid = bc * rms(npy(tp["a"]), st[p + "post_attention_norm.weight"]) + rc * npy(h_in)
        assert_bf16_close(tp["xf"], rms(h_mid, st[p + "ffn_norm.weight"]))
        bc, rc = numerics.residual_coefs(st[p + "post_ffn_residual.scale"])
        h_ref = bc * rms(npy(tp["f"]), st[p + "post_ffn_norm.weight"]) + rc * h_mid
        np.testing.assert_allclose(npy(h_out), h_ref, rtol=1e-5, atol=1e-5)


def test_attention_window_semantics():
    """One-hot values by key position reveal the exact attended set: local = window incl. current token."""
    t, d, w = 24, 32, 16
    n = naive._Num("fp32", False, 1e-12)
    q = torch.zeros(t, 2, d)
    k = torch.zeros(t, 1, d)
    v = torch.eye(t, d)[:, None, :]
    pos = torch.arange(t)
    for local in (True, False):
        o = naive._attend_engine(q, k, v, pos, local=local, window=w, n=n)[:, 0]
        for i in range(t):
            lo = max(0, i - w + 1) if local else 0
            want = np.zeros(d, np.float32)
            want[lo:i + 1] = 1.0 / (i + 1 - lo)
            np.testing.assert_allclose(o[i].numpy(), want, rtol=1e-6, atol=1e-7)


def test_engine_moe_taps(tiny_state, engine_run):
    cfg, st = tiny_state
    kt, e_n = cfg["num_experts_per_tok"], cfg["num_experts"]
    layer = 1
    _, _, tp = engine_run[layer]
    p = f"layers.{layer}.feed_forward."
    xf = npy(tp["xf"])
    logits = npy(tp["logits_router"])
    np.testing.assert_allclose(logits, xf @ st[p + "gate_kernel"].astype(np.float32), rtol=1e-5, atol=1e-5)
    s = torch.sigmoid(tp["logits_router"]).numpy()
    sel = s + st[p + "router_bias"]
    idx_ref = np.argsort(-sel, axis=-1, kind="stable")[:, :kt]
    np.testing.assert_array_equal(tp["idx"].numpy(), idx_ref)
    w0 = np.take_along_axis(s, idx_ref, -1)
    wt_ref = w0 / (w0.sum(-1, keepdims=True) + np.float32(1e-20)) * np.float32(cfg["moe_routed_scaling_factor"])
    np.testing.assert_allclose(npy(tp["wt"]), wt_ref, rtol=1e-6)
    xq = bf(mxfp8_qdq_np(xf))
    enorm = st[p + "expert_output_norm.scale"]
    u_ref = np.zeros_like(npy(tp["u"]))
    y_ref = np.zeros_like(npy(tp["y"]))
    yn_ref = np.zeros_like(npy(tp["yn"]))
    act = npy(tp["act"])
    for e in np.unique(idx_ref):
        wu = dequant_mxfp4(st[p + "up_proj"][e:e + 1], st[p + "up_proj_scale"][e:e + 1])[0]
        wd = dequant_mxfp4(st[p + "down_proj"][e:e + 1], st[p + "down_proj_scale"][e:e + 1])[0]
        r, j = np.nonzero(idx_ref == e)
        u_ref[r, j] = xq[r] @ wu.T
        y_ref[r, j] = act[r, j] @ wd.T
        yv = npy(tp["y"])[r, j]
        yn_ref[r, j] = rms(yv, enorm[e])
    assert_bf16_close(tp["u"], u_ref)
    # act = mxfp8(bf16(relu(u)^2)) elementwise from the tapped u: exact
    np.testing.assert_array_equal(act, bf(mxfp8_qdq_np(bf(np.square(np.maximum(npy(tp["u"]), 0))))))
    np.testing.assert_array_equal(mxfp8_qdq_np(act), act)
    assert_bf16_close(tp["y"], y_ref)
    assert_bf16_close(tp["yn"], yn_ref)
    acc = np.zeros_like(xf)
    for j in range(kt):
        acc = acc + npy(tp["wt"])[:, j, None] * npy(tp["yn"])[:, j]
    assert_bf16_close(tp["routed"], acc)
    su = st[p + "shared_up_proj"].astype(np.float32)
    sd = st[p + "shared_down_proj"].astype(np.float32)
    sp = bf(np.square(np.maximum(bf(xf @ su), 0))) @ sd
    assert_bf16_close(tp["shared_n"], rms(bf(sp), st[p + "shared_expert_output_norm.scale"]), max_ulps=2)
    np.testing.assert_array_equal(npy(tp["f"]), bf(npy(tp["routed"]) + npy(tp["shared_n"])))
    assert tp["idx"].shape == (24, kt) and int(tp["idx"].max()) < e_n


def test_engine_dense_layer_taps(tiny_state, engine_run):
    cfg, st = tiny_state
    _, _, tp = engine_run[0]
    xf = npy(tp["xf"])
    assert_bf16_close(tp["u"], xf @ st["layers.0.feed_forward.up.weight"].astype(np.float32).T)
    np.testing.assert_array_equal(npy(tp["act"]), bf(np.square(np.maximum(npy(tp["u"]), 0))))
    assert_bf16_close(tp["f"], npy(tp["act"]) @ st["layers.0.feed_forward.down.weight"].astype(np.float32).T)
    assert set(naive.TAP_NAMES) - set(engine_run[1][2]) == set()           # MoE layer exposes every tap


def test_mxfp8_flag_is_effective(tiny_state, engine_run):
    cfg, st = tiny_state
    h_in, _, tp_on = engine_run[1]
    _, tp_off = naive.layer_forward(cfg, st, 1, h_in, np.arange(24), mode="engine", mxfp8_act=False)
    np.testing.assert_array_equal(npy(tp_off["xf"]), npy(tp_on["xf"]))
    idx = tp_off["idx"].numpy()
    p = "layers.1.feed_forward."
    e = int(idx[0, 0])
    wu = dequant_mxfp4(st[p + "up_proj"][e:e + 1], st[p + "up_proj_scale"][e:e + 1])[0]
    assert_bf16_close(tp_off["u"][0, 0], npy(tp_off["xf"])[0] @ wu.T)
    assert not np.array_equal(npy(tp_off["u"]), npy(tp_on["u"]))
    assert np.mean(mxfp8_qdq_np(npy(tp_off["act"])) == npy(tp_off["act"])) < 0.9


def test_fp32_mode_has_no_bf16_rounding(tiny_state, engine_run):
    cfg, st = tiny_state
    h_in = engine_run[1][0]
    _, tp = naive.layer_forward(cfg, st, 1, h_in, np.arange(24), mode="fp32")
    xa = npy(tp["xa"])
    assert np.mean(bf(xa) == xa) < 0.2
    assert_bf16_close(engine_run[1][2]["xa"], xa)                     # same graph, rounding only


def test_round_route_weights_flag(tiny_state, engine_run):
    cfg, st = tiny_state
    _, tp = naive.layer_forward(cfg, st, 1, engine_run[1][0], np.arange(24), mode="engine",
                                round_route_weights_bf16=True)
    wt = npy(tp["wt"])
    np.testing.assert_array_equal(bf(wt), wt)
    assert_bf16_close(wt, npy(engine_run[1][2]["wt"]), min_exact=0.0)


def test_shared_expert_layout_switch_is_effective(tiny_state, engine_run, tmp_path):
    """Real shared matrices are square (8192 x 8192), so the orientation cannot be inferred from the shape: on a
    square config both orientations run and differ. TINY (S != H) only accepts "out_in" when stored transposed."""
    from ergo_tpu.synthetic.make_ckpt import make_checkpoint
    cfg, st = tiny_state
    h_in, _, tp = engine_run[1]
    st_t = dict(st)
    for k in ("shared_up_proj", "shared_down_proj"):
        st_t[f"layers.1.feed_forward.{k}"] = np.ascontiguousarray(st[f"layers.1.feed_forward.{k}"].T)
    _, tp3 = naive.layer_forward(cfg, st_t, 1, h_in, np.arange(24), mode="engine", shared_expert_layout="out_in")
    np.testing.assert_array_equal(npy(tp3["shared_n"]), npy(tp["shared_n"]))
    with pytest.raises(ValueError):
        naive.layer_forward(cfg, st, 1, h_in, np.arange(24), mode="engine", shared_expert_layout="bad")
    sq = dict(cfg, hidden_size=256, num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=2,
              num_experts=8, moe_intermediate_size=128, shared_intermediate_size=256,
              first_dense_intermediate_size=256)
    scfg, sst = naive.load_state(make_checkpoint(tmp_path / "sq", sq, seed=1))
    ids = list(range(12, 28))
    h = naive.embed(scfg, sst, ids)
    _, ta = naive.layer_forward(scfg, sst, 1, h, np.arange(16), mode="engine", shared_expert_layout="in_out")
    _, tb = naive.layer_forward(scfg, sst, 1, h, np.arange(16), mode="engine", shared_expert_layout="out_in")
    a, b = npy(ta["shared_n"]), npy(tb["shared_n"])
    assert np.linalg.norm(a - b) / np.linalg.norm(a) > 0.3
    np.testing.assert_array_equal(npy(ta["routed"]), npy(tb["routed"]))
    la = naive.forward_logits(scfg, sst, ids, shared_expert_layout="in_out")
    lb = naive.forward_logits(scfg, sst, ids, shared_expert_layout="out_in")
    assert not torch.equal(la, lb)


def test_modes_agree_at_bf16_level_per_layer(tiny_state, engine_run):
    """Same input, one layer: engine (MXFP8 off) vs sglang differ only by rounding order on rows whose routing
    agrees (the TINY random router has near-ties, so a few rows may route differently)."""
    cfg, st = tiny_state
    for layer in (0, 1, 3):
        h_in = engine_run[layer][0]
        he, te = naive.layer_forward(cfg, st, layer, h_in, np.arange(24), mode="engine", mxfp8_act=False)
        hs, ts = naive.layer_forward(cfg, st, layer, h_in, np.arange(24), mode="sglang")
        rows = (te["idx"] == ts["idx"]).all(-1) if "idx" in te else torch.ones(24, dtype=torch.bool)
        assert rows.float().mean() >= 0.75
        rel = float((he[rows] - hs[rows]).norm() / hs[rows].norm())
        assert rel < 0.02, (layer, rel)


def test_forward_logits_and_final_norm(tiny_state, prompt, engine_run):
    cfg, st = tiny_state
    lg = naive.forward_logits(cfg, st, prompt, mode="engine")
    h = engine_run[cfg["num_hidden_layers"] - 1][1]
    xo = bf(rms(npy(h), st["norm.weight"]))
    np.testing.assert_allclose(lg.numpy(), xo @ st["output.weight"].astype(np.float32).T, rtol=1e-4, atol=1e-4)
    assert torch.isfinite(lg).all() and 0.3 < float(lg.std()) < 10


# ------------------------------------------------------------------------------------------------------------ greedy
def test_strict_thinking_mask():
    v = 512
    logits = torch.zeros(v)
    special = naive.default_special_ids(v)
    assert CTRL["ctrl2"] not in special and CTRL["eos"] in special and CTRL["ctrl100"] in special
    m0 = naive.strict_thinking_mask(logits, thinking=True, think_len=0, special_ids=special)
    assert torch.isinf(m0[list(special)]).all() and torch.isinf(m0[CTRL["ctrl2"]])
    m1 = naive.strict_thinking_mask(logits, thinking=True, think_len=3, special_ids=special)
    assert torch.isinf(m1[list(special)]).all() and m1[CTRL["ctrl2"]] == 0
    m2 = naive.strict_thinking_mask(logits, thinking=False, think_len=0, special_ids=special)
    assert torch.equal(m2, logits)


def test_greedy_matches_forward_argmax(tiny_state, prompt):
    cfg, st = tiny_state
    ids = prompt[:12]
    out = naive.greedy(cfg, st, ids, 2, strict_thinking=False, stop_ids=())
    l0 = naive.forward_logits(cfg, st, ids)[-1]
    assert out[0] == int(torch.argmax(l0))
    l1 = naive.forward_logits(cfg, st, ids + [out[0]])[-1]
    assert out[1] == int(torch.argmax(l1))


def test_greedy_thinking_prompt_and_stop(tiny_state, prompt):
    cfg, st = tiny_state
    flat = dict(st)
    flat["output.weight"] = np.zeros_like(st["output.weight"])         # all logits 0: argmax ties -> lowest id
    assert naive.greedy(cfg, flat, prompt[:6], 3, stop_ids=()) == [0, 0, 0]
    assert naive.greedy(cfg, flat, prompt[:6], 3, stop_ids=(0,)) == [0]
    # thinking prompt: specials masked (pad/eos/bos/unk/mask, ctrl0-4) and ctrl2 masked while the block is empty
    thinking = prompt[:5] + [CTRL["ctrl1"]]
    out = naive.greedy(cfg, flat, thinking, 2, stop_ids=())
    assert out == [5, 5]
    assert naive.greedy(cfg, flat, thinking, 1, strict_thinking=False) == [0]
