# Portions of this file (the `_sg_*` functions, mode="sglang") are adapted from SGLang
# `python/sglang/test/ergo_naive_reference.py` (PR #54467 @ d87fc00d), Copyright the SGLang authors,
# licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# Changes: per-expert weights are fetched lazily (dequantized MXFP4 on demand) instead of from a resident
# [E, D, I] tensor, RoPE tables are built only up to the needed position, and router/branch values are tapped.
# The arithmetic of every adapted function is unchanged (tested bitwise against the original).
"""Torch CPU oracle (group A): port of SGLang `ergo_naive_reference.py` (Apache-2.0, PR #54467) with two rounding
modes (DESIGN §11 CC4): mode="sglang" (exactly S4) and mode="engine" (every DESIGN §2.5 rounding point), plus
mode="fp32" (diagnostics: the engine graph with every bf16 rounding and the MXFP8 qdq removed).

Weights are dequantized MXFP4 (never Ergo-bf16, u6 B1). `state` is either the dict returned by `load_state`
(numpy arrays in stored dtype: F32 float32, BF16 ml_dtypes.bfloat16, U8 uint8) or a `WeightAccess` (used by
`stream.StreamOracle` to read one layer at a time). torch is imported lazily inside functions (test-only dependency).
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any, Callable, Literal

import ml_dtypes
import numpy as np

from ergo_tpu.config import CTRL, STOP_IDS
from ergo_tpu.reference.mxfp import dequant_mxfp4, mxfp8_qdq_np

Mode = Literal["sglang", "engine", "fp32"]

TAP_NAMES = ("xa", "q", "k", "v", "o", "a", "xf", "logits_router", "idx", "wt", "u", "act", "y", "yn",
             "routed", "shared_n", "f")

_NP_DTYPE = {"F32": np.dtype(np.float32), "BF16": np.dtype(ml_dtypes.bfloat16), "U8": np.dtype(np.uint8)}


# ================================================================================================ checkpoint reading
def read_safetensors(path: str | Path, names: list[str] | None = None) -> dict[str, np.ndarray]:
    """Read F32 / BF16 / U8 tensors of one safetensors file into numpy (BF16 as ml_dtypes.bfloat16)."""
    path = Path(path)
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    mm = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
    out = {}
    for name, h in header.items():
        if names is not None and name not in names:
            continue
        a, b = h["data_offsets"]
        out[name] = np.array(mm[a:b]).view(_NP_DTYPE[h["dtype"]]).reshape(h["shape"])
    del mm
    return out


def load_state(ckpt_dir: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """-> (hf config dict, state dict of numpy arrays in stored dtype; MXFP4 experts stay raw U8 bytes)."""
    d = Path(ckpt_dir)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    idx = d / "model.safetensors.index.json"
    files = sorted(set(json.loads(idx.read_text(encoding="utf-8"))["weight_map"].values())) if idx.exists() \
        else ["model.safetensors"]
    state: dict[str, Any] = {}
    for f in files:
        state.update(read_safetensors(d / f))
    return cfg, state


# ================================================================================================ weight access
def _as_np(a: np.ndarray, dtype: str | None = None) -> np.ndarray:
    a = np.asarray(a)
    if a.dtype == np.uint16 and dtype in (None, "BF16"):        # tolerated: raw bf16 bits
        a = a.view(ml_dtypes.bfloat16)
    return a


class WeightAccess:
    """Uniform read access to checkpoint tensors: `np(name)` (whole tensor, stored dtype), `rows(name, r0, r1)`
    (leading-dim slice; one ranged read on a TensorSource), `expert(layer, which, e)` (dequantized f32 [out, in] of
    one routed expert; which in {"up_proj", "down_proj"})."""

    def __init__(self, get: Callable[[str], np.ndarray],
                 get_rows: Callable[[str, int, int], np.ndarray]) -> None:
        self._get = get
        self._get_rows = get_rows

    @classmethod
    def from_state(cls, state: dict) -> "WeightAccess":
        return cls(lambda n: _as_np(state[n]), lambda n, a, b: _as_np(state[n][a:b]))

    @classmethod
    def from_source(cls, source: Any) -> "WeightAccess":
        """TensorSource (loader.source protocol): leading-dim slices -> ranged reads."""
        return cls(lambda n: _as_np(source.get(n)), lambda n, a, b: _as_np(source.get(n, (slice(a, b),))))

    def np(self, name: str) -> np.ndarray:
        return self._get(name)

    def rows(self, name: str, r0: int, r1: int) -> np.ndarray:
        return self._get_rows(name, r0, r1)

    def gather_rows(self, name: str, ids) -> np.ndarray:
        """rows ids of a 2-D tensor (one read per distinct id)."""
        ids = np.asarray(ids, np.int64)
        uniq, inv = np.unique(ids, return_inverse=True)
        got = np.concatenate([self.rows(name, int(i), int(i) + 1) for i in uniq], axis=0)
        return got[inv.reshape(-1)]

    def expert(self, layer: int, which: str, e: int) -> np.ndarray:
        p = f"layers.{layer}.feed_forward.{which}"
        return dequant_mxfp4(self.rows(p, e, e + 1), self.rows(p + "_scale", e, e + 1))[0]


def _access(state) -> WeightAccess:
    return state if isinstance(state, WeightAccess) else WeightAccess.from_state(state)


def _t32(a: np.ndarray):
    import torch
    return torch.from_numpy(np.ascontiguousarray(np.asarray(a).astype(np.float32)))


def _tbf(a: np.ndarray):
    import torch
    return _t32(a).to(torch.bfloat16)          # exact: values are bf16


# ================================================================================================ helpers
def _is_local(cfg: dict, i: int) -> bool:
    return (i + 1) % cfg.get("global_attention_every_n_layers", 4) != 0


def _is_moe(cfg: dict, i: int) -> bool:
    return cfg.get("num_experts", 0) > 0 and i >= cfg.get("num_dense_blocks", 1)


def _eps(cfg: dict) -> float:
    return cfg.get("rms_norm_eps", 1e-12)


def _check_cfg(cfg: dict) -> None:
    if cfg.get("global_attention_scale") is not None:
        raise NotImplementedError("global_attention_scale is not implemented")
    if cfg.get("num_experts", 0) > 0 and cfg.get("moe_load_balance_strategy", "deepseek") != "deepseek":
        raise NotImplementedError("only the deepseek router bias is implemented")


# ================================================================================================ SGLang port (S4)
def _sg_rms_norm(x, weight, eps):
    import torch.nn.functional as F
    return F.rms_norm(x.float(), (weight.numel(),), weight.float(), eps)


def _sg_gated_residual(branch, residual, scale):
    import torch
    scale = scale.float()
    s = torch.sigmoid(scale)
    branch_coeff = s
    residual_coeff = torch.where(
        scale < 1.0,
        torch.sqrt(1.0 - s * s),
        s * torch.sqrt(2.0 * torch.exp(-scale) + torch.exp(-2.0 * scale)),
    )
    return branch_coeff * branch.float() + residual_coeff * residual.float()


def _sg_relu2(x):
    import torch
    import torch.nn.functional as F
    return torch.square(F.relu(x.float()))


def _sg_dense_relu2_ffn(x, up, down):
    import torch.nn.functional as F
    h = _sg_relu2(F.linear(x, up.to(x.dtype))).to(x.dtype)
    return F.linear(h, down.to(x.dtype))


def _sg_one_expert(x, *, up, down, scale, eps):
    import torch.nn.functional as F
    h = _sg_relu2(x @ up.to(x.dtype)).to(x.dtype)
    out = h @ down.to(x.dtype)
    return F.rms_norm(out, (out.shape[-1],), scale, eps)


_SG_EXPERT_MEMO: dict = {}   # see _sg_moe_ffn


def _sg_moe_ffn(x, *, cfg, w: WeightAccess, layer, shared_expert_layout, taps):
    import torch
    cd = x.dtype
    p = f"layers.{layer}.feed_forward."
    top_k = cfg["num_experts_per_tok"]
    gate_kernel = _tbf(w.np(p + "gate_kernel")).float()
    gate_logits = x.float() @ gate_kernel
    scores = torch.sigmoid(gate_logits)
    scores_for_choice = scores
    if cfg.get("moe_load_balance_strategy", "deepseek") == "deepseek":
        scores_for_choice = scores + _t32(w.np(p + "router_bias")).float()
    topk_ids = torch.topk(scores_for_choice, k=top_k, dim=-1).indices
    weights = scores.gather(1, topk_ids)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    weights = weights * cfg["moe_routed_scaling_factor"]
    expert_scale = _t32(w.np(p + "expert_output_norm.scale")).float()
    taps.update(logits_router=gate_logits, idx=topk_ids, wt=weights)

    # Memoized per (weights, layer): the transposed bf16 copy is built ONCE per expert per layer and shared by all 8
    # slots and by every job of a layer-major pass (StreamOracle.prefill_many). Before this, each slot of each job
    # re-did a single-threaded 134 MB numpy transpose per expert (B6 on w6: > 35 min for one MoE layer). Values are
    # identical (same bytes, same contiguous layout), so the numerics do not change.
    memo = _SG_EXPERT_MEMO
    if memo.get("w") is not w or memo.get("layer") != layer:     # identity, not id(): no reuse after GC
        memo.clear()
        memo["w"], memo["layer"] = w, layer

    def _sg_w(which, e):
        k = (which, int(e))
        got = memo.get(k)
        if got is None:
            got = _tbf(w.expert(layer, which, e)).T.contiguous()   # torch copy (multi-threaded), bf16 exact
            memo[k] = got
        return got

    def up_e(e):     # SGLang layout [E, D, I] -> [D, I] (dequantized [I, D] transposed), bf16 contiguous
        return _sg_w("up_proj", e)

    def down_e(e):   # [I, D]
        return _sg_w("down_proj", e)

    routed = torch.zeros((x.shape[0], cfg["hidden_size"]), dtype=torch.float32)
    for slot in range(top_k):
        for e in topk_ids[:, slot].unique().tolist():
            rows = (topk_ids[:, slot] == e).nonzero(as_tuple=True)[0]
            y = _sg_one_expert(x[rows], up=up_e(e), down=down_e(e), scale=expert_scale[e],
                               eps=_eps(cfg)).float()
            routed[rows] += weights[rows, slot, None] * y
    su, sd = _tbf(w.np(p + "shared_up_proj")), _tbf(w.np(p + "shared_down_proj"))
    if shared_expert_layout == "out_in":
        su, sd = su.T.contiguous(), sd.T.contiguous()
    shared = _sg_one_expert(x, up=su, down=sd, scale=_t32(w.np(p + "shared_expert_output_norm.scale")).float(),
                            eps=_eps(cfg)).float()
    taps.update(routed=routed, shared_n=shared)
    return (routed + shared).to(cd)


def _sg_freqs_cis(dim, n_pos, theta):
    import torch
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(n_pos)
    freqs = torch.outer(t, freqs).float()
    return torch.polar(torch.ones_like(freqs), freqs)


def _sg_apply_rope(q, k, freqs_cis):
    import torch
    q_c = torch.view_as_complex(q.float().reshape(*q.shape[:-1], -1, 2))
    k_c = torch.view_as_complex(k.float().reshape(*k.shape[:-1], -1, 2))
    freqs = freqs_cis.view(freqs_cis.shape[0], 1, freqs_cis.shape[1])
    q_out = torch.view_as_real(q_c * freqs).flatten(-2).type_as(q)
    k_out = torch.view_as_real(k_c * freqs).flatten(-2).type_as(k)
    return q_out, k_out


def _sg_mask(qpos, kpos, *, window_left):
    import torch
    allowed = kpos[None, :] <= qpos[:, None]
    if window_left >= 0:
        allowed &= kpos[None, :] >= qpos[:, None] - window_left
    mask = torch.zeros((qpos.shape[0], kpos.shape[0]), dtype=torch.float32)
    return mask.masked_fill(~allowed, float("-inf"))


def _sg_attention(x, *, cfg, layer, w: WeightAccess, positions, taps):
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    p = f"layers.{layer}.attention."
    seq_len = x.shape[0]
    n_heads, n_kv_heads, head_dim = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    eps = _eps(cfg)
    qkv = F.linear(x, _tbf(w.np(p + "wqkv.weight")).to(x.dtype))
    q, k, v = qkv.split([n_heads * head_dim, n_kv_heads * head_dim, n_kv_heads * head_dim], dim=-1)
    q = q.view(seq_len, n_heads, head_dim)
    k = k.view(seq_len, n_kv_heads, head_dim)
    v = v.view(seq_len, n_kv_heads, head_dim)
    q = F.rms_norm(q, (head_dim,), _t32(w.np(p + "q_norm.weight")).float(), eps)
    k = F.rms_norm(k, (head_dim,), _t32(w.np(p + "k_norm.weight")).float(), eps)
    local = _is_local(cfg, layer)
    if local:
        freqs_cis = _sg_freqs_cis(head_dim, int(positions.max()) + 1, cfg.get("rope_theta", 1e6))
        q, k = _sg_apply_rope(q, k, freqs_cis[positions])
    taps.update(q=q, k=k, v=v)
    n_rep = n_heads // n_kv_heads
    k = k.repeat_interleave(n_rep, dim=1)
    v = v.repeat_interleave(n_rep, dim=1)
    q = q.transpose(0, 1).float()
    k = k.transpose(0, 1).float()
    v = v.transpose(0, 1).float()
    attn_mask = _sg_mask(positions, positions,
                         window_left=(cfg.get("local_attention_window", 512) - 1 if local else -1))
    softmax_scale = head_dim ** -0.5
    with sdpa_kernel(SDPBackend.MATH):
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=softmax_scale)
    out = out.transpose(0, 1).reshape(seq_len, n_heads * head_dim).to(x.dtype)
    taps["o"] = out
    return F.linear(out, _tbf(w.np(p + "wo.weight")).to(x.dtype))


def _sg_layer(cfg, w: WeightAccess, layer, h, positions, *, shared_expert_layout):
    import torch
    cd = getattr(torch, cfg.get("torch_dtype", "bfloat16"))
    eps = _eps(cfg)
    p = lambda name: f"layers.{layer}.{name}"  # noqa: E731
    taps: dict[str, Any] = {}
    attn_in = h
    x = _sg_rms_norm(attn_in, _t32(w.np(p("attention_norm.weight"))), eps)
    taps["xa"] = x.to(cd)
    attn_out = _sg_attention(x.to(cd), cfg=cfg, layer=layer, w=w, positions=positions, taps=taps).float()
    taps["a"] = attn_out
    attn_out = _sg_rms_norm(attn_out, _t32(w.np(p("post_attention_norm.weight"))), eps)
    h = _sg_gated_residual(attn_out, attn_in, _t32(w.np(p("post_attention_residual.scale"))))
    ffn_in = h
    x = _sg_rms_norm(ffn_in, _t32(w.np(p("ffn_norm.weight"))), eps)
    taps["xf"] = x.to(cd)
    if _is_moe(cfg, layer):
        ffn_out = _sg_moe_ffn(x.to(cd), cfg=cfg, w=w, layer=layer, shared_expert_layout=shared_expert_layout,
                              taps=taps).float()
    else:
        ffn_out = _sg_dense_relu2_ffn(x.to(cd), up=_tbf(w.np(p("feed_forward.up.weight"))),
                                      down=_tbf(w.np(p("feed_forward.down.weight")))).float()
    taps["f"] = ffn_out
    ffn_out = _sg_rms_norm(ffn_out, _t32(w.np(p("post_ffn_norm.weight"))), eps)
    h = _sg_gated_residual(ffn_out, ffn_in, _t32(w.np(p("post_ffn_residual.scale"))))
    return h, taps


# ================================================================================================ engine (§2.5)
class _Num:
    """Rounding policy: engine (bf16 at every §2.5 point, optional MXFP8) or fp32 (no rounding, no MXFP8)."""

    def __init__(self, mode: Mode, mxfp8_act: bool, eps: float) -> None:
        self.round = mode == "engine"
        self.mxfp8 = mxfp8_act and mode == "engine"
        self.eps = eps

    def rnd(self, x):
        import torch
        return x.to(torch.bfloat16).to(torch.float32) if self.round else x

    def rms(self, x, w):                         # x * rsqrt(mean(x^2) + eps) * w, all f32
        import torch
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + self.eps) * w

    def qdq(self, x):
        if not self.mxfp8:
            return x
        return self.rnd(_t32(mxfp8_qdq_np(x.numpy())))


def _numerics():
    from ergo_tpu import numerics
    return numerics


def _rope_engine(x, cos, sin):
    """Interleaved pairs (2j, 2j+1): y0 = x0 c - x1 s; y1 = x0 s + x1 c (f32). x [T, heads, D]; cos/sin [T, D/2]."""
    import torch
    c, s = cos[:, None, :], sin[:, None, :]
    x0, x1 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).flatten(-2)


def _attend_engine(q, k, v, positions, *, local: bool, window: int, n: _Num):
    """q [T, Hq, D], k/v [T, Hkv, D] (bf16 values in f32). f32 scores, f32 softmax stats, bf16 P, f32 P.V
    accumulation, normalized by the f32 row sum, rounded to bf16 -> o [T, Hq, D]."""
    import torch
    hq, hkv, d = q.shape[1], k.shape[1], q.shape[2]
    g = hq // hkv
    kk = k.repeat_interleave(g, dim=1)
    vv = v.repeat_interleave(g, dim=1)
    s = torch.einsum("thd,shd->hts", q, kk) * (d ** -0.5)
    qp, kp = positions[:, None], positions[None, :]
    allowed = kp <= qp
    if local:
        allowed &= (qp - kp) < window
    s = s.masked_fill(~allowed[None], float("-inf"))
    m = s.amax(-1, keepdim=True)
    p = torch.exp(s - m)
    lsum = p.sum(-1, keepdim=True)
    o = torch.einsum("hts,shd->htd", n.rnd(p), vv) / lsum
    return n.rnd(o).transpose(0, 1).contiguous()


def _engine_layer(cfg, w: WeightAccess, layer, h, positions, *, mode, mxfp8_act, shared_expert_layout,
                  round_route_weights_bf16):
    import torch
    n = _Num(mode, mxfp8_act, _eps(cfg))
    num = _numerics()
    p = f"layers.{layer}."
    hq, hkv, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    t = h.shape[0]
    taps: dict[str, Any] = {}

    # ---- attention sublayer
    xa = n.rnd(n.rms(h, _t32(w.np(p + "attention_norm.weight"))))
    qkv = n.rnd(xa @ _t32(w.np(p + "attention.wqkv.weight")).T)
    q = qkv[:, : hq * d].reshape(t, hq, d)
    k = qkv[:, hq * d: (hq + hkv) * d].reshape(t, hkv, d)
    v = qkv[:, (hq + hkv) * d:].reshape(t, hkv, d)
    q = n.rnd(n.rms(q, _t32(w.np(p + "attention.q_norm.weight"))))          # rounding #1
    k = n.rnd(n.rms(k, _t32(w.np(p + "attention.k_norm.weight"))))
    local = _is_local(cfg, layer)
    if local:
        cos, sin = num.rope_table(int(positions.max()) + 1, d, cfg.get("rope_theta", 1e6))
        cos, sin = _t32(cos)[positions], _t32(sin)[positions]
        q, k = n.rnd(_rope_engine(q, cos, sin)), n.rnd(_rope_engine(k, cos, sin))   # rounding #2
    o = _attend_engine(q, k, v, positions, local=local, window=cfg.get("local_attention_window", 512), n=n)
    a = n.rnd(o.reshape(t, hq * d) @ _t32(w.np(p + "attention.wo.weight")).T)
    bc, rc = num.residual_coefs(np.asarray(w.np(p + "post_attention_residual.scale"), np.float32))
    h = _t32(bc) * n.rms(a, _t32(w.np(p + "post_attention_norm.weight"))) + _t32(rc) * h
    taps.update(xa=xa, q=q, k=k, v=v, o=o, a=a)

    # ---- ffn sublayer
    xf = n.rnd(n.rms(h, _t32(w.np(p + "ffn_norm.weight"))))
    taps["xf"] = xf
    if not _is_moe(cfg, layer):
        u = n.rnd(xf @ _t32(w.np(p + "feed_forward.up.weight")).T)
        act = n.rnd(torch.relu(u) ** 2)
        f = n.rnd(act @ _t32(w.np(p + "feed_forward.down.weight")).T)
        taps.update(u=u, act=act, f=f)
    else:
        f = _engine_moe(cfg, w, layer, xf, n, taps, shared_expert_layout, round_route_weights_bf16)
    bc, rc = num.residual_coefs(np.asarray(w.np(p + "post_ffn_residual.scale"), np.float32))
    h = _t32(bc) * n.rms(f, _t32(w.np(p + "post_ffn_norm.weight"))) + _t32(rc) * h
    return h, taps


def _engine_moe(cfg, w: WeightAccess, layer, xf, n: _Num, taps, shared_expert_layout, round_route_weights_bf16):
    import torch
    p = f"layers.{layer}.feed_forward."
    kt, hdim, im = cfg["num_experts_per_tok"], cfg["hidden_size"], cfg["moe_intermediate_size"]
    t = xf.shape[0]
    logits = xf @ _t32(w.np(p + "gate_kernel"))                              # f32 [T, E]
    s = torch.sigmoid(logits)
    sel = s + _t32(w.np(p + "router_bias"))
    idx = torch.sort(sel, dim=-1, descending=True, stable=True).indices[:, :kt]   # ties -> lower index
    w0 = torch.gather(s, 1, idx)
    wt = w0 / (w0.sum(-1, keepdim=True) + 1e-20) * float(np.float32(cfg["moe_routed_scaling_factor"]))
    if round_route_weights_bf16:
        wt = n.rnd(wt)
    xq = n.qdq(xf)
    enorm = w.np(p + "expert_output_norm.scale")
    u_all = torch.zeros((t, kt, im))
    act_all = torch.zeros((t, kt, im))
    y_all = torch.zeros((t, kt, hdim))
    yn_all = torch.zeros((t, kt, hdim))
    for e in torch.unique(idx).tolist():
        rows, js = (idx == e).nonzero(as_tuple=True)
        wu = _t32(w.expert(layer, "up_proj", e))                             # [I, H]
        wd = _t32(w.expert(layer, "down_proj", e))                           # [H, I]
        u = n.rnd(xq[rows] @ wu.T)
        act = n.qdq(n.rnd(torch.relu(u) ** 2))
        y = n.rnd(act @ wd.T)
        yn = n.rnd(n.rms(y, _t32(enorm[e])))                                 # per-expert norm before weighting
        u_all[rows, js], act_all[rows, js], y_all[rows, js], yn_all[rows, js] = u, act, y, yn
    acc = torch.zeros((t, hdim))
    for j in range(kt):                                                      # multiply, then f32 sum j = 0..K-1
        acc = acc + wt[:, j, None] * yn_all[:, j]
    routed = n.rnd(acc)
    su, sd = _t32(w.np(p + "shared_up_proj")), _t32(w.np(p + "shared_down_proj"))
    if shared_expert_layout == "out_in":
        su, sd = su.T, sd.T
    elif shared_expert_layout != "in_out":
        raise ValueError(shared_expert_layout)
    sa = n.rnd(torch.relu(n.rnd(xf @ su)) ** 2)
    sp = sa @ sd                                                             # f32 [T, H]
    shared_n = n.rnd(n.rms(n.rnd(sp), _t32(w.np(p + "shared_expert_output_norm.scale"))))
    f = n.rnd(routed + shared_n)
    taps.update(logits_router=logits, idx=idx, wt=wt, u=u_all, act=act_all, y=y_all, yn=yn_all, routed=routed,
                shared_n=shared_n, f=f)
    return f


# ================================================================================================ public API
def _positions(positions, t):
    import torch
    if positions is None:
        return torch.arange(t)
    return torch.as_tensor(np.asarray(positions), dtype=torch.long)


def layer_forward(cfg: dict, state, layer: int, h, positions, *, mode: Mode = "engine",
                  mxfp8_act: bool = True, shared_expert_layout: str = "in_out",
                  round_route_weights_bf16: bool = False):
    """One decoder layer: h f32 [T, H] -> (h_out f32 [T, H], taps: dict[str, tensor] keyed by TAP_NAMES).

    All T tokens attend to each other causally (positions = their absolute positions). In mode="sglang" the taps
    are the S4 values at the nearest points (q/k after norm+rope in bf16, `routed`/`shared_n` as f32 pre-add, no
    u/act/y/yn)."""
    import torch
    _check_cfg(cfg)
    w = _access(state)
    h = torch.as_tensor(np.asarray(h, np.float32)) if not isinstance(h, torch.Tensor) else h.float()
    pos = _positions(positions, h.shape[0])
    if mode == "sglang":
        return _sg_layer(cfg, w, layer, h, pos, shared_expert_layout=shared_expert_layout)
    if mode not in ("engine", "fp32"):
        raise ValueError(mode)
    return _engine_layer(cfg, w, layer, h, pos, mode=mode, mxfp8_act=mxfp8_act,
                         shared_expert_layout=shared_expert_layout, round_route_weights_bf16=round_route_weights_bf16)


def embed(cfg: dict, state, ids):
    """f32 [T, H] rows of tok_embeddings (no scaling)."""
    w = _access(state)
    return _t32(w.gather_rows("tok_embeddings.weight", ids))


def final_logits(cfg: dict, state, h, *, mode: Mode = "engine", row_chunk: int | None = None):
    """xo = bf16(rms(h, norm)); logits = xo . output^T in f32 (row_chunk: stream the head in vocab chunks)."""
    import torch
    import torch.nn.functional as F
    w = _access(state)
    eps = _eps(cfg)
    norm = _t32(w.np("norm.weight"))
    if mode == "sglang":
        xo = F.rms_norm(h.float(), (norm.numel(),), norm, eps).to(torch.bfloat16).float()
    else:
        n = _Num(mode, False, eps)
        xo = n.rnd(n.rms(h, norm))
    vsz = cfg["vocab_size"]
    chunk = row_chunk or vsz
    outs = []
    for r0 in range(0, vsz, chunk):
        wo = w.np("output.weight") if chunk == vsz else w.rows("output.weight", r0, min(vsz, r0 + chunk))
        outs.append(F.linear(xo, _t32(wo)) if mode == "sglang" else xo @ _t32(wo).T)
    return torch.cat(outs, -1)


def forward_logits(cfg: dict, state, ids, *, mode: Mode = "engine", mxfp8_act: bool = True,
                   round_route_weights_bf16: bool = False, shared_expert_layout: str = "in_out"):
    """Full forward -> f32 [T, V] logits (torch tensor)."""
    _check_cfg(cfg)
    w = _access(state)
    ids = list(int(i) for i in ids)
    h = embed(cfg, w, ids)
    pos = _positions(None, len(ids))
    for layer in range(cfg["num_hidden_layers"]):
        h, _ = layer_forward(cfg, w, layer, h, pos, mode=mode, mxfp8_act=mxfp8_act,
                             shared_expert_layout=shared_expert_layout,
                             round_route_weights_bf16=round_route_weights_bf16)
    return final_logits(cfg, w, h, mode=mode)


def default_special_ids(vocab_size: int) -> tuple[int, ...]:
    """Fallback special ids for the strict-thinking mask: the known control ids (pad, eos, bos, unk, mask, ctrl0-4,
    ctrl100) below vocab_size, excluding ctrl2. Pass the tokenizer's spm CONTROL+UNKNOWN ids for exact parity."""
    return tuple(sorted(v for k, v in CTRL.items() if k != "ctrl2" and v < vocab_size))


def strict_thinking_mask(logits, *, thinking: bool, think_len: int, special_ids):
    """vLLM strict thinking: while thinking mask special ids (minus ctrl2) to -inf; ctrl2 also while the block is
    empty (think_len == 0). logits f32 [V] torch -> masked copy."""
    out = logits.clone()
    if thinking:
        ids = [i for i in special_ids if i != CTRL["ctrl2"]]
        out[ids] = float("-inf")
        if think_len == 0:
            out[CTRL["ctrl2"]] = float("-inf")
    return out


def greedy(cfg: dict, state, ids, n: int, *, mode: Mode = "engine", strict_thinking: bool = True,
           special_ids=None, stop_ids=STOP_IDS, mxfp8_act: bool = True, round_route_weights_bf16: bool = False,
           shared_expert_layout: str = "in_out") -> list[int]:
    """Greedy continuation of `ids` for up to n tokens (argmax ties -> lowest id), applying the strict-thinking mask
    when ids[-1] == ctrl1. Stops after emitting a token in `stop_ids` (the stop token is included)."""
    import torch
    seq = [int(i) for i in ids]
    special = tuple(special_ids) if special_ids is not None else default_special_ids(cfg["vocab_size"])
    thinking = strict_thinking and len(seq) > 0 and seq[-1] == CTRL["ctrl1"]
    think_len = 0
    out: list[int] = []
    w = _access(state)
    for _ in range(n):
        logits = forward_logits(cfg, w, seq, mode=mode, mxfp8_act=mxfp8_act,
                                round_route_weights_bf16=round_route_weights_bf16,
                                shared_expert_layout=shared_expert_layout)[-1]
        logits = strict_thinking_mask(logits, thinking=thinking, think_len=think_len, special_ids=special)
        tok = int(torch.argmax(logits))
        if thinking:
            think_len += 1
            if tok == CTRL["ctrl2"]:
                thinking = False
        out.append(tok)
        seq.append(tok)
        if tok in stop_ids:
            break
    return out
