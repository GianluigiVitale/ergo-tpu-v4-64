"""B4b: independent float64 restatement of one Ergo decoder layer (+ embedding and head), PLAN §2 B4b, MT G1.

Purpose: StreamOracle / naive.py "engine" share `ergo_tpu.numerics` (residual coefficients, RoPE tables) and
`reference.mxfp` with the engine, so a bug there would pass L3 at p90 ~ 0. This module restates the math from the
model card notes (docs/reference/ERGO-REFERENCE-MATH.md §3-§6: sandwich RMSNorms, gated residual, QK-norm, interleaved RoPE
on local layers only, sliding window incl. the current token, sigmoid top-k router with selection-only bias,
non-gated ReLU² experts with per-expert output RMSNorm, shared expert [in, out], MXFP4 layout) in numpy float64 with
NO bf16 / MXFP8 rounding. It is the reference for naive's mode="fp32" (the same graph without any rounding): they
must agree within the f32-vs-f64 bound (`f32_bound`).

Independence rules (tested by an import-isolation test): this module imports only numpy and ml_dtypes; never torch,
JAX or any other `ergo_tpu` module (the CLI `main` imports the checkpoint reader and StreamOracle lazily to drive the
comparison, never the math). The gated residual uses the S3 form `sqrt(1 + sigmoid(s)) * exp(-softplus(s) / 2)`
(numerics.py uses the S1 form), RoPE angles are built in float64, MXFP4 is decoded from the nibble table directly.

CLI (HOST-CPU, minutes for layers 0 and 1 of the real checkpoint [E]):
  python -m ergo_tpu.reference.fp64 --ckpt <dir | gs://...> --layers 0,1 --prompt-len 64 --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any

import ml_dtypes
import numpy as np

# e2m1 code -> value (bit 3 = sign), restated from the OCP MX spec (u3 §6), not imported from reference.mxfp
_FP4 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float64)
_DT = {"F32": np.float32, "BF16": ml_dtypes.bfloat16, "U8": np.uint8}


def f32_bound(cfg: dict) -> float:
    """[E] relative L2 bound for |f32 - f64| of one layer's output: 8 x sqrt(longest reduction) x 2^-24 (random-walk
    accumulation of f32 rounding over the longest dot product, x8 margin for the norms / softmax / chained GEMMs)."""
    k = max(int(cfg.get(n, 0) or 0) for n in ("hidden_size", "intermediate_size", "first_dense_intermediate_size",
                                              "moe_intermediate_size", "shared_intermediate_size"))
    return 8.0 * math.sqrt(k) * 2.0 ** -24


class Weights:
    """Tensor access over a dict of numpy arrays or any object with `get(name, index=())` (leading-dim slices)."""

    def __init__(self, src: Any) -> None:
        self.src = src

    def raw(self, name: str, rows: tuple[int, int] | None = None) -> np.ndarray:
        if isinstance(self.src, dict):
            a = self.src[name]
            return np.asarray(a[rows[0]:rows[1]] if rows else a)
        return np.asarray(self.src.get(name, (slice(*rows),)) if rows else self.src.get(name))

    def f64(self, name: str) -> np.ndarray:
        return np.asarray(self.raw(name)).astype(np.float64)

    def expert(self, layer: int, which: str, e: int) -> np.ndarray:
        """MXFP4 expert e as float64 [out, in]: weight u8 [out, in/2] (even in-index in the low nibble), scale u8
        [out, in/32] = 2^(s - 127)."""
        p = f"layers.{layer}.feed_forward.{which}"
        w = self.raw(p, (e, e + 1))[0].view(np.uint8)
        s = self.raw(p + "_scale", (e, e + 1))[0].view(np.uint8)
        codes = np.stack([w & 0x0F, w >> 4], axis=-1).reshape(w.shape[0], -1)
        scale = np.ldexp(1.0, s.astype(np.int64) - 127)
        return _FP4[codes] * np.repeat(scale, 32, axis=-1)


def rms(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def gated_residual(branch: np.ndarray, resid: np.ndarray, s: np.ndarray) -> np.ndarray:
    """S3 ErgoResidualGate form: sigmoid(s) * branch + sqrt(1 + sigmoid(s)) * exp(-softplus(s) / 2) * residual."""
    g = sigmoid(s)
    softplus = np.logaddexp(0.0, s)
    return g * branch + np.sqrt(1.0 + g) * np.exp(-0.5 * softplus) * resid


def rope(x: np.ndarray, pos: np.ndarray, theta: float) -> np.ndarray:
    """Interleaved (GPT-J) RoPE in float64: pair (2i, 2i+1) rotated by pos * theta^(-2i/D). x [T, heads, D]."""
    d = x.shape[-1]
    ang = pos[:, None].astype(np.float64) * theta ** (-np.arange(0, d, 2, dtype=np.float64) / d)
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x0 * c - x1 * s
    out[..., 1::2] = x0 * s + x1 * c
    return out


def is_local(cfg: dict, i: int) -> bool:
    return (i + 1) % int(cfg.get("global_attention_every_n_layers", 4)) != 0


def is_moe(cfg: dict, i: int) -> bool:
    return int(cfg.get("num_experts", 0) or 0) > 0 and i >= int(cfg.get("num_dense_blocks", 1))


def attention(cfg: dict, w: Weights, layer: int, x: np.ndarray, pos: np.ndarray) -> np.ndarray:
    p = f"layers.{layer}.attention."
    hq, hkv, d = int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"]), int(cfg["head_dim"])
    eps = float(cfg.get("rms_norm_eps", 1e-12))
    t = x.shape[0]
    qkv = x @ w.f64(p + "wqkv.weight").T
    q = qkv[:, : hq * d].reshape(t, hq, d)
    k = qkv[:, hq * d: (hq + hkv) * d].reshape(t, hkv, d)
    v = qkv[:, (hq + hkv) * d:].reshape(t, hkv, d)
    q = rms(q, w.f64(p + "q_norm.weight"), eps)
    k = rms(k, w.f64(p + "k_norm.weight"), eps)
    local = is_local(cfg, layer)
    if local:
        theta = float(cfg.get("rope_theta", 1e6))
        q, k = rope(q, pos, theta), rope(k, pos, theta)
    rep = hq // hkv
    out = np.empty((t, hq, d))
    allowed = pos[None, :] <= pos[:, None]
    if local:
        allowed &= pos[None, :] > pos[:, None] - int(cfg.get("local_attention_window", 512))
    for h in range(hq):
        s = (q[:, h] @ k[:, h // rep].T) / math.sqrt(d)
        s = np.where(allowed, s, -np.inf)
        s = np.exp(s - s.max(-1, keepdims=True))
        out[:, h] = (s / s.sum(-1, keepdims=True)) @ v[:, h // rep]
    return out.reshape(t, hq * d) @ w.f64(p + "wo.weight").T


def relu2(x: np.ndarray) -> np.ndarray:
    return np.square(np.maximum(x, 0.0))


def moe(cfg: dict, w: Weights, layer: int, x: np.ndarray, *, shared_layout: str = "in_out",
        route_idx: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Routed experts + shared expert. route_idx [T, K] forces the expert choice (compare the arithmetic of a
    layer whose top-k set flipped at a near tie, DR#9); the weights still come from this layer's scores."""
    p = f"layers.{layer}.feed_forward."
    eps = float(cfg.get("rms_norm_eps", 1e-12))
    kt = int(cfg["num_experts_per_tok"])
    logits = x @ w.f64(p + "gate_kernel")
    scores = sigmoid(logits)
    sel = scores + w.f64(p + "router_bias")
    idx = np.argsort(-sel, axis=-1, kind="stable")[:, :kt] if route_idx is None else np.asarray(route_idx, np.int64)
    srt = -np.sort(-sel, axis=-1)
    margin = srt[:, kt - 1] - srt[:, kt] if sel.shape[-1] > kt else np.full(x.shape[0], np.inf)
    wt = np.take_along_axis(scores, idx, -1)
    wt = wt / (wt.sum(-1, keepdims=True) + 1e-20) * float(cfg["moe_routed_scaling_factor"])
    enorm = w.f64(p + "expert_output_norm.scale")
    routed = np.zeros_like(x)
    for e in np.unique(idx).tolist():
        rows, slot = np.nonzero(idx == e)
        y = relu2(x[rows] @ w.expert(layer, "up_proj", e).T) @ w.expert(layer, "down_proj", e).T
        np.add.at(routed, rows, wt[rows, slot][:, None] * rms(y, enorm[e], eps))
    su, sd = w.f64(p + "shared_up_proj"), w.f64(p + "shared_down_proj")
    if shared_layout == "out_in":
        su, sd = su.T, sd.T
    elif shared_layout != "in_out":
        raise ValueError(shared_layout)
    shared = rms(relu2(x @ su) @ sd, w.f64(p + "shared_expert_output_norm.scale"), eps)
    return routed + shared, {"idx": idx, "router_margin": margin, "logits_router": logits}


def layer_forward(cfg: dict, w: Weights | Any, layer: int, h, pos=None, *, shared_layout: str = "in_out",
                  route_idx=None) -> tuple[np.ndarray, dict]:
    """One decoder layer in float64: h [T, H] -> (h_out [T, H], taps {"xa", "a", "xf", "f", "idx"?, ...})."""
    w = w if isinstance(w, Weights) else Weights(w)
    p = f"layers.{layer}."
    eps = float(cfg.get("rms_norm_eps", 1e-12))
    h = np.asarray(h, np.float64)
    pos = np.arange(h.shape[0]) if pos is None else np.asarray(pos, np.int64)
    taps: dict[str, Any] = {}
    xa = rms(h, w.f64(p + "attention_norm.weight"), eps)
    a = attention(cfg, w, layer, xa, pos)
    h = gated_residual(rms(a, w.f64(p + "post_attention_norm.weight"), eps), h,
                       w.f64(p + "post_attention_residual.scale"))
    xf = rms(h, w.f64(p + "ffn_norm.weight"), eps)
    if is_moe(cfg, layer):
        f, extra = moe(cfg, w, layer, xf, shared_layout=shared_layout, route_idx=route_idx)
        taps.update(extra)
    else:
        f = relu2(xf @ w.f64(p + "feed_forward.up.weight").T) @ w.f64(p + "feed_forward.down.weight").T
    h = gated_residual(rms(f, w.f64(p + "post_ffn_norm.weight"), eps), h, w.f64(p + "post_ffn_residual.scale"))
    taps.update(xa=xa, a=a, xf=xf, f=f)
    return h, taps


def embed(w: Weights | Any, ids) -> np.ndarray:
    w = w if isinstance(w, Weights) else Weights(w)
    return np.stack([w.raw("tok_embeddings.weight", (int(i), int(i) + 1))[0] for i in ids]).astype(np.float64)


def final_logits(cfg: dict, w: Weights | Any, h) -> np.ndarray:
    w = w if isinstance(w, Weights) else Weights(w)
    xo = rms(np.asarray(h, np.float64), w.f64("norm.weight"), float(cfg.get("rms_norm_eps", 1e-12)))
    return xo @ w.f64("output.weight").T


def forward_logits(cfg: dict, src: Any, ids, *, shared_layout: str = "in_out") -> np.ndarray:
    w = Weights(src)
    h = embed(w, ids)
    for layer in range(int(cfg["num_hidden_layers"])):
        h, _ = layer_forward(cfg, w, layer, h, shared_layout=shared_layout)
    return final_logits(cfg, w, h)


def rel_err(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def compare_layers(cfg: dict, src: Any, ids, f32_taps: dict, *, shared_layout: str = "in_out",
                   tie_margin: float = 1e-6) -> dict:
    """Per layer: the f64 layer run on the f32 oracle's own h_in (isolates that layer's arithmetic) vs the f32 h_out.
    f32_taps: {layer: {"h_in", "h_out", "idx"?}} (numpy / torch). A top-k set that differs only at rows whose f64
    margin is < tie_margin is re-run with the f32 routes (excused near tie, DR#9); any other flip fails the layer."""
    bound = f32_bound(cfg)
    w = Weights(src)
    out = {"bound": bound, "layers": {}, "ok": True}
    for layer in sorted(int(i) for i in f32_taps):
        t = {k: (v.numpy() if hasattr(v, "numpy") else np.asarray(v)) for k, v in f32_taps[layer].items()}
        h64, x = layer_forward(cfg, w, layer, t["h_in"], shared_layout=shared_layout)
        r: dict[str, Any] = {"moe": is_moe(cfg, layer)}
        if "idx" in x and "idx" in t:
            diff = np.any(np.sort(x["idx"], -1) != np.sort(np.asarray(t["idx"], np.int64), -1), axis=-1)
            r["route_flips"] = int(diff.sum())
            r["route_flips_near_tie"] = int((diff & (x["router_margin"] < tie_margin)).sum())
            if diff.any():
                h64, _ = layer_forward(cfg, w, layer, t["h_in"], shared_layout=shared_layout, route_idx=t["idx"])
            r["route_ok"] = r["route_flips"] == r["route_flips_near_tie"]
        r["rel_err"] = rel_err(t["h_out"], h64)
        r["ok"] = bool(r["rel_err"] <= bound and r.get("route_ok", True))
        out["layers"][layer] = r
        out["ok"] &= r["ok"]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True, help="checkpoint dir or gs:// prefix (model.safetensors.index.json)")
    ap.add_argument("--layers", default="0,1")
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--prompts", help="B3 prompt JSON; the first `--prompt-key` prompt is used (else seeded ids)")
    ap.add_argument("--prompt-key", default="layer_prompts")
    ap.add_argument("--shared-layout", default="in_out", choices=["in_out", "out_in"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    # driver only: the reader and the f32 oracle being checked (never used by the math above)
    from ergo_tpu.loader.source import open_byte_source, open_tensor_source
    from ergo_tpu.reference.stream import StreamOracle
    bs = open_byte_source(a.ckpt)
    cfg = json.loads(bytes(bs.read("config.json", 0, bs.size("config.json"))).decode("utf-8"))
    src = open_tensor_source(a.ckpt)
    if a.prompts:
        ids = [int(t) for t in json.loads(open(a.prompts, encoding="utf-8").read())[a.prompt_key][0]][: a.prompt_len]
    else:
        ids = [int(x) for x in np.random.default_rng(0).integers(100, int(cfg["vocab_size"]) - 1, a.prompt_len)]
    layers = [int(x) for x in a.layers.split(",")]
    taps = StreamOracle(src, cfg, mode="fp32", shared_expert_layout=a.shared_layout).residual_taps(ids, layers)
    res = compare_layers(cfg, src, ids, taps, shared_layout=a.shared_layout)
    res.update(ckpt=a.ckpt, n_ids=len(ids), oracle_mode="fp32")
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    print(json.dumps({"ok": res["ok"], "bound": res["bound"],
                      "rel_err": {k: v["rel_err"] for k, v in res["layers"].items()}}, default=str))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
