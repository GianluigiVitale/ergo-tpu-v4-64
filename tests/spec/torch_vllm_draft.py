"""Torch transcription of the vLLM DSpark draft path (G-S0 CPU leg: draft_ref == this), written against vLLM main
@ f8269cf4 module structure rather than against spec/draft_ref.py:

* `QKVParallelLinear`: one fused [q | k | v] weight, output split [q_size, kv_size, kv_size] (VD l.239-247, 312-313);
* `RMSNorm.forward_native` with the fused residual add (x = x + residual; residual = x; normalize; * weight);
* `get_rope(..., is_neox_style)`: cos_sin_cache from inv_freq = 1 / base ** (arange(0, D, 2) / D) and
  t = arange(max_pos), neox = chunk halves, GPT-J = interleaved pairs;
* context: `_build_fused_kv_buffers` stacks [k_proj; v_proj] of every layer into ONE GEMM, viewed [T, L, 2, nkv, hd]
  (VD l.694-724), grouped k_norm then RoPE (l.765-803);
* the block attention: query rows over [context ++ block] keys with `causal` from `_dflash_layer_causal` (l.88-100),
  sliding window `pos_q - pos_k < window`;
* `DSparkMarkovHead`: markov_w1 = nn.Embedding (row gather), markov_w2 = LM-head projection (VQ l.47-94); the
  anchor-first chain of VS `_sample_markov_chain` (l.287-343).
fp32 throughout (the vLLM model dtype is bf16; parity here is the f32 math, G-S0 "max abs <= 1e-5 rel").
"""
from __future__ import annotations

import torch


def rms(x, w, eps, residual=None):
    if residual is not None:
        x = x + residual
        residual = x
    var = x.pow(2).mean(dim=-1, keepdim=True)
    out = x * torch.rsqrt(var + eps) * w
    return out if residual is None else (out, residual)


class Rope:
    def __init__(self, head_dim: int, max_pos: int, base: float, neox: bool):
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim))
        t = torch.arange(max_pos, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        self.cos_sin_cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
        self.neox = neox

    def __call__(self, positions, x):          # x [T, heads, D]
        cos, sin = self.cos_sin_cache.index_select(0, positions).chunk(2, dim=-1)
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
        if self.neox:
            x1, x2 = torch.chunk(x, 2, dim=-1)
            return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
        x1, x2 = x[..., ::2], x[..., 1::2]
        o1, o2 = x1 * cos - x2 * sin, x2 * cos + x1 * sin
        return torch.stack((o1, o2), dim=-1).flatten(-2)


class VllmDSparkDraft:
    def __init__(self, cfg: dict, state: dict, *, causal: bool | None = None, neox: bool | None = None,
                 max_pos: int = 4096):
        self.cfg = cfg
        dfc = cfg.get("dflash_config") or {}
        self.L = cfg["num_hidden_layers"]
        self.H, self.hq, self.hkv, self.D = (cfg["hidden_size"], cfg["num_attention_heads"],
                                             cfg["num_key_value_heads"], cfg["head_dim"])
        self.eps = cfg["rms_norm_eps"]
        self.window = cfg.get("sliding_window")
        self.layer_types = cfg.get("layer_types")
        if causal is None:                                   # _dflash_layer_causal
            ov = cfg.get("is_causal", dfc.get("causal"))
            causal = bool(ov) if ov is not None else bool(self.layer_types) and all(
                t == "sliding_attention" for t in self.layer_types)
        self.causal = causal
        self.mask_id = dfc["mask_token_id"]
        t = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in state.items()}
        self.t = t
        self.qkv = [torch.cat([t[f"layers.{i}.self_attn.{n}_proj.weight"] for n in "qkv"], 0) for i in range(self.L)]
        self.fused_kv = torch.cat([torch.cat([t[f"layers.{i}.self_attn.k_proj.weight"],
                                              t[f"layers.{i}.self_attn.v_proj.weight"]], 0)
                                   for i in range(self.L)], 0)
        theta = (cfg.get("rope_parameters") or {}).get("rope_theta", cfg.get("rope_theta"))
        self.rope = Rope(self.D, max_pos, float(theta), cfg.get("is_neox_style", True) if neox is None else neox)

    # context: VD precompute_and_store_context_kv
    def context_kv(self, taps, positions):
        t = self.t
        ctx = taps @ t["fc.weight"].T
        ctx_n = rms(ctx, t["hidden_norm.weight"], self.eps)
        T = ctx_n.shape[0]
        all_kv = (ctx_n @ self.fused_kv.T).view(T, self.L, 2, self.hkv, self.D).permute(2, 1, 0, 3, 4)
        all_k, all_v = all_kv[0], all_kv[1]                        # [L, T, nkv, hd]
        k_norm = torch.stack([t[f"layers.{i}.self_attn.k_norm.weight"] for i in range(self.L)])
        all_k = rms(all_k, k_norm[:, None, None, :], self.eps)
        all_k = torch.stack([self.rope(positions, all_k[i]) for i in range(self.L)])
        return all_k, all_v

    def _attn(self, i, positions, hs, ctx_k, ctx_v, ctx_pos):
        t = self.t
        n = hs.shape[0]
        qkv = hs @ self.qkv[i].T
        q, k, v = qkv.split([self.hq * self.D, self.hkv * self.D, self.hkv * self.D], dim=-1)
        q = rms(q.view(n, self.hq, self.D), t[f"layers.{i}.self_attn.q_norm.weight"], self.eps)
        k = rms(k.view(n, self.hkv, self.D), t[f"layers.{i}.self_attn.k_norm.weight"], self.eps)
        q, k = self.rope(positions, q), self.rope(positions, k)
        keys = torch.cat([ctx_k[i], k], 0)
        vals = torch.cat([ctx_v[i], v.view(n, self.hkv, self.D)], 0)
        kpos = torch.cat([ctx_pos, positions])
        mask = torch.ones(n, keys.shape[0], dtype=torch.bool)
        if self.causal:
            mask[:, ctx_pos.shape[0]:] = torch.tril(torch.ones(n, n, dtype=torch.bool))
        if self.window and self.layer_types[i] == "sliding_attention":
            mask &= (positions[:, None] - kpos[None, :]) < self.window
        rep = self.hq // self.hkv
        kk = keys.repeat_interleave(rep, dim=1).transpose(0, 1)    # [Hq, m, D]
        vv = vals.repeat_interleave(rep, dim=1).transpose(0, 1)
        s = (q.transpose(0, 1) @ kk.transpose(1, 2)) * self.D ** -0.5
        s = s.masked_fill(~mask, float("-inf"))
        o = (torch.softmax(s, dim=-1) @ vv).transpose(0, 1).reshape(n, -1)
        return o @ t[f"layers.{i}.self_attn.o_proj.weight"].T

    def hidden(self, embeds, positions, ctx_k, ctx_v, ctx_pos):
        t = self.t
        h, residual = embeds, None
        for i in range(self.L):
            p = f"layers.{i}."
            if residual is None:
                residual = h
                h = rms(h, t[p + "input_layernorm.weight"], self.eps)
            else:
                h, residual = rms(h, t[p + "input_layernorm.weight"], self.eps, residual)
            h = self._attn(i, positions, h, ctx_k, ctx_v, ctx_pos)
            h, residual = rms(h, t[p + "post_attention_layernorm.weight"], self.eps, residual)
            h = (torch.nn.functional.silu(h @ t[p + "mlp.gate_proj.weight"].T) * (h @ t[p + "mlp.up_proj.weight"].T)) \
                @ t[p + "mlp.down_proj.weight"].T
        out, _ = rms(h, t["norm.weight"], self.eps, residual)
        return out

    def round(self, embed_table, lm_head, anchor, pos, k, ctx_k, ctx_v, ctx_pos, n_query=None, embed_bf16=True):
        n = n_query or self.cfg["block_size"]
        ids = torch.full((n,), self.mask_id, dtype=torch.long)
        ids[0] = anchor
        emb = torch.as_tensor(embed_table)[ids].float()
        if embed_bf16:
            emb = emb.to(torch.bfloat16).float()
        positions = pos + torch.arange(n)
        h = self.hidden(emb, positions, ctx_k, ctx_v, ctx_pos)
        base = h @ torch.as_tensor(lm_head).float().T
        prev, drafts, logits = torch.tensor([anchor]), [], []
        for step in range(k):                                       # VS _sample_markov_chain (greedy)
            e = torch.nn.functional.embedding(prev, self.t["markov_head.markov_w1.weight"])
            lg = base[step] + (e @ self.t["markov_head.markov_w2.weight"].T)[0]
            d = torch.argmax(lg).view(1)
            drafts.append(int(d))
            logits.append(lg)
            prev = d
        return {"hidden": h, "U": base, "drafts": drafts, "logits": torch.stack(logits)}
