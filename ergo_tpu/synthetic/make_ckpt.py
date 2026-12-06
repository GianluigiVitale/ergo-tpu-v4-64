"""Write a multi-shard safetensors checkpoint in the real Ergo format (group A, MODULES A).

Names, dtypes, shapes and the MXFP4 packing follow the real `Amazon-FMR/Ergo` checkpoint (u6 B1/B2, u3 §6):

  shard 1:   tok_embeddings.weight F32 [V, H], output.weight BF16 [V, H], norm.weight F32 [H]
  shard x+2 (layer x):
    attention_norm / post_attention_norm / ffn_norm / post_ffn_norm .weight F32 [H]
    post_attention_residual.scale, post_ffn_residual.scale F32 [H]
    attention.wqkv.weight BF16 [(Hq + 2 Hkv) D, H]   ([q | k | v] rows, nn.Linear [out, in])
    attention.wo.weight BF16 [H, Hq D];  attention.q_norm.weight, attention.k_norm.weight F32 [D]
    x < num_dense_blocks: feed_forward.up.weight BF16 [I_d, H], feed_forward.down.weight BF16 [H, I_d]
    MoE: feed_forward.up_proj U8 [E, I, H/2], up_proj_scale U8 [E, I, H/32],
         feed_forward.down_proj U8 [E, H, I/2], down_proj_scale U8 [E, H, I/32]   ([E, out, in], low nibble = even in)
         feed_forward.gate_kernel BF16 [H, E] ([in, out]), router_bias F32 [E],
         feed_forward.expert_output_norm.scale F32 [E, H],
         feed_forward.shared_up_proj BF16 [H, S], shared_down_proj BF16 [S, H] ([in, out]),
         feed_forward.shared_expert_output_norm.scale F32 [H]

Values are random but realistic: every MXFP4 32-block has an e2m1 amax in (3, 6] times a power of two, so the scale
bytes cover 99..126 (real range, u6 B1) with most mass near 118; weight std ~ 1/sqrt(fan_in) elsewhere so activations
stay O(1); residual gate scales straddle 1 (both branches of the S1 coefficient formula); router logits O(1) with a
small DeepSeek-style bias. Deterministic in (seed, tensor name), independent of generation order.
"""
from __future__ import annotations

import json
import shutil
import struct
import zlib
from pathlib import Path

import ml_dtypes
import numpy as np

from ergo_tpu.reference.mxfp import GROUP
from ergo_tpu.synthetic.quantize import quantize_mxfp4

BF16 = ml_dtypes.bfloat16
_ST_DTYPE = {np.dtype(np.float32): "F32", np.dtype(BF16): "BF16", np.dtype(np.uint8): "U8"}
REPO_ROOT = Path(__file__).resolve().parents[2]
TOKENIZER_DIR = REPO_ROOT / "fixtures" / "tokenizer"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "chat_template.jinja",
                   "generation_config.json")
SCALE_MIN, SCALE_MAX = 99, 126     # real scale-byte range (u6 B1)


# ------------------------------------------------------------------------------------------------ geometry / names
def _is_local(cfg: dict, i: int) -> bool:
    return (i + 1) % cfg.get("global_attention_every_n_layers", 4) != 0


def _is_moe(cfg: dict, i: int) -> bool:
    return cfg.get("num_experts", 0) > 0 and i >= cfg.get("num_dense_blocks", 1)


def shard_name(k: int, n: int) -> str:
    """1-based shard file name, real pattern `model-00002-of-00065.safetensors`."""
    return f"model-{k:05d}-of-{n:05d}.safetensors"


def layer_tensor_specs(cfg: dict, i: int) -> dict[str, tuple[str, tuple[int, ...]]]:
    """{name: (safetensors dtype, shape)} of layer i."""
    h, hq, hkv, d = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    p = f"layers.{i}."
    s: dict[str, tuple[str, tuple[int, ...]]] = {}
    for n in ("attention_norm", "post_attention_norm", "ffn_norm", "post_ffn_norm"):
        s[p + n + ".weight"] = ("F32", (h,))
    s[p + "post_attention_residual.scale"] = ("F32", (h,))
    s[p + "post_ffn_residual.scale"] = ("F32", (h,))
    s[p + "attention.wqkv.weight"] = ("BF16", ((hq + 2 * hkv) * d, h))
    s[p + "attention.wo.weight"] = ("BF16", (h, hq * d))
    s[p + "attention.q_norm.weight"] = ("F32", (d,))
    s[p + "attention.k_norm.weight"] = ("F32", (d,))
    if _is_moe(cfg, i):
        e, im, sh = cfg["num_experts"], cfg["moe_intermediate_size"], cfg["shared_intermediate_size"]
        f = p + "feed_forward."
        s[f + "up_proj"] = ("U8", (e, im, h // 2))
        s[f + "up_proj_scale"] = ("U8", (e, im, h // GROUP))
        s[f + "down_proj"] = ("U8", (e, h, im // 2))
        s[f + "down_proj_scale"] = ("U8", (e, h, im // GROUP))
        s[f + "gate_kernel"] = ("BF16", (h, e))
        s[f + "router_bias"] = ("F32", (e,))
        s[f + "expert_output_norm.scale"] = ("F32", (e, h))
        s[f + "shared_up_proj"] = ("BF16", (h, sh))
        s[f + "shared_down_proj"] = ("BF16", (sh, h))
        s[f + "shared_expert_output_norm.scale"] = ("F32", (h,))
    else:
        idn = cfg["first_dense_intermediate_size"]
        s[p + "feed_forward.up.weight"] = ("BF16", (idn, h))
        s[p + "feed_forward.down.weight"] = ("BF16", (h, idn))
    return s


def global_tensor_specs(cfg: dict) -> dict[str, tuple[str, tuple[int, ...]]]:
    v, h = cfg["vocab_size"], cfg["hidden_size"]
    return {"norm.weight": ("F32", (h,)), "output.weight": ("BF16", (v, h)), "tok_embeddings.weight": ("F32", (v, h))}


def tensor_specs(cfg: dict) -> dict[str, tuple[str, tuple[int, ...], int]]:
    """Every checkpoint tensor -> (dtype, shape, 1-based shard index). For the real config this reproduces the real
    index (1,275 names, total_size 625,993,710,592 B; tested)."""
    out = {k: (dt, sh, 1) for k, (dt, sh) in global_tensor_specs(cfg).items()}
    for i in range(cfg["num_hidden_layers"]):
        out.update({k: (dt, sh, i + 2) for k, (dt, sh) in layer_tensor_specs(cfg, i).items()})
    return out


def nbytes_of(dtype: str, shape: tuple[int, ...]) -> int:
    return int(np.prod(shape, dtype=np.int64)) * {"F32": 4, "BF16": 2, "U8": 1}[dtype]


# ------------------------------------------------------------------------------------------------ value generation
def _rng(seed: int, name: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), zlib.crc32(name.encode())]))


def _normal(rng: np.random.Generator, shape, std: float) -> np.ndarray:
    return rng.standard_normal(shape, dtype=np.float32) * np.float32(std)


def _bf16(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, np.float32).astype(BF16)


def synth_expert_weights(rng: np.random.Generator, shape: tuple[int, int, int]) -> np.ndarray:
    """bf16-valued f32 [E, out, in] whose MXFP4 blocks have scale bytes in [99, 126]: each 32-block is a gaussian
    block rescaled to amax in (3, 6] times 2^t, t = row level N(-9, 2) + block jitter N(0, 1.5), rounded and clipped
    to [-28, -1]; block (0, 0, 0) is forced to t = -28 and block (0, 0, 1) to t = -1 so both range ends occur."""
    e, n, k = shape
    nb = k // GROUP
    base = rng.standard_normal((e, n, nb, GROUP), dtype=np.float32)
    amax = np.max(np.abs(base), axis=-1, keepdims=True)
    target = rng.uniform(3.05, 5.95, size=(e, n, nb, 1)).astype(np.float32)
    base *= target / amax
    t = rng.normal(-9.0, 2.0, size=(e, n, 1)) + rng.normal(0.0, 1.5, size=(e, n, nb))
    t = np.clip(np.rint(t), -28, -1).astype(np.int32)
    t[0, 0, 0] = -28
    if nb > 1:
        t[0, 0, 1] = -1
    w = base * np.ldexp(np.float32(1.0), t)[..., None].astype(np.float32)
    # bf16 rounding may push a block amax from (3, 6] to exactly 6 * 2^t at most -> scale stays 127 + t
    return _bf16(w.reshape(e, n, k)).astype(np.float32)


PROFILES = ("default", "stable")


def _gen_tensor(cfg: dict, seed: int, name: str, dtype: str, shape: tuple[int, ...],
                cache: dict[str, np.ndarray], profile: str = "default") -> np.ndarray:
    rng = _rng(seed, name)
    h = cfg["hidden_size"]
    if profile == "stable":
        # Well-conditioned values for end-to-end parity tests (integration, B note 3): residual branch gates well
        # below 1 (branch coeff sigmoid(-1.5) ~ 0.18, the residual is carried ~0.98), so bf16-level differences are
        # damped instead of amplified; router selection dominated by a spread-out bias (gaps 0.6/E) with small
        # token-dependent logits, so top-k near-ties are rare. Same names / dtypes / shapes / MXFP4 packing.
        if name.endswith("_residual.scale"):
            return (rng.normal(-1.5, 0.2, size=shape)).astype(np.float32)
        if name.endswith("router_bias"):
            return rng.permutation(np.linspace(0.0, 0.6, shape[0], dtype=np.float32)).astype(np.float32)
        if name.endswith("gate_kernel"):
            return _bf16(_normal(rng, shape, 0.1 / np.sqrt(shape[0])))
    if name.endswith("_scale") and dtype == "U8":            # produced together with its weight
        return cache.pop(name)
    if name.endswith(("up_proj", "down_proj")) and dtype == "U8":
        w = synth_expert_weights(rng, (shape[0], shape[1], shape[2] * 2))
        packed, scale = quantize_mxfp4(w)
        cache[name + "_scale"] = scale
        return packed
    if name == "tok_embeddings.weight":
        return _normal(rng, shape, 1.0)
    if name == "output.weight":
        return _bf16(_normal(rng, shape, 1.5 / np.sqrt(h)))
    if name.endswith("_residual.scale"):
        return np.clip(rng.normal(1.0, 1.5, size=shape), -4.0, 6.0).astype(np.float32)
    if name.endswith("router_bias"):
        return _normal(rng, shape, 0.05)
    if name.endswith(("expert_output_norm.scale", "shared_expert_output_norm.scale")):
        return (0.5 + _normal(rng, shape, 0.1)).astype(np.float32)
    if name.endswith("norm.weight"):                           # all RMSNorm weights incl. q_norm / k_norm / norm
        return (1.0 + _normal(rng, shape, 0.1)).astype(np.float32)
    if name.endswith("gate_kernel"):                           # [H, E] = [in, out]
        return _bf16(_normal(rng, shape, 1.0 / np.sqrt(shape[0])))
    if name.endswith(("shared_up_proj", "shared_down_proj")):  # [in, out]
        return _bf16(_normal(rng, shape, 1.0 / np.sqrt(shape[0])))
    if dtype == "BF16" and len(shape) == 2:                    # nn.Linear [out, in]: wqkv, wo, dense up/down
        return _bf16(_normal(rng, shape, 1.0 / np.sqrt(shape[1])))
    raise KeyError(f"no generator for {name} {dtype} {shape}")


# ------------------------------------------------------------------------------------------------ safetensors I/O
def header_from_specs(specs: dict[str, tuple[str, tuple[int, ...]]], metadata: dict | None = None) -> dict:
    """safetensors header dict of `write_safetensors` for {name: (dtype, shape)}: sorted names, contiguous offsets
    from 0 (the layout of the real files, e.g. the Ergo-dspark header in tests/fixtures/dspark)."""
    header: dict = {"__metadata__": dict(metadata or {"format": "pt"})}
    off = 0
    for n in sorted(specs):
        dt, shp = specs[n]
        nb = nbytes_of(dt, tuple(shp))
        header[n] = {"dtype": dt, "shape": list(shp), "data_offsets": [off, off + nb]}
        off += nb
    return header


def write_safetensors(path: str | Path, tensors: dict[str, np.ndarray], metadata: dict | None = None) -> int:
    """Minimal safetensors writer (F32 / BF16 via ml_dtypes / U8), tensors in sorted-name order. Returns file size."""
    header = header_from_specs({n: (_ST_DTYPE[a.dtype], tuple(a.shape)) for n, a in tensors.items()}, metadata)
    off = sum(a.nbytes for a in tensors.values())
    names = sorted(tensors)
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for n in names:
            f.write(np.ascontiguousarray(tensors[n]).tobytes())
    return 8 + len(hb) + off


def make_checkpoint(out_dir: str | Path, cfg_dict: dict, seed: int, *, n_shards: int | None = None,
                    profile: str = "default") -> Path:
    """Shard 1 = norm/output/embeddings, shard x+2 = layer x; writes model.safetensors.index.json and config.json
    (and the real tokenizer files when vocab_size == 262144). `n_shards` must be None or num_hidden_layers + 1.
    `profile="stable"` writes a well-conditioned model (damped residual gates, wide router margins) for end-to-end
    parity tests; "default" is the original random model (chaotic under bf16-level perturbations, A note 4)."""
    if profile not in PROFILES:
        raise ValueError(f"profile {profile!r} not in {PROFILES}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_layers = cfg_dict["num_hidden_layers"]
    n = n_layers + 1
    if n_shards is not None and n_shards != n:
        raise ValueError(f"the real layout has num_hidden_layers + 1 = {n} shards, got n_shards={n_shards}")
    specs = tensor_specs(cfg_dict)
    by_shard: dict[int, list[str]] = {}
    for name, (_, _, k) in specs.items():
        by_shard.setdefault(k, []).append(name)
    weight_map: dict[str, str] = {}
    total = 0
    for k in sorted(by_shard):
        cache: dict[str, np.ndarray] = {}
        tensors = {}
        # generate weights before their `_scale` companions
        for name in sorted(by_shard[k], key=lambda s: (s.endswith("_scale") and specs[s][0] == "U8", s)):
            dt, shape, _ = specs[name]
            a = _gen_tensor(cfg_dict, seed, name, dt, shape, cache, profile)
            assert _ST_DTYPE[a.dtype] == dt and tuple(a.shape) == tuple(shape), (name, a.dtype, a.shape)
            tensors[name] = a
            total += a.nbytes
        fname = shard_name(k, n)
        write_safetensors(out / fname, tensors)
        weight_map.update({name: fname for name in tensors})
    index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    (out / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    if cfg_dict["vocab_size"] == 262144:
        for f in TOKENIZER_FILES:
            if (TOKENIZER_DIR / f).exists():
                shutil.copyfile(TOKENIZER_DIR / f, out / f)
    return out


# ------------------------------------------------------------------------------------------------ DSpark draft
# The real `Amazon-FMR/Ergo-dspark` config.json (revision dd6ea892, verbatim; tests/fixtures/dspark/config.json and
# docs/reference/DSPARK-FACTS.md §3). `draft_config_dict` keeps every key and only rescales the geometry.
DSPARK_CONFIG: dict = {
    "architectures": ["DSparkDraftModel"], "attention_bias": False, "attention_dropout": 0.0,
    "auto_map": {"AutoModel": "dspark.DSparkDraftModel"}, "block_size": 8, "bos_token_id": 2,
    "confidence_head_with_markov": True,
    "dflash_config": {"attention_mode": "gqa", "confidence_head_alpha": 1.0, "confidence_head_with_markov": True,
                      "enable_confidence_head": True, "markov_head_type": "vanilla", "markov_rank": 256,
                      "mask_token_id": 4, "projector_type": "dspark", "target_layer_ids": [1, 16, 31, 46, 61]},
    "draft_vocab_size": 262144, "dtype": "bfloat16", "enable_confidence_head": True, "eos_token_id": 1,
    "head_dim": 128, "hidden_act": "silu", "hidden_size": 8192, "initializer_range": 0.02,
    "intermediate_size": 16384, "layer_types": ["sliding_attention"] * 5, "markov_head_type": "vanilla",
    "markov_rank": 256, "max_position_embeddings": 1048576, "max_window_layers": 5, "model_type": "qwen3",
    "num_attention_heads": 64, "num_hidden_layers": 5, "num_key_value_heads": 8, "num_target_layers": 64,
    "pad_token_id": 0, "rms_norm_eps": 1e-12, "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
    "rope_theta": 1000000, "sliding_window": 32768, "tie_word_embeddings": False, "transformers_version": "5.12.1",
    "use_cache": True, "use_sliding_window": True, "vocab_size": 262144,
}
DRAFT_FILE = "model.safetensors"


def default_target_layer_ids(n_target_layers: int, n_taps: int = 5) -> tuple[int, ...]:
    """tpu-inference `_build_target_layer_ids(L, n)` = round(1 + i (L-4)/(n-1)) (s1 §5.1; [1,16,31,46,61] at L=64);
    targets with fewer than n+1 layers tap every layer 1..L-1."""
    if n_target_layers < n_taps + 1:
        return tuple(range(1, n_target_layers))
    ids = tuple(int(round(1 + i * (n_target_layers - 4) / (n_taps - 1))) for i in range(n_taps))
    if not all(0 < a < b < n_target_layers for a, b in zip(ids, ids[1:])):
        raise ValueError(f"no distinct taps for L={n_target_layers}: {ids}")
    return ids


def draft_config_dict(target: dict, *, num_hidden_layers: int = 5, intermediate_size: int | None = None,
                      markov_rank: int | None = None, sliding_window: int = 32768, block_size: int = 8,
                      target_layer_ids: tuple[int, ...] | None = None) -> dict:
    """The real draft config.json with the geometry of `target` (an Ergo HF config dict): hidden / heads / head_dim /
    vocab / num_target_layers follow the target (shared embedding, LM head and RoPE table); intermediate defaults to
    2 H and the Markov rank to max(16, V/1024) (real: 16384 = 2 H, 256 = V/1024)."""
    h, v, L = target["hidden_size"], target["vocab_size"], target["num_hidden_layers"]
    ids = list(target_layer_ids or default_target_layer_ids(L))
    r = int(markov_rank or max(16, v // 1024))
    d = json.loads(json.dumps(DSPARK_CONFIG))
    d.update({"hidden_size": h, "head_dim": target["head_dim"], "num_attention_heads": target["num_attention_heads"],
              "num_key_value_heads": target["num_key_value_heads"], "vocab_size": v, "draft_vocab_size": v,
              "intermediate_size": int(intermediate_size or 2 * h), "num_hidden_layers": num_hidden_layers,
              "layer_types": ["sliding_attention"] * num_hidden_layers, "max_window_layers": num_hidden_layers,
              "num_target_layers": L, "markov_rank": r, "sliding_window": sliding_window, "block_size": block_size,
              "rms_norm_eps": target.get("rms_norm_eps", 1e-12)})
    theta = target.get("rope_theta", 1e6)
    d["rope_theta"] = theta
    d["rope_parameters"] = {"rope_theta": theta, "rope_type": "default"}
    d["dflash_config"].update({"markov_rank": r, "target_layer_ids": ids})
    return d


def draft_tensor_specs(dcfg: dict) -> dict[str, tuple[str, tuple[int, ...]]]:
    """{name: (dtype, shape)} of the draft checkpoint: the 62 real names (s1 §2, verified against the real header in
    tests/fixtures/dspark), all BF16, nn.Linear [out, in]."""
    h, hq, hkv, dh = dcfg["hidden_size"], dcfg["num_attention_heads"], dcfg["num_key_value_heads"], dcfg["head_dim"]
    i_m, v, r = dcfg["intermediate_size"], dcfg["vocab_size"], dcfg["markov_rank"]
    n_taps = len(dcfg["dflash_config"]["target_layer_ids"])
    s: dict[str, tuple[str, tuple[int, ...]]] = {
        "fc.weight": ("BF16", (h, n_taps * h)), "hidden_norm.weight": ("BF16", (h,)), "norm.weight": ("BF16", (h,)),
        "markov_head.markov_w1.weight": ("BF16", (v, r)), "markov_head.markov_w2.weight": ("BF16", (v, r)),
    }
    if dcfg.get("enable_confidence_head", False):
        cin = h + (r if dcfg.get("confidence_head_with_markov", False) else 0)
        s["confidence_head.proj.weight"] = ("BF16", (1, cin))
        s["confidence_head.proj.bias"] = ("BF16", (1,))
    for i in range(dcfg["num_hidden_layers"]):
        p = f"layers.{i}."
        s.update({p + "input_layernorm.weight": ("BF16", (h,)), p + "post_attention_layernorm.weight": ("BF16", (h,)),
                  p + "self_attn.q_proj.weight": ("BF16", (hq * dh, h)),
                  p + "self_attn.k_proj.weight": ("BF16", (hkv * dh, h)),
                  p + "self_attn.v_proj.weight": ("BF16", (hkv * dh, h)),
                  p + "self_attn.o_proj.weight": ("BF16", (h, hq * dh)),
                  p + "self_attn.q_norm.weight": ("BF16", (dh,)), p + "self_attn.k_norm.weight": ("BF16", (dh,)),
                  p + "mlp.gate_proj.weight": ("BF16", (i_m, h)), p + "mlp.up_proj.weight": ("BF16", (i_m, h)),
                  p + "mlp.down_proj.weight": ("BF16", (h, i_m))})
    return s


def _gen_draft_tensor(seed: int, name: str, shape: tuple[int, ...]) -> np.ndarray:
    """BF16 values: RMSNorm weights 1 + N(0, 0.1); Linear weights N(0, 1/fan_in); markov_w1 N(0, 1) (embedding),
    markov_w2 N(0, 1/r) (bias O(1)); confidence bias 0. Deterministic in (seed, name)."""
    rng = _rng(seed, "draft/" + name)
    if name.endswith("norm.weight"):
        return _bf16(1.0 + _normal(rng, shape, 0.1))
    if name == "markov_head.markov_w1.weight":
        return _bf16(_normal(rng, shape, 1.0))
    if name == "confidence_head.proj.bias":
        return _bf16(np.zeros(shape, np.float32))
    if len(shape) == 2:                                        # [out, in] incl. markov_w2 [V, r], confidence [1, in]
        return _bf16(_normal(rng, shape, 1.0 / np.sqrt(shape[1])))
    raise KeyError(f"no generator for draft tensor {name} {shape}")


def make_draft_checkpoint(out_dir: str | Path, dcfg: dict, seed: int) -> Path:
    """Write a DSpark draft in the real repo layout: one `model.safetensors` (sorted names, contiguous), the
    `config.json` and a `SHA256SUMS` over both (as Amazon-FMR/Ergo-dspark). Returns the directory."""
    import hashlib
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    specs = draft_tensor_specs(dcfg)
    tensors = {}
    for name, (dt, shape) in specs.items():
        a = _gen_draft_tensor(seed, name, shape)
        assert _ST_DTYPE[a.dtype] == dt and tuple(a.shape) == tuple(shape), (name, a.dtype, a.shape)
        tensors[name] = a
    write_safetensors(out / DRAFT_FILE, tensors)
    (out / "config.json").write_text(json.dumps(dcfg, indent=2) + "\n", encoding="utf-8", newline="\n")
    lines = [f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}" for f in (DRAFT_FILE, "config.json")]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return out
