"""Placement table: checkpoint tensor -> device target / spec / chip-block source slices (group E, DESIGN §3.2).
Must agree with model.weights.weight_specs (tests/model/test_layout_agreement.py, tests/loader/test_index_layout.py).

Every source tensor is viewed as a 2-D byte matrix `[prod(shape[:-1]), shape[-1]]`; a chip block (`Sel`) is a list of
row ranges of that matrix plus one column range of the last dim, packed densely in order. This one representation
covers every rule of the §3.2 table (row slices, column slices, the wqkv row gather, the expert N-split rows and the
expert K-split byte columns), so the plan (byte ranges) and the in-memory path (numpy slicing) share it.

Targets are leaf paths of `ErgoWeights` (`"layers.3.attn.wqkv"`, `"embed"`, ...). Routed experts are loaded as raw u8
targets `layers.x.ffn.{up,down}.raw_{weight,scale}` and repacked on device into `PackedMxfp4` (DESIGN §7.3).
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any

from ergo_tpu.config import CHIP, EXPERT, FEATURE, Config, ModelConfig

GLOBAL_GROUP = -1


@dataclasses.dataclass(frozen=True)
class Sel:
    rows: tuple[tuple[int, int], ...]     # row ranges [r0, r1) of the 2-D view
    col0: int                             # element columns [col0, col1) of the last dim
    col1: int
    shape: tuple[int, ...]                # block shape before the host transform


@dataclasses.dataclass(frozen=True)
class Leaf:
    target: str                           # ErgoWeights leaf path (or a raw expert target)
    source: str | None                    # checkpoint tensor name (None: derived, e.g. rope tables)
    src_dtype: str                        # "U8" | "BF16" | "F32"
    src_shape: tuple[int, ...]
    kind: str                             # rep | rows | cols | qkv | exp_rows | exp_cols | derived
    placement: str                        # "chip" (P(CHIP) + leading C dim) | "rep" (P()) | "expert" (raw u8)
    spec: tuple                           # PartitionSpec entries (as in model.weights: P(CHIP), P(), ...)
    global_shape: tuple[int, ...]
    dtype: str                            # device numpy dtype: float32 | bfloat16 | uint8
    transform: str = "none"               # none | transpose | res_bc | res_rc | rope_cos | rope_sin
    group: int = GLOBAL_GROUP             # layer index, -1 for globals

    @property
    def local_shape(self) -> tuple[int, ...]:
        """Shape of one device's block after the transform (what is device_put)."""
        if self.placement == "rep":
            return self.global_shape
        if self.placement == "chip":
            return (1,) + self.global_shape[1:]
        raise ValueError("expert leaves: use Layout.select(...).shape")


def _model(cfg) -> tuple[ModelConfig, int]:
    if isinstance(cfg, Config):
        return cfg.model, cfg.num_layers
    if isinstance(cfg, ModelConfig):
        return cfg, cfg.num_hidden_layers
    raise TypeError(f"expected Config or ModelConfig, got {type(cfg).__name__}")


def expected_tensors(cfg) -> dict[str, tuple[str, tuple[int, ...]]]:
    """name -> (dtype, shape) for every checkpoint tensor of the loaded layers (real model: 1,275 tensors).
    The stored shared-expert shapes follow `runtime.shared_expert_layout` ([in, out] by default; identical for the
    real model, whose shared tensors are square)."""
    m, L = _model(cfg)
    out_in = isinstance(cfg, Config) and cfg.runtime.shared_expert_layout == "out_in"
    H, D, Hq, Hkv, V = m.hidden_size, m.head_dim, m.num_attention_heads, m.num_key_value_heads, m.vocab_size
    E, I, S, Id = m.num_experts, m.moe_intermediate_size, m.shared_intermediate_size, m.first_dense_intermediate_size
    out: dict[str, tuple[str, tuple[int, ...]]] = {
        "tok_embeddings.weight": ("F32", (V, H)),
        "output.weight": ("BF16", (V, H)),
        "norm.weight": ("F32", (H,)),
    }
    for x in range(L):
        p = f"layers.{x}."
        out[p + "attention.wqkv.weight"] = ("BF16", (Hq * D + 2 * Hkv * D, H))
        out[p + "attention.wo.weight"] = ("BF16", (H, Hq * D))
        out[p + "attention.q_norm.weight"] = ("F32", (D,))
        out[p + "attention.k_norm.weight"] = ("F32", (D,))
        for n in ("attention_norm", "post_attention_norm", "ffn_norm", "post_ffn_norm"):
            out[p + n + ".weight"] = ("F32", (H,))
        out[p + "post_attention_residual.scale"] = ("F32", (H,))
        out[p + "post_ffn_residual.scale"] = ("F32", (H,))
        if m.is_moe(x):
            f = p + "feed_forward."
            out[f + "up_proj"] = ("U8", (E, I, H // 2))
            out[f + "up_proj_scale"] = ("U8", (E, I, H // 32))
            out[f + "down_proj"] = ("U8", (E, H, I // 2))
            out[f + "down_proj_scale"] = ("U8", (E, H, I // 32))
            out[f + "gate_kernel"] = ("BF16", (H, E))
            out[f + "router_bias"] = ("F32", (E,))
            out[f + "expert_output_norm.scale"] = ("F32", (E, H))
            out[f + "shared_up_proj"] = ("BF16", (S, H) if out_in else (H, S))
            out[f + "shared_down_proj"] = ("BF16", (H, S) if out_in else (S, H))
            out[f + "shared_expert_output_norm.scale"] = ("F32", (H,))
        else:
            out[p + "feed_forward.up.weight"] = ("BF16", (Id, H))
            out[p + "feed_forward.down.weight"] = ("BF16", (H, Id))
    return out


def expected_shard(name: str, n_files: int) -> str:
    """Real shard rule (u6 B2): shard 1 = norm/output/embeddings, shard x+2 = layer x."""
    k = int(name.split(".")[1]) + 2 if name.startswith("layers.") else 1
    return f"model-{k:05d}-of-{n_files:05d}.safetensors"


_NPDT = {"U8": "uint8", "BF16": "bfloat16", "F32": "float32"}


class Layout:
    """The §3.2 table for one Config (mesh shape, num_layers_override, shared_expert_layout, expert_placement)."""

    _placement = None                     # ergo_tpu.placement.Placement (runtime.expert_placement) or None

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        if cfg.runtime.expert_placement:
            from ergo_tpu.placement import load_placement
            self._placement = load_placement(cfg.runtime.expert_placement)
        m = cfg.model
        self.me, self.mf, self.C = cfg.me, cfg.mf, cfg.chips
        H, D, Hq, Hkv = m.hidden_size, m.head_dim, m.num_attention_heads, m.num_key_value_heads
        E, I, S, Id, V = (m.num_experts, m.moe_intermediate_size, m.shared_intermediate_size,
                          m.first_dense_intermediate_size, m.vocab_size)
        C, me, mf = self.C, self.me, self.mf
        G = Hq // C

        def req(cond, msg):
            if not cond:
                raise ValueError(f"layout {cfg.runtime.mesh_shape}: {msg}")

        req(Hq % C == 0 and G >= 1, "Hq % C")
        req(V % C == 0, "V % C")
        req(Id % C == 0, "I_d % C")
        req(S % C == 0, "S_sh % C")
        req(E % me == 0, "E % ME")
        req(I % mf == 0 and (I // mf) % 32 == 0, "I % MF and I_f % 32 (whole scale columns per chip)")
        req(H % 32 == 0, "H % 32")
        exp = expected_tensors(cfg)
        self.expected = exp
        leaves: list[Leaf] = []
        CHIP_SPEC = (CHIP,)

        def add(target, source, kind, placement, spec, gshape, transform="none", group=GLOBAL_GROUP, dtype=None):
            sd, ss = exp[source] if source else ("F32", ())
            leaves.append(Leaf(target, source, sd, ss, kind, placement, tuple(spec), tuple(gshape),
                               dtype or _NPDT[sd], transform, group))

        add("embed", "tok_embeddings.weight", "rows", "chip", CHIP_SPEC, (C, V // C, H))
        add("lm_head", "output.weight", "rows", "chip", CHIP_SPEC, (C, V // C, H))
        add("final_norm", "norm.weight", "rep", "rep", (), (H,))
        smax = cfg.runtime.max_seq
        add("rope_cos", None, "derived", "rep", (), (smax, D // 2), "rope_cos", dtype="float32")
        add("rope_sin", None, "derived", "rep", (), (smax, D // 2), "rope_sin", dtype="float32")
        out_in = cfg.runtime.shared_expert_layout == "out_in"
        for x in range(cfg.num_layers):
            p, t = f"layers.{x}.", f"layers.{x}."
            add(t + "attn.wqkv", p + "attention.wqkv.weight", "qkv", "chip", CHIP_SPEC,
                (C, G * D + 2 * D, H), group=x)
            add(t + "attn.wo", p + "attention.wo.weight", "cols", "chip", CHIP_SPEC,
                (C, H, G * D), group=x)
            add(t + "attn.q_norm", p + "attention.q_norm.weight", "rep", "rep", (), (D,), group=x)
            add(t + "attn.k_norm", p + "attention.k_norm.weight", "rep", "rep", (), (D,), group=x)
            for n in ("attention_norm", "post_attention_norm", "ffn_norm", "post_ffn_norm"):
                add(t + "norms." + n, p + n + ".weight", "rep", "rep", (), (H,), group=x)
            for short, src in (("attn", "post_attention_residual.scale"), ("ffn", "post_ffn_residual.scale")):
                add(t + f"norms.{short}_bc", p + src, "rep", "rep", (), (H,), "res_bc", group=x)
                add(t + f"norms.{short}_rc", p + src, "rep", "rep", (), (H,), "res_rc", group=x)
            f = p + "feed_forward."
            if m.is_moe(x):
                add(t + "ffn.gate_kernel", f + "gate_kernel", "rep", "rep", (), (H, E), group=x)
                add(t + "ffn.router_bias", f + "router_bias", "rep", "rep", (), (E,), group=x)
                Es = me * self.slots_per_row(x)          # physical slots (E; + ME*X hot-expert replica slots)
                add(t + "ffn.up.raw_weight", f + "up_proj", "exp_rows", "expert", (EXPERT, FEATURE, None),
                    (Es, I, H // 2), group=x)
                add(t + "ffn.up.raw_scale", f + "up_proj_scale", "exp_rows", "expert", (EXPERT, FEATURE, None),
                    (Es, I, H // 32), group=x)
                add(t + "ffn.down.raw_weight", f + "down_proj", "exp_cols", "expert", (EXPERT, None, FEATURE),
                    (Es, H, I // 2), group=x)
                add(t + "ffn.down.raw_scale", f + "down_proj_scale", "exp_cols", "expert", (EXPERT, None, FEATURE),
                    (Es, H, I // 32), group=x)
                add(t + "ffn.expert_norm", f + "expert_output_norm.scale", "rep", "rep", (), (E, H),
                    group=x)
                if out_in:   # stored [S(out), H(in)] / [H(out), S(in)]: slice, then transpose on the host
                    add(t + "ffn.shared_up", f + "shared_up_proj", "rows", "chip", CHIP_SPEC,
                        (C, H, S // C), "transpose", group=x)
                    add(t + "ffn.shared_down", f + "shared_down_proj", "cols", "chip", CHIP_SPEC,
                        (C, S // C, H), "transpose", group=x)
                else:
                    add(t + "ffn.shared_up", f + "shared_up_proj", "cols", "chip", CHIP_SPEC,
                        (C, H, S // C), group=x)
                    add(t + "ffn.shared_down", f + "shared_down_proj", "rows", "chip", CHIP_SPEC,
                        (C, S // C, H), group=x)
                add(t + "ffn.shared_norm", f + "shared_expert_output_norm.scale", "rep", "rep", (), (H,),
                    group=x)
            else:
                add(t + "ffn.up", f + "up.weight", "rows", "chip", CHIP_SPEC, (C, Id // C, H),
                    group=x)
                add(t + "ffn.down", f + "down.weight", "cols", "chip", CHIP_SPEC, (C, H, Id // C),
                    group=x)
        self.leaves: tuple[Leaf, ...] = tuple(leaves)
        self.by_target = {lf.target: lf for lf in self.leaves}
        self.groups = (GLOBAL_GROUP,) + tuple(range(cfg.num_layers))

    # ---- queries
    def slots_per_row(self, layer: int) -> int:
        """Expert slots per row of `layer` (E_loc, + X with hot-expert replicas)."""
        el = self.cfg.model.num_experts // self.me
        return el if self._placement is None else self._placement.slots_per_row(layer)

    def chips(self) -> list[tuple[int, int]]:
        return [(e, f) for e in range(self.me) for f in range(self.mf)]

    def leaves_of_group(self, g: int) -> list[Leaf]:
        return [lf for lf in self.leaves if lf.group == g]

    def sources(self) -> set[str]:
        return {lf.source for lf in self.leaves if lf.source}

    def select(self, leaf: Leaf, chip: tuple[int, int]) -> Sel:
        """Source rows/cols of the block that chip (e, f) receives (DESIGN §3.2)."""
        e, f = chip
        c = e * self.mf + f
        shp = leaf.src_shape
        k = leaf.kind
        if k == "derived":
            raise ValueError(f"{leaf.target} is derived (no source)")
        last = shp[-1] if shp else 1
        nrows = math.prod(shp[:-1]) if len(shp) > 1 else 1
        if k == "rep":
            return Sel(((0, nrows),), 0, last, shp)
        if k == "rows":
            n = shp[0] // self.C
            return Sel(((c * n, (c + 1) * n),), 0, last, (n,) + shp[1:])
        if k == "cols":
            n = last // self.C
            return Sel(((0, nrows),), c * n, (c + 1) * n, shp[:-1] + (n,))
        if k == "qkv":
            m = self.cfg.model
            D, Hq, Hkv = m.head_dim, m.num_attention_heads, m.num_key_value_heads
            G = Hq // self.C
            kv = self.cfg.kv_head_of_chip(c)
            rows = ((c * G * D, (c + 1) * G * D), (Hq * D + kv * D, Hq * D + (kv + 1) * D),
                    (Hq * D + Hkv * D + kv * D, Hq * D + Hkv * D + (kv + 1) * D))
            return Sel(rows, 0, last, (G * D + 2 * D, last))
        E, N, Kb = shp
        el = E // self.me
        # expert_placement: the source experts of row e's slots (None = identity: the production byte ranges); with
        # hot-expert replicas row e has el + X slots, the copies read the SAME source ranges as their primary
        se = self._placement.slot_source(leaf.group) if self._placement is not None else None
        if se is not None:
            el = self._placement.slots_per_row(leaf.group)
        experts = range(e * el, (e + 1) * el) if se is None else [int(x) for x in se[e * el:(e + 1) * el]]
        if k == "exp_rows":                   # up: experts of row e, N rows of feature slice f, all K bytes
            nf = N // self.mf
            rows = tuple((j * N + f * nf, j * N + (f + 1) * nf) for j in experts)
            return Sel(rows, 0, Kb, (el, nf, Kb))
        if k == "exp_cols":                   # down: experts of row e, all N rows, K byte columns of slice f
            kf = Kb // self.mf
            if se is None:
                return Sel(((e * el * N, (e + 1) * el * N),), f * kf, (f + 1) * kf, (el, N, kf))
            return Sel(tuple((j * N, (j + 1) * N) for j in experts), f * kf, (f + 1) * kf, (el, N, kf))
        raise ValueError(f"unknown kind {k}")

    def device_local_shape(self, leaf: Leaf, chip: tuple[int, int] = (0, 0)) -> tuple[int, ...]:
        if leaf.placement == "expert":
            return self.select(leaf, chip).shape
        return leaf.local_shape


def build_layout(cfg) -> Layout:
    """Layout object: for every tensor and chip (e, f) the target leaf path, source slices and host transform."""
    return Layout(cfg)


# ------------------------------------------------------------------------------------------------ DSpark draft
# SPEC-DECODE §1 table. leaf -> (checkpoint name suffix, kind); must agree with model.draft_weights.LAYER_LEAVES /
# GLOBAL_LEAVES (tests/spec/test_draft_load.py). Targets are "draft.<leaf>" / "draft.layers.<i>.<leaf>".
DRAFT_LAYER_LEAVES = {
    "wq": ("self_attn.q_proj.weight", "rows"), "wk": ("self_attn.k_proj.weight", "kv_rows"),
    "wv": ("self_attn.v_proj.weight", "kv_rows"), "wo": ("self_attn.o_proj.weight", "cols"),
    "q_norm": ("self_attn.q_norm.weight", "rep"), "k_norm": ("self_attn.k_norm.weight", "rep"),
    "input_norm": ("input_layernorm.weight", "rep"), "post_attn_norm": ("post_attention_layernorm.weight", "rep"),
    "gate": ("mlp.gate_proj.weight", "rows"), "up": ("mlp.up_proj.weight", "rows"),
    "down": ("mlp.down_proj.weight", "cols"),
}
DRAFT_GLOBAL_LEAVES = {
    "fc": ("fc.weight", "rows"), "hidden_norm": ("hidden_norm.weight", "rep"), "norm": ("norm.weight", "rep"),
    "markov_w1": ("markov_head.markov_w1.weight", "rows"), "markov_w2": ("markov_head.markov_w2.weight", "rows"),
}


def draft_expected_tensors(cfg: Config) -> dict[str, tuple[str, tuple[int, ...]]]:
    """name -> (dtype, shape) of every tensor of the draft checkpoint (62 for Ergo-dspark: s1 §2, the real header in
    tests/fixtures/dspark), incl. the confidence head the engine does not load."""
    d = cfg.draft
    if d is None:
        raise ValueError("cfg.draft is None")
    H, Hq, Hkv, D, I, V, r = (d.hidden_size, d.num_attention_heads, d.num_key_value_heads, d.head_dim,
                              d.intermediate_size, d.vocab_size, d.markov_rank)
    out: dict[str, tuple[str, tuple[int, ...]]] = {
        "fc.weight": ("BF16", (H, len(d.target_layer_ids) * cfg.model.hidden_size)),
        "hidden_norm.weight": ("BF16", (H,)), "norm.weight": ("BF16", (H,)),
        "markov_head.markov_w1.weight": ("BF16", (V, r)), "markov_head.markov_w2.weight": ("BF16", (V, r)),
    }
    if d.enable_confidence_head:
        out["confidence_head.proj.weight"] = ("BF16", (1, H + (r if d.confidence_head_with_markov else 0)))
        out["confidence_head.proj.bias"] = ("BF16", (1,))
    shapes = {"self_attn.q_proj.weight": (Hq * D, H), "self_attn.k_proj.weight": (Hkv * D, H),
              "self_attn.v_proj.weight": (Hkv * D, H), "self_attn.o_proj.weight": (H, Hq * D),
              "self_attn.q_norm.weight": (D,), "self_attn.k_norm.weight": (D,), "input_layernorm.weight": (H,),
              "post_attention_layernorm.weight": (H,), "mlp.gate_proj.weight": (I, H), "mlp.up_proj.weight": (I, H),
              "mlp.down_proj.weight": (H, I)}
    for i in range(d.num_hidden_layers):
        out.update({f"layers.{i}.{k}": ("BF16", s) for k, s in shapes.items()})
    return out


class DraftLayout(Layout):
    """The SPEC-DECODE §1 table of the draft, with the target Layout interface (leaves / select / groups), so the
    target plan / read / convert / assemble code loads it unchanged. Groups: -1 (fc, norms, Markov), 0..n-1 layers."""

    def __init__(self, cfg: Config) -> None:      # noqa: D107 - the target table is not built
        self.cfg = cfg
        d = cfg.draft
        if d is None:
            raise ValueError("DraftLayout needs cfg.draft")
        self.me, self.mf, self.C = cfg.me, cfg.mf, cfg.chips
        C = self.C

        def req(cond, msg):
            if not cond:
                raise ValueError(f"draft layout {cfg.runtime.mesh_shape}: {msg}")

        req(d.num_attention_heads % C == 0, "draft Hq % C")
        req(d.hidden_size % C == 0 and d.intermediate_size % C == 0 and d.vocab_size % C == 0,
            "draft H, I, V % C")
        exp = draft_expected_tensors(cfg)
        self.expected = exp
        g = cfg.draft_q_per_chip
        H, D, I, V, r = d.hidden_size, d.head_dim, d.intermediate_size, d.vocab_size, d.markov_rank
        gshape = {"fc": (C, H // C, len(d.target_layer_ids) * cfg.model.hidden_size), "hidden_norm": (H,),
                  "norm": (H,), "markov_w1": (C, V // C, r), "markov_w2": (C, V // C, r), "wq": (C, g * D, H),
                  "wk": (C, D, H), "wv": (C, D, H), "wo": (C, H, g * D), "q_norm": (D,), "k_norm": (D,),
                  "input_norm": (H,), "post_attn_norm": (H,), "gate": (C, I // C, H), "up": (C, I // C, H),
                  "down": (C, H, I // C)}
        leaves: list[Leaf] = []

        def add(target, source, kind, gs, group):
            sd, ss = exp[source]
            chip = kind != "rep"
            leaves.append(Leaf(target, source, sd, ss, kind, "chip" if chip else "rep", (CHIP,) if chip else (),
                               tuple(gs), _NPDT[sd], "none", group))

        for n, (src, kind) in DRAFT_GLOBAL_LEAVES.items():
            add("draft." + n, src, kind, gshape[n], GLOBAL_GROUP)
        for i in range(d.num_hidden_layers):
            for n, (src, kind) in DRAFT_LAYER_LEAVES.items():
                add(f"draft.layers.{i}.{n}", f"layers.{i}.{src}", kind, gshape[n], i)
        self.leaves = tuple(leaves)
        self.by_target = {lf.target: lf for lf in self.leaves}
        self.groups = (GLOBAL_GROUP,) + tuple(range(d.num_hidden_layers))

    def select(self, leaf: Leaf, chip: tuple[int, int]) -> Sel:
        if leaf.kind == "kv_rows":                # the D rows of the chip's kv head
            e, f = chip
            kv = self.cfg.draft_kv_head_of_chip(e * self.mf + f)
            D = self.cfg.draft.head_dim
            return Sel(((kv * D, (kv + 1) * D),), 0, leaf.src_shape[-1], (D, leaf.src_shape[-1]))
        if leaf.kind not in ("rep", "rows", "cols"):
            raise ValueError(f"draft leaf {leaf.target}: unknown kind {leaf.kind}")
        return super().select(leaf, chip)


def build_draft_layout(cfg: Config) -> DraftLayout:
    return DraftLayout(cfg)


def partition_spec(spec: tuple) -> Any:
    from jax.sharding import PartitionSpec
    return PartitionSpec(*spec)


__all__ = ["Sel", "Leaf", "Layout", "build_layout", "expected_tensors", "expected_shard", "partition_spec",
           "GLOBAL_GROUP", "DraftLayout", "build_draft_layout", "draft_expected_tensors", "DRAFT_LAYER_LEAVES",
           "DRAFT_GLOBAL_LEAVES"]
