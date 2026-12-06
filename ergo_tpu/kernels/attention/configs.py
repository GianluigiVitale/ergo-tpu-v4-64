"""Production attention block sizes and VMEM estimates (group D, DESIGN §5.2).

Estimates count the double-buffered pipeline blocks, the f32 scratch (m, l lane-broadcast to 128, acc) and the f32
score/probability temporaries of one grid step. Mosaic's real use is typically 2-3x the declared blocks (prior GLM engine
lesson): keep every estimate < 16 MiB / 3 per TensorCore. All numbers [E] until the L1 attention gate measures them.
"""
from __future__ import annotations

DECODE_BLOCK_KV = 1024
PREFILL_BLOCK_KV = 512
PREFILL_BLOCK_Q = 128
VMEM_PER_CORE = 16 * 1024 * 1024
LANES = 128


def _round_up(x: int, m: int) -> int:
    return -(-x // m) * m


def vmem_estimate_decode(bkv: int, head_dim: int, q_rows: int = 8) -> int:
    """Bytes of VMEM for one flash-decode grid step (q rows = G padded to 8)."""
    gp = _round_up(q_rows, 8)
    q = 2 * gp * head_dim * 2                 # bf16, double-buffered
    kv = 2 * 2 * bkv * head_dim * 2           # k and v, bf16, double-buffered
    out = 2 * gp * head_dim * 2
    scratch = 2 * gp * LANES * 4 + gp * head_dim * 4
    temps = 2 * gp * bkv * 4                  # s and p in f32
    return q + kv + out + scratch + temps


def vmem_estimate_prefill(bq: int, bkv: int, head_dim: int) -> int:
    """Bytes of VMEM for one flash-prefill grid step."""
    q = 2 * bq * head_dim * 2
    kv = 2 * 2 * bkv * head_dim * 2
    out = 2 * bq * head_dim * 2
    scratch = 2 * bq * LANES * 4 + bq * head_dim * 4
    temps = 2 * bq * bkv * 4
    return q + kv + out + scratch + temps


def production_report(head_dim: int = 128, q_per_chip: int = 2) -> dict[str, dict]:
    """VMEM estimates of the production configs (printed by scripts/tpu/gate_attention.py)."""
    rep = {}
    for bkv in (DECODE_BLOCK_KV, 2048):
        v = vmem_estimate_decode(bkv, head_dim, q_per_chip)
        rep[f"decode_bkv{bkv}"] = {"bytes": v, "ok": v < VMEM_PER_CORE // 3}
    v = vmem_estimate_prefill(PREFILL_BLOCK_Q, PREFILL_BLOCK_KV, head_dim)
    rep[f"prefill_bq{PREFILL_BLOCK_Q}_bkv{PREFILL_BLOCK_KV}"] = {"bytes": v, "ok": v < VMEM_PER_CORE // 3}
    return rep


__all__ = ["DECODE_BLOCK_KV", "PREFILL_BLOCK_KV", "PREFILL_BLOCK_Q", "vmem_estimate_decode",
           "vmem_estimate_prefill", "production_report"]
