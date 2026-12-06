"""Real-size TPU v4 lowering from the CPU host (integration): the whole engine programs (F) with B's forward, C's MXFP4
kernel and D's attention kernels at the real dims (hidden 8192, 256 experts, vocab 262144, (8,4) mesh), abstract
shapes only. Pallas -> Mosaic MLIR emission and shapes ONLY: the Mosaic layout / compile passes (inside libtpu) are
not run, so TPU compile, VMEM fit and timings stay untested until the pod (rung L1a: aot_compile_kernels.py)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "tpu" / "lower_real.py"


def _mod():
    spec = importlib.util.spec_from_file_location("lower_real", _SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


GLUE_OFF = {"mxfp8_input_kernel": False, "moe_row_gather": False, "sampler_one_sort": False, "plan_slots_kernel": False}


# Mosaic calls: 3 MoE layers x (up, down) + 1 global attention = 7 (the old path, glue-bundle flags off). The bundle
# defaults (ON since 2026-12-04) add per MoE layer the up-GEMM input qdq kernel (decode and prefill) and, in decode,
# the plan_slots SMEM kernel + 2 row gathers (expert_norm take, C2 payload): decode 7 + 3 x 4 = 19, prefill 7 + 3 = 10.
@pytest.mark.slow
@pytest.mark.parametrize("program,n,over,calls", [("decode", 1, {}, 19), ("decode", 16, {}, 19),
                                                  ("prefill", 1024, {}, 10), ("decode", 1, GLUE_OFF, 7)])
def test_real_programs_lower_for_tpu_v4(program, n, over, calls):
    m = _mod()
    cfg = m.real_cfg(4, **over)    # layers 0 dense, 1-2 MoE local, 3 MoE global: every layer kind
    r = m.lower_tpu(cfg, program, n)
    print(r)
    assert r["ok"] and r["mosaic_calls"] == calls


@pytest.mark.slow
def test_real_decode_cpu_memory_matches_hbm_report():
    m = _mod()
    cfg = m.real_cfg(4)
    mem = m.cpu_memory(cfg, "decode", 1)
    rep = cfg.hbm_report()
    print(mem, rep)
    assert mem["available"]
    # per-device arguments = weights + KV cache + rope table (+ the [B] state vectors and sampler consts, < 1 MB)
    want = rep["weights_total"] + rep["rope_table"] + rep["kv_local"] + rep["kv_global"]
    assert 0 <= mem["argument_size_in_bytes"] - want < 1 << 20, (mem, want)
