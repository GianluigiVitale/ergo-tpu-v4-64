"""TPU (v4) lowering of both Pallas attention kernels at production shapes from the CPU host (Pallas -> Mosaic MLIR
emission only: the Mosaic layout / compile passes run inside libtpu and are not checked; nor is VMEM), VMEM estimates, and the gate scripts in --cpu-smoke mode (group D)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from ergo_tpu.kernels.attention import configs
from ergo_tpu.kernels.attention.decode import flash_decode_global
from ergo_tpu.kernels.attention.prefill import flash_prefill_global

ROOT = Path(__file__).resolve().parents[3]
SD = jax.ShapeDtypeStruct


def _v4_mesh():
    try:
        from jax._src import mesh as mesh_lib
        dev = mesh_lib.AbstractDevice(device_kind="TPU v4", num_cores=1, platform="tpu")
        return jax.sharding.use_abstract_mesh(jax.sharding.AbstractMesh((1,), ("x",), abstract_device=dev))
    except Exception as e:  # pragma: no cover - private API drift
        pytest.skip(f"abstract TPU device unavailable: {e}")


@pytest.mark.parametrize("bkv", [1024, 2048])
def test_decode_lowers_for_tpu_v4(bkv):
    D, b, B, S = 128, 16, 16, 32768
    f = jax.jit(lambda q, k, v, l, n: flash_decode_global(q, k, v, l, n, scale=D ** -0.5, bkv=bkv))
    with _v4_mesh():
        low = f.trace(SD((b, 2, D), jnp.bfloat16), SD((B, S, D), jnp.bfloat16), SD((B, S, D), jnp.bfloat16),
                      SD((b,), jnp.int32), SD((b,), jnp.int32)).lower(lowering_platforms=("tpu",))
    assert "tpu_custom_call" in low.as_text()


@pytest.mark.parametrize("cp", [1024, 256])
def test_prefill_lowers_for_tpu_v4(cp):
    D, S = 128, 32768
    f = jax.jit(lambda q, k, v, s: flash_prefill_global(q, k, v, s, scale=D ** -0.5, bq=128, bkv=512))
    with _v4_mesh():
        low = f.trace(SD((cp, 2, D), jnp.bfloat16), SD((S, D), jnp.bfloat16), SD((S, D), jnp.bfloat16),
                      SD((), jnp.int32)).lower(lowering_platforms=("tpu",))
    assert "tpu_custom_call" in low.as_text()


def test_vmem_estimates():
    rep = configs.production_report()
    assert all(v["ok"] for v in rep.values()), rep
    assert 1.0e6 < configs.vmem_estimate_decode(1024, 128, 2) < 1.3e6          # DESIGN §5.2: ~1.1 MB
    assert 1.1e6 < configs.vmem_estimate_prefill(128, 512, 128) < 1.5e6        # DESIGN §5.2: ~1.2 MB


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "tpu" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gate_attention_cpu_smoke():
    res = _load("gate_attention").run(cpu_smoke=True)
    assert res["pass"], [r for r in res["results"] if not r["pass"]]
    assert len(res["results"]) >= 20


def test_gate_cache_write_cpu_smoke():
    for mesh_shape in ((8, 4), (32, 1)):
        res = _load("gate_cache_write").run(cpu_smoke=True, steps=64, mesh_shape=mesh_shape)
        assert res["pass"] and res["chips_checked"] == 32, res
