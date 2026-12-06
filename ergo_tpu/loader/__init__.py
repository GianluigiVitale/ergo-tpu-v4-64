"""Group E: checkpoint loader (GCS ranged reads + local files) (DESIGN §3.2, §7). Imports config, numerics,
kernels.mxfp4.format, model.weights only.

Entry points: `load_weights(cfg, mesh, source)`, `load_from_state_dict(cfg, mesh, state)`, `open_tensor_source(spec)`,
`read_index(source)`, `build_layout(cfg)`, `plan_host(...)`. Submodules are imported lazily so that `loader.source`
(used by the reference stream oracle) does not pull in JAX.
"""
from __future__ import annotations

_LAZY = {
    "load_weights": "load", "load_from_state_dict": "load", "LoadError": "load",
    "open_tensor_source": "source", "open_byte_source": "source", "LocalFileSource": "source",
    "GcsSource": "source", "TensorInfo": "safetensors_index", "read_index": "safetensors_index",
    "build_layout": "layout", "expected_tensors": "layout", "plan_host": "plan", "plan_summary": "plan",
    "VerifyError": "verify", "ShmCache": "shm_cache", "read_single": "safetensors_index",
    "load_draft_weights": "draft", "draft_from_state_dict": "draft", "DraftLayout": "layout",
    "plan_draft_host": "plan",
}


def __getattr__(name):
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(name)
    import importlib
    return getattr(importlib.import_module(f"{__name__}.{mod}"), name)


__all__ = sorted(_LAZY)
