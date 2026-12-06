"""Minimal synthetic-checkpoint writer for the loader tests (group E).

Writes the REAL tensor names, dtypes, layouts and MXFP4 byte packing (u8 nibbles + E8M0 scale bytes 99..126), one
safetensors shard per layer (shard 1 = norm/output/embeddings, shard x+2 = layer x), the index and config.json.
Values are random (this is a loader test double, not group A's numerically meaningful TINY checkpoint). Returns the
in-memory state dict used as the oracle.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import ml_dtypes
import numpy as np

from ergo_tpu.config import ModelConfig
from ergo_tpu.loader.layout import expected_shard, expected_tensors

_ST = {"U8": "U8", "BF16": "BF16", "F32": "F32"}


def random_state(cfg_dict: dict, seed: int = 0) -> dict[str, np.ndarray]:
    mcfg = ModelConfig.from_hf(cfg_dict)
    rng = np.random.default_rng(seed)
    out = {}
    for name, (dt, shp) in expected_tensors(mcfg).items():
        n = math.prod(shp)
        if dt == "U8":
            if name.endswith("_scale"):
                a = rng.integers(99, 127, size=n, dtype=np.uint8)
            else:
                a = rng.integers(0, 256, size=n, dtype=np.uint8)
                a[:8] = [0x7F, 0xFF, 0x7F, 0xFF, 0x00, 0x88, 0xF7, 0x7F]   # legal e2m1 pairs incl. +-6
        elif dt == "BF16":
            a = (rng.standard_normal(n, dtype=np.float32) * 0.02).astype(ml_dtypes.bfloat16)
        else:
            if name.endswith("residual.scale"):
                a = rng.uniform(-1.0, 2.0, size=n).astype(np.float32)   # both branches of the coef formula
            else:
                a = (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32)
        out[name] = a.reshape(shp)
    return out


def write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    header, off = {}, 0
    names = sorted(tensors)
    for k in names:
        dt, a = tensors[k]
        nb = a.nbytes
        header[k] = {"dtype": _ST[dt], "shape": list(a.shape), "data_offsets": [off, off + nb]}
        off += nb
    header["__metadata__"] = {"format": "pt"}
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hb)))
        fh.write(hb)
        for k in names:
            fh.write(np.ascontiguousarray(tensors[k][1]).tobytes())


def write_checkpoint(out_dir, cfg_dict: dict, seed: int = 0, state: dict | None = None) -> tuple[Path, dict]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mcfg = ModelConfig.from_hf(cfg_dict)
    exp = expected_tensors(mcfg)
    state = state if state is not None else random_state(cfg_dict, seed)
    n_files = mcfg.num_hidden_layers + 1
    files: dict[str, dict] = {}
    for name, (dt, _) in exp.items():
        files.setdefault(expected_shard(name, n_files), {})[name] = (dt, state[name])
    wmap, total = {}, 0
    for f, ts in sorted(files.items()):
        write_safetensors(out / f, ts)
        for k, (_, a) in ts.items():
            wmap[k] = f
            total += a.nbytes
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(wmap.items()))}, indent=2))
    (out / "config.json").write_text(json.dumps(cfg_dict, indent=2))
    return out, state
