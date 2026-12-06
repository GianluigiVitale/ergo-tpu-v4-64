"""serve-checksum through worker.main on TINY (CPU, 32 devices): run 1 (bench, --weight-checksum write) baselines the
per-rank golden; run 2 (serve, explicit auto, uvicorn stubbed) matches it across launches and reaches the
server; run 3 (serve, a routed-expert shard corrupted after load_weights) refuses READY: worker_error,
receipt status "mismatch", no compile_watch_at_ready, uvicorn never reached. Review fixes: serve WITHOUT the flag is
off (no receipt entry, no checksum work); a check that fails for another reason in auto (status "error", alarm) still
reaches the server."""
from __future__ import annotations

import json
import sys
import types

import jax
import numpy as np
import pytest

from ergo_tpu.loader import weight_checksum as WC
from ergo_tpu.runtime import compile as cmp
from ergo_tpu.runtime import worker


def _run(tmp_path, monkeypatch, *, run_id: str, mode: str, wc=None):
    from ergo_tpu.runtime import mesh as mesh_mod
    from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
    from ergo_tpu.synthetic.make_ckpt import make_checkpoint
    from tests.integration.e2e_parity import kernels
    from tests.runtime.conftest import fake_mesh, tiny_cfg

    cfg_d = dict(TINY, num_hidden_layers=2, shared_intermediate_size=TINY["hidden_size"])
    ck = tmp_path / "ckpt"
    if not ck.exists():
        make_checkpoint(ck, cfg_d, seed=0, profile="stable")
    rt = dict(TINY_RUNTIME, kernels=kernels("xla"))
    rt = {k: list(v) if isinstance(v, tuple) else v for k, v in rt.items()}
    run_dir = tmp_path / run_id
    model = {"source": f"local:{ck}", "config": cfg_d, "verify": "standard"}
    if wc is not None:
        model["weight_checksum"] = wc
    run = {"run_id": run_id, "mode": mode, "num_processes": 1, "model": model, "runtime": rt,
           "paths": {"root": str(tmp_path), "run_dir": str(run_dir), "compile_cache": ""},
           "bench": {"prompt_len": 20, "max_new_tokens": 4, "concurrency": 1, "requests": 1, "seed": 3}}
    p = tmp_path / f"{run_id}.json"
    p.write_text(json.dumps(run), encoding="utf-8")
    monkeypatch.setenv("ERGO_PROCESS_ID", "0")
    monkeypatch.delenv("ERGO_ARTIFACTS_UPLOAD", raising=False)
    mesh = fake_mesh(tiny_cfg())
    monkeypatch.setattr(mesh_mod, "build_mesh", lambda cfg, *a, **k: mesh)
    monkeypatch.setattr(worker, "install_signal_handlers", lambda: [])
    cmp.install_compile_watch()
    cmp._reset_watch_for_tests()
    err = None
    try:
        rc = worker.main(["--run", str(p)])
    except Exception as e:  # noqa: BLE001 - the refusal is re-raised by worker.main
        rc, err = None, e
    finally:
        cmp._reset_watch_for_tests()
    rec = json.loads((run_dir / "receipt.rank0.json").read_text(encoding="utf-8"))
    return rc, err, rec


def _corrupt_after_load(monkeypatch):
    from ergo_tpu.loader import load as L
    real = L.load_weights

    def bad_load(*a, **k):
        w = real(*a, **k)
        x = w.layers[1].ffn.up.data
        shards = list(x.addressable_shards)
        datas = [s.data for s in shards]
        h = np.array(datas[5])
        h.reshape(-1)[h.size // 2] ^= 1 << 3
        datas[5] = jax.device_put(h, shards[5].device)
        y = jax.make_array_from_single_device_arrays(x.shape, x.sharding, datas)
        flat, tdef = jax.tree_util.tree_flatten(w)
        return jax.tree_util.tree_unflatten(tdef, [y if leaf is x else leaf for leaf in flat])
    monkeypatch.setattr(L, "load_weights", bad_load)


@pytest.mark.slow
def test_worker_serve_checksum_write_match_and_corrupt_refuses_ready(tmp_path, monkeypatch):
    from ergo_tpu.serving import openai_server
    served = []
    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=lambda app, **kw: served.append(kw)))
    monkeypatch.setattr(openai_server, "create_app", lambda engine, tok, **kw: "app")
    gd = tmp_path / WC.GOLDEN_SUBDIR

    rc, err, rec = _run(tmp_path, monkeypatch, run_id="wc-write", mode="bench", wc="write")
    assert err is None and rc == 0, err
    w1 = rec["weight_checksum"]
    assert w1["status"] == "written" and w1["mode"] == "write" and w1["leaves"] > 20
    assert [p.name for p in gd.glob("*.json")] == [f"{w1['key_sha']}.rank0.json"]

    rc, err, rec = _run(tmp_path, monkeypatch, run_id="wc-serve", mode="serve", wc="auto")
    assert err is None and rc == 0 and len(served) == 1, err
    w2 = rec["weight_checksum"]
    assert w2["mode"] == "auto" and w2["status"] == "match" and w2["key_sha"] == w1["key_sha"]
    assert w2["sums_sha"] == w1["sums_sha"] and rec["compile_watch_at_exit"]["ready"] is True

    _corrupt_after_load(monkeypatch)
    rc, err, rec = _run(tmp_path, monkeypatch, run_id="wc-bad", mode="serve", wc="auto")
    assert isinstance(err, WC.WeightChecksumError) and "refusing READY" in str(err)
    assert rec["weight_checksum"]["status"] == "mismatch" and "ffn.up.data" in rec["weight_checksum"]["error"]
    assert "compile_watch_at_ready" not in rec and rec["compile_watch_at_exit"]["ready"] is False
    assert len(served) == 1, "a corrupt load reached the server"
    assert len(list(gd.glob("*.json"))) == 1
    rc, err, rec = _run(tmp_path, monkeypatch, run_id="wc-serve-default", mode="serve")
    assert err is None and rc == 0 and len(served) == 2, err      # default off: the corrupt load is NOT checked
    assert "weight_checksum" not in rec

    monkeypatch.undo()          # the clean loader again; bench without the flag: off, no receipt entry
    rc, err, rec = _run(tmp_path, monkeypatch, run_id="wc-bench-off", mode="bench")
    assert err is None and rc == 0 and "weight_checksum" not in rec


@pytest.mark.slow
def test_worker_serve_auto_broken_check_alarms_but_reaches_ready(tmp_path, monkeypatch):
    from ergo_tpu.serving import openai_server
    served = []
    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=lambda app, **kw: served.append(kw)))
    monkeypatch.setattr(openai_server, "create_app", lambda engine, tok, **kw: "app")

    def broken(*a, **k):
        raise TypeError("bitcast of an unsupported leaf")
    monkeypatch.setattr(WC, "leaf_checksums", broken)
    rc, err, rec = _run(tmp_path, monkeypatch, run_id="wc-auto-err", mode="serve", wc="auto")
    assert err is None and rc == 0 and len(served) == 1, err
    w = rec["weight_checksum"]
    assert w["status"] == "error" and "TypeError: bitcast" in w["error"]
    assert rec["compile_watch_at_exit"]["ready"] is True
    rc, err, rec = _run(tmp_path, monkeypatch, run_id="wc-require-err", mode="serve", wc="require")
    assert isinstance(err, TypeError) and len(served) == 1           # require fails closed
    assert rec["weight_checksum"]["status"] == "error"
