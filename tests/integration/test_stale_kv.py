"""Regression: the score of prompt B must not depend on KV left in lane 0 by an earlier prompt A (fresh vs dirty)."""
import numpy as np, pytest
from ergo_tpu.runtime import gates as G

@pytest.mark.parametrize("nBv", [29, 50, 100])
@pytest.mark.parametrize("backend", ["xla", "pallas"])
def test_score_independent_of_stale_kv(tmp_path, backend, nBv):
    from ergo_tpu.config import Config
    from ergo_tpu.loader.load import load_weights
    from ergo_tpu.loader.source import LocalFileSource
    from ergo_tpu.reference.naive import default_special_ids
    from ergo_tpu.runtime.engine import Executor
    from ergo_tpu.runtime.programs import build_programs
    from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
    from ergo_tpu.synthetic.make_ckpt import make_checkpoint
    from tests.integration.e2e_parity import kernels
    from tests.runtime.conftest import fake_mesh
    cfg_d = dict(TINY, num_hidden_layers=4, shared_intermediate_size=TINY["hidden_size"])
    ckpt = make_checkpoint(tmp_path, cfg_d, seed=0, profile="stable")
    cfg = Config.load(cfg_d, **dict(TINY_RUNTIME, kernels=kernels(backend)))
    print("window", cfg.model.local_attention_window, "chunks", cfg.runtime.prefill_chunks, "max_seq", cfg.runtime.max_seq)
    mesh = fake_mesh(cfg)
    src = LocalFileSource(ckpt)
    w = load_weights(cfg, mesh, src)
    special = np.zeros(cfg.model.vocab_size, bool)
    special[list(default_special_ids(cfg.model.vocab_size))] = True
    progs = build_programs(cfg, mesh, special)
    ex = Executor(cfg, mesh, progs, w)
    ctx = dict(cfg=cfg, mesh=mesh, weights=w, programs=progs, executor=ex, rank=0, num_processes=1,
               run={"run_id": "t", "gate": {}}, receipt=None)
    V = cfg.model.vocab_size
    rng = np.random.default_rng(1)
    W = cfg.model.local_attention_window
    nB = nBv
    A = [int(x) for x in rng.integers(3, V - 20, cfg.runtime.max_seq - 8)]
    B = [int(x) for x in rng.integers(3, V - 20, nB)]
    clean = G.run_score(ctx, B)["target_logprob"]
    G.run_score(ctx, A)                      # leave lane 0 dirty with a long prompt
    dirty = G.run_score(ctx, B)["target_logprob"]
    d = np.abs(clean - dirty)
    print(backend, "nB", nB, "max |clean-dirty|", d.max(), "rows", np.nonzero(d > 1e-6)[0][:20])
    assert d.max() == 0.0
