"""End-to-end parity harness (integration): synthetic TINY checkpoint in the real format -> E loader with a simulated
8-host plan (each host reads only its 4 chips' byte ranges) -> F programs / Engine on the (8,4) mesh -> prefill +
on-device greedy decode -> compare with A's reference (fp32 mode, and engine mode for the bf16/MXFP8-matched run).

Used by tests/integration/test_e2e_parity.py; also runnable as a script for the numbers in docs/RESULTS.md:
    python -m tests.integration.e2e_parity [xla|pallas] [mxfp8 0|1]
"""
from __future__ import annotations

import collections
import concurrent.futures as cf
import time

import numpy as np

N_NEW = 16
PROMPT = [(13 + 7 * i) % 480 + 20 for i in range(40)]     # 40 tokens: crosses the window (16) and the 32-chunk


def kernels(backend: str) -> dict:
    return {"moe": backend, "attn_decode": backend, "attn_prefill": backend, "mxfp4_pack_tk": 512, "moe_tn": 128,
            "moe_prefill_pm": 32, "attn_decode_block_kv": 32, "attn_prefill_block_kv": 32, "attn_block_q": 32,
            "allow_untested_tiles": True, "interpret": True}


def make_ckpt(out_dir) -> str:
    from ergo_tpu.synthetic.configs import TINY
    from ergo_tpu.synthetic.make_ckpt import make_checkpoint
    return str(make_checkpoint(out_dir, TINY, seed=0, profile="stable"))


def sim_host(d) -> int:
    from tests.fixtures.topology import synthetic_host
    return synthetic_host(d.id)


def load_multi_host(cfg, mesh, ckpt_dir, n_hosts: int = 8):
    """8 simulated hosts: each plans and reads only the byte ranges of its own chips (LocalFileSource ranged
    reads); the union of their device blocks is assembled into the global sharded weights."""
    from ergo_tpu.loader import load as L
    from ergo_tpu.loader.layout import build_layout
    from ergo_tpu.loader.plan import host_chips, plan_host
    from ergo_tpu.loader.safetensors_index import read_index
    from ergo_tpu.loader.source import LocalFileSource
    src = LocalFileSource(ckpt_dir)
    infos = read_index(src)
    lay = build_layout(cfg)
    plans = []
    for r in range(n_hosts):
        chips = host_chips(mesh, host_of=sim_host, rank=r)
        plans.append(plan_host(cfg, infos, lay, chips, rank=r))
    read_bytes = 0
    arrs = {}
    with cf.ThreadPoolExecutor(8) as ex:
        for g in lay.groups:
            host = {}
            for p in plans:
                stats = {"read_bytes": 0, "read_s": 0.0}
                bufs = L._GroupRead(p, g, src, ex, L._ByteBudget(1 << 22), None, stats).result()
                read_bytes += stats["read_bytes"]
                part = L.host_group_arrays(lay, p, g, bufs)
                assert not set(part) & set(host), "two hosts produced the same chip block"
                host.update(part)
            arrs_g = L.assemble_group(cfg, mesh, lay, g, host)
            L._finish_group(cfg, mesh, g, arrs_g, arrs, collections.Counter())
    return L.build_weights(cfg, arrs), read_bytes


def engine_logits(cfg, mesh, w, prompt, gen):
    """Full logits [len(gen), V] of B's sharded prefill (prompt, one 64 chunk) + decode (teacher-forced on gen)."""
    from ergo_tpu.cache import kv as kvc
    from tests.model.helpers import run_decode, run_prefill
    cp = 64
    kv, lg, _ = run_prefill(cfg, mesh, w, kvc.init_kv(cfg, mesh), list(prompt) + [0] * (cp - len(prompt)),
                            n_valid=len(prompt))
    rows = [lg[len(prompt) - 1]]
    for k, t in enumerate(gen[:-1]):
        kv, lgd, _ = run_decode(cfg, mesh, w, kv, [t], [0], [len(prompt) + k], [True])
        rows.append(lgd[0])
    return np.stack(rows).astype(np.float32)


def run(ckpt_dir: str, backend: str, mxfp8: bool, *, oracle_cache: dict | None = None) -> dict:
    import jax
    from ergo_tpu.reference import naive
    from ergo_tpu.reference.naive import default_special_ids
    from ergo_tpu.runtime.engine import Engine
    from ergo_tpu.runtime.programs import build_programs
    from tests.runtime.conftest import fake_mesh, tiny_cfg

    t0 = time.perf_counter()
    cfg = tiny_cfg(kernels=kernels(backend), mxfp8_act=mxfp8)
    mesh = fake_mesh(cfg)
    assert mesh.devices.shape == (8, 4)
    w, read_bytes = load_multi_host(cfg, mesh, ckpt_dir)
    t_load = time.perf_counter()
    special = np.zeros(cfg.model.vocab_size, bool)
    special[list(default_special_ids(cfg.model.vocab_size))] = True
    progs = build_programs(cfg, mesh, special)
    eng = Engine(cfg, progs, w, None, mesh=mesh, pipelined=False)
    r = eng.generate(list(PROMPT), max_new_tokens=N_NEW, temperature=0.0)
    gen = list(r.tokens)
    t_gen = time.perf_counter()
    lg_eng = engine_logits(cfg, mesh, w, PROMPT, gen)
    t_lg = time.perf_counter()

    mode = "engine" if mxfp8 else "fp32"
    key = (mode, mxfp8)
    oc = {} if oracle_cache is None else oracle_cache
    if key not in oc:
        cfg_d, state = naive.load_state(ckpt_dir)
        ref_tok = naive.greedy(cfg_d, state, PROMPT, N_NEW, mode=mode, mxfp8_act=mxfp8)
        oc[key] = (cfg_d, state, ref_tok)
    cfg_d, state, ref_tok = oc[key]
    seq = list(PROMPT) + gen
    lg_ref = naive.forward_logits(cfg_d, state, seq[:-1], mode=mode, mxfp8_act=mxfp8).numpy()[len(PROMPT) - 1:]
    t_ref = time.perf_counter()
    d = np.abs(lg_eng - lg_ref)
    srt = np.sort(lg_ref, -1)
    return {
        "backend": backend, "mxfp8_act": mxfp8, "oracle_mode": mode, "devices": len(jax.devices()),
        "engine_tokens": gen, "oracle_tokens": list(ref_tok), "finish_reason": r.finish_reason,
        "token_agreement": sum(a == b for a, b in zip(gen, ref_tok)), "n_compared": min(len(gen), len(ref_tok)),
        "max_abs_logit_diff": float(d.max()), "mean_abs_logit_diff": float(d.mean()),
        "top1_agree_teacher_forced": int((lg_eng.argmax(-1) == lg_ref.argmax(-1)).sum()),
        "min_ref_top1_margin": float((srt[:, -1] - srt[:, -2]).min()),
        "logit_std": float(lg_ref.std()), "read_bytes": int(read_bytes),
        "t_load_s": t_load - t0, "t_engine_generate_s": t_gen - t_load, "t_engine_logits_s": t_lg - t_gen,
        "t_oracle_s": t_ref - t_lg,
    }


if __name__ == "__main__":
    import os
    import sys
    import tempfile
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    if "xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
        os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=32")
    be = sys.argv[1] if len(sys.argv) > 1 else "xla"
    mx = bool(int(sys.argv[2])) if len(sys.argv) > 2 else False
    with tempfile.TemporaryDirectory() as td:
        res = run(make_ckpt(td), be, mx)
    for k, v in res.items():
        print(f"{k}: {v}")
