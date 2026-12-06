"""TINY end-to-end (group F, DESIGN §9.1): A ckpt -> E LocalFileSource -> load on 32 CPU devices -> programs ->
8 greedy tokens == A oracle greedy (engine mode, "stable" ckpt profile); 3 lanes batched == solo; serve via G's app with the real engine."""
from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import pytest

from ergo_tpu.config import CTRL

N_TOK = 8


@functools.lru_cache(maxsize=None)
def _ckpt(tmpdir: str):
    from ergo_tpu.synthetic.configs import TINY
    from ergo_tpu.synthetic.make_ckpt import make_checkpoint
    # well-conditioned values (integration): on the default random TINY the router near-ties made every whole-model
    # comparison chaotic (A note 4, F note 10); the "stable" profile keeps the real names / dtypes / MXFP4 packing.
    return make_checkpoint(tmpdir, TINY, seed=0, profile="stable")


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    return _ckpt(str(tmp_path_factory.mktemp("tiny_ckpt")))


def _stack(ckpt, backend: str):
    from ergo_tpu.loader.load import load_weights
    from ergo_tpu.loader.source import LocalFileSource
    from ergo_tpu.runtime.engine import Engine
    from ergo_tpu.runtime.programs import build_programs
    from tests.runtime.conftest import fake_mesh, tiny_cfg
    k = {"moe": backend, "attn_decode": backend, "attn_prefill": backend, "mxfp4_pack_tk": 512, "moe_tn": 128,
         "moe_prefill_pm": 32, "attn_decode_block_kv": 32, "attn_prefill_block_kv": 32, "attn_block_q": 32,
         "allow_untested_tiles": True, "interpret": True}
    cfg = tiny_cfg(kernels=k)
    mesh = fake_mesh(cfg)
    w = load_weights(cfg, mesh, LocalFileSource(ckpt))
    special = np.zeros(cfg.model.vocab_size, bool)
    from ergo_tpu.reference.naive import default_special_ids
    special[list(default_special_ids(cfg.model.vocab_size))] = True
    progs = build_programs(cfg, mesh, special)
    return cfg, mesh, w, progs, Engine, special


def _prompts():
    return [[(13 + 7 * i) % 480 + 20 for i in range(n)] for n in (11, 40, 70)]


@pytest.fixture(scope="module")
def oracle(ckpt):
    from ergo_tpu.reference import naive
    cfg_d, state = naive.load_state(ckpt)
    return {tuple(p): naive.greedy(cfg_d, state, p, N_TOK, mode="engine") for p in _prompts()}


def _teacher_forced(progs, mesh, w, seq, target):
    """Score program (fresh state) on `seq`: (argmax, argmax_logprob, logprob of target) at the last row."""
    from ergo_tpu.runtime import programs as pg
    cp = next(c for c in (32, 64, 128) if c >= len(seq))
    tg = list(seq[1:]) + [target]
    inp, t = pg.make_prefill_input(mesh, cp=cp, lane=0, tokens=seq, start=0, n_valid=len(seq), finalize=True,
                                   max_new=1, temperature=0.0, top_p=1.0, seed=0, thinking_open=False, targets=tg)
    _, so = progs.score[cp](w, progs.init_state(), inp, t)
    i = len(seq) - 1
    return (int(pg.read_replicated(so.argmax)[i]), float(pg.read_replicated(so.argmax_logprob)[i]),
            float(pg.read_replicated(so.target_logprob)[i]))


@pytest.mark.slow
@pytest.mark.parametrize("backend", ["xla", "pallas"])
def test_tiny_e2e(ckpt, oracle, backend):
    """Engine greedy (prefill + on-device decode loop + sampler) == greedy over the same model's own teacher-forced
    logits (score program), near ties (< 0.05 nats, decode vs re-prefill accumulation order) excused, and == A's
    engine-mode oracle greedy on the well-conditioned ("stable") TINY checkpoint. (F note 10's Pallas gaps came from
    the chaotic default checkpoint: on the stable one both backends match the oracle; see test_e2e_parity.py.)"""
    cfg, mesh, w, progs, Engine, special = _stack(ckpt, backend)
    eng = Engine(cfg, progs, w, None, mesh=mesh, pipelined=False)
    solo = {}
    for p in _prompts():
        r = eng.generate(list(p), max_new_tokens=N_TOK, temperature=0.0)
        solo[tuple(p)] = r.tokens
        assert len(r.tokens) == N_TOK or r.finish_reason == "stop"
        gaps = []
        for k, tok in enumerate(r.tokens):
            am, am_lp, lp = _teacher_forced(progs, mesh, w, list(p) + r.tokens[:k], tok)
            gaps.append(0.0 if tok == am else am_lp - lp)
        print(f"[{backend}] prompt {len(p)}: decode-vs-re-prefill gaps {[round(g, 3) for g in gaps]}")
        assert max(gaps) < 0.05, (backend, len(p), gaps)
        ref = oracle[tuple(p)]
        print(f"[{backend}] prompt {len(p)}: engine {r.tokens} oracle {ref} "
              f"agree {sum(a == b for a, b in zip(r.tokens, ref))}/{len(ref)}")
        assert r.tokens == ref, (backend, len(p), r.tokens, ref)
    # strict thinking from the prompt: first token is never special / ctrl2
    r = eng.generate(list(_prompts()[0]) + [CTRL["ctrl1"]], max_new_tokens=4, temperature=0.0)
    assert not special[r.tokens[0]] and r.tokens[0] != CTRL["ctrl2"]
    # 3 concurrent requests (batched lanes, pipelined engine) == solo
    eng2 = Engine(cfg, progs, w, None, mesh=mesh, pipelined=True).start()
    try:
        from ergo_tpu.runtime.engine_api import GenerationRequest
        ps = _prompts()
        hs = [eng2.submit(GenerationRequest(f"r{i}", tuple(p), N_TOK, temperature=0.0)) for i, p in enumerate(ps)]
        outs = [[t for ev in h.events() for t in ev.token_ids] for h in hs]
    finally:
        eng2.stop()
    assert outs == [solo[tuple(p)] for p in ps]
    assert eng.health()["ready"]
    # track LC3+ (runtime.prefill_interleave): sequential requests byte-identical to the old scheduler, and the 3
    # concurrent requests (the 70-token prompt is 2 chunks, admitted between decode calls) == solo
    import dataclasses
    icfg = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, prefill_interleave=True))
    eng3 = Engine(icfg, progs, w, None, mesh=mesh, pipelined=False)
    for p in ps:
        assert eng3.generate(list(p), max_new_tokens=N_TOK, temperature=0.0).tokens == solo[tuple(p)]
    eng4 = Engine(icfg, progs, w, None, mesh=mesh, pipelined=True)
    dec_with_jobs = []
    run4 = eng4.executor.run

    def spy4(cmd):
        if cmd["op"] != "prefill" and eng4._jobs:
            dec_with_jobs.append((cmd["op"], cmd["b"], sorted(eng4._jobs)))
        return run4(cmd)
    eng4.executor.run = spy4
    # all 3 queued before the thread starts (deterministic): the 11-token prompt goes live first, the others are
    # admitted one chunk per decode call
    hs = [eng4.submit(GenerationRequest(f"i{i}", tuple(p), N_TOK, temperature=0.0)) for i, p in enumerate(ps)]
    eng4.start()
    try:
        outs = [[t for ev in h.events() for t in ev.token_ids] for h in hs]
    finally:
        eng4.stop()
    assert outs == [solo[tuple(p)] for p in ps]
    # review fix: the interleaving really happened on the plain xla / pallas programs (a chunk ran while a lane was
    # live, and a decode call ran while a lane was mid-prefill)
    assert any(dec for *_, dec in eng4.prefill_log), list(eng4.prefill_log)
    assert dec_with_jobs, list(eng4.prefill_log)


@pytest.mark.slow
def test_serve_real_engine_one_request(ckpt):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from ergo_tpu.serving.openai_server import create_app
    from ergo_tpu.runtime import observe
    cfg, mesh, w, progs, Engine, _ = _stack(ckpt, "xla")
    eng = Engine(cfg, progs, w, None, mesh=mesh).start()

    from ergo_tpu.serving.tokenizer import ErgoTokenizer
    real = ErgoTokenizer.from_dir(Path(__file__).resolve().parents[2] / "fixtures" / "tokenizer")

    class Tok:   # the real tokenizer, with text mapped into the TINY vocab (V=512)
        vocab_size = cfg.model.vocab_size

        def encode(self, text, **kw):
            return [20 + (ord(c) % 400) for c in text]

        def __getattr__(self, name):
            return getattr(real, name)

    try:
        app = create_app(eng, Tok(), api_key=None, metrics=observe.METRICS, enable_ui=False)
        with TestClient(app) as c:
            r = c.post("/v1/completions", json={"model": "amazon-ergo", "prompt": "hello world", "max_tokens": 4,
                                                "temperature": 0})
            assert r.status_code == 200, r.text
            assert r.json()["usage"]["completion_tokens"] >= 1
            assert c.get("/health").status_code == 200
    finally:
        eng.stop()


def test_tiny_value_health(ckpt):
    """Audit 2026-12-03 #3: real TINY prefill + decode (xla backend) stay healthy under the default value bounds; the
    same programs with a far too tight max|h| bound report unhealthy (the value check is on the real-model path)."""
    import dataclasses as dc
    from ergo_tpu.runtime import programs as pg
    cfg, mesh, w, progs, _, special = _stack(ckpt, "xla")
    R = pg.read_replicated

    def run(progs):
        p = _prompts()[0]
        inp = pg.make_prefill_input(mesh, cp=32, lane=0, tokens=p, start=0, n_valid=len(p), finalize=True,
                                    max_new=64, temperature=0.0, top_p=1.0, seed=0, thinking_open=False)
        st, out = progs.prefill[32](w, progs.init_state(), inp)
        d = pg.make_decode_input(mesh, cfg, lanes=[0], n_steps=4)
        st, o = progs.decode[1](w, st, d)
        return bool(R(out.health)), bool(R(o.health)), int(R(o.counts)[0])

    ph, dh, n = run(progs)
    assert (ph, dh) == (True, True) and n >= 1
    tight = dc.replace(cfg, runtime=dc.replace(cfg.runtime, health_max_abs_hidden=1e-3))
    assert run(pg.build_programs(tight, mesh, special))[:2] == (False, False)
