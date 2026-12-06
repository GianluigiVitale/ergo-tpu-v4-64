"""END-TO-END parity (integration, DESIGN §9.1): synthetic TINY checkpoint (real names / dtypes / MXFP4 packing, the
well-conditioned "stable" profile) written to a temp dir -> E loader (LocalFileSource, 8 simulated host plans, each
reading only its 4 chips' byte ranges) -> F engine on the (8,4) mesh of 32 CPU devices -> prefill + on-device greedy
decode of 16 tokens -> compared with A's reference: fp32 mode (MXFP8 off) and engine mode (MXFP8 on). Kernels run in
Pallas interpret mode and as XLA fallbacks. Measured numbers are printed (pytest -s) and recorded in docs/RESULTS.md.
"""
from __future__ import annotations

import pytest

from tests.integration import e2e_parity as E

# (backend, mxfp8_act, max |logit diff| bound). Measured on CPU: 0.025 (fp32 oracle, both backends), 0.084 (MXFP8).
CASES = [("xla", False, 0.1), ("pallas", False, 0.1), ("pallas", True, 0.25)]


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    return E.make_ckpt(tmp_path_factory.mktemp("tiny_stable"))


@pytest.fixture(scope="module")
def oracle_cache():
    return {}


@pytest.mark.slow
@pytest.mark.parametrize("backend,mxfp8,bound", CASES, ids=[f"{b}-mxfp8_{'on' if m else 'off'}" for b, m, _ in CASES])
def test_e2e_engine_vs_reference(ckpt, oracle_cache, backend, mxfp8, bound):
    r = E.run(ckpt, backend, mxfp8, oracle_cache=oracle_cache)
    print("\n[e2e] " + " ".join(f"{k}={v}" for k, v in r.items()))
    assert r["devices"] == 32
    assert r["engine_tokens"] == r["oracle_tokens"], r
    assert r["n_compared"] >= 8
    assert r["top1_agree_teacher_forced"] == len(r["engine_tokens"])
    assert r["max_abs_logit_diff"] < bound, r
