"""scripts/dspark_headroom.py: the batched draft block == draft_ref per anchor (TINY draft), ranks, and the tree
accounting (Kaplan-Meier static-tree L, greedy tree, verify cost lookup)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ergo_tpu.spec import draft_ref as R

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("dspark_headroom", ROOT / "scripts" / "dspark_headroom.py")
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)


@pytest.fixture(scope="module")
def tiny(tiny_draft):
    d, _, _ = tiny_draft
    cfg, p = R.load_draft(d)
    rng = np.random.default_rng(3)
    T = 20
    taps = rng.standard_normal((T, len(cfg.target_layer_ids) * cfg.hidden_size)).astype(np.float32)
    taps = taps.astype(R.BF16).astype(np.float32)
    embed = rng.standard_normal((cfg.vocab_size, cfg.hidden_size)).astype(np.float32)
    lm = (rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) / np.sqrt(cfg.hidden_size)).astype(np.float32)
    return cfg, p, taps, embed, lm


def test_batched_block_matches_draft_ref(tiny):
    cfg, p, taps, embed, lm = tiny
    T, n = taps.shape[0], cfg.block_size
    pos_all = np.arange(T)
    ck, cv = R.context_from_taps(p, cfg, taps, pos_all)
    an = np.array([3, 9, 15])
    ids = (np.arange(T) * 7 + 1) % cfg.vocab_size
    rows = np.broadcast_to(R.embed_rows(embed, np.array([cfg.mask_token_id]))[0], (3, n, cfg.hidden_size)).copy()
    rows[:, 0] = R.embed_rows(embed, ids[an])
    h = H.block_hidden_batched(p, cfg, rows, an[:, None] + np.arange(n)[None], ck, cv, pos_all, an)
    for j, a in enumerate(an):
        ref = R.draft_round(p, cfg, embed_table=embed, lm_head=lm, anchor=int(ids[a]), pos=int(a), k=n - 1,
                            ctx_k=ck[:, :a], ctx_v=cv[:, :a], ctx_pos=pos_all[:a])
        rel = np.linalg.norm(ref["hidden"] - h[j]) / np.linalg.norm(ref["hidden"])
        assert rel < 1e-5, (a, rel)


def test_ranks_ties_and_order():
    lg = np.array([[0.1, 0.5, 0.5, -1.0], [3.0, 2.0, 1.0, 0.0]], np.float32)
    assert H.ranks_of(lg, np.array([2, 0])).tolist() == [1, 0]
    assert H.ranks_of(lg, np.array([1, 3])).tolist() == [0, 3]


def test_tree_L_chain_and_censoring():
    chain = H.chain_tree(3)
    # rank paths, all fully known: accepted 3, 0, 1
    paths = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0]])
    L, _ = H.tree_L(paths, np.array([3, 3, 3]), chain)
    assert L == pytest.approx((3 + 0 + 1) / 3)
    # censoring: a sample known only to depth 1 counts at depth 1 and drops out after
    L2, _ = H.tree_L(np.array([[0, 0, 0], [0, 9, 9]]), np.array([3, 1]), chain)
    assert L2 == pytest.approx(1.0 + 1.0 + 1.0)
    # a sibling at depth 1 catches the rank-2 sample
    L3, _ = H.tree_L(paths, np.array([3, 3, 3]), chain | {(1,)})
    assert L3 == pytest.approx((3 + 1 + 1) / 3)


def test_greedy_tree_and_verify_cost():
    pr = np.array([[0.8, 0.15, 0.03, 0.02]] * 3)
    assert H.greedy_tree(pr, 3) == H.chain_tree(3)
    t4 = H.greedy_tree(pr, 4)
    assert (1,) in t4 and len(t4) == 4
    assert H.verify_ms(6) == 30.44 and H.verify_ms(7) == 32.76 and H.verify_ms(11) == 46.34
    assert np.isnan(H.verify_ms(17))
