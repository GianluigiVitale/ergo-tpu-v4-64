"""scripts/dev/prompt_lookup_replay.py: match / draft / acceptance / cost on toy sequences (CPU, no model)."""
import importlib.util
import pathlib
import random

_P = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "dev" / "prompt_lookup_replay.py"
_spec = importlib.util.spec_from_file_location("prompt_lookup_replay", _P)
plr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plr)


def test_match_is_longest_then_most_recent_earlier():
    # s = 1 2 3 9 1 2 3 7 | 1 2 3 ; at cur=11 the suffix (1,2,3) occurs ending at 3 and 7 -> most recent = 7
    s = plr.Seq([1, 2, 3, 9, 1, 2, 3, 7], [1, 2, 3, 5], "t")
    assert s.match(11, 1, 4) == (3, 7)
    assert s.match(11, 1, 2) == (2, 7)
    # the suffix itself (end == cur) never counts
    s2 = plr.Seq([4, 5, 6], [8], "t")
    assert s2.match(3, 1, 4) is None


def test_ngram_round_draft_stops_at_known_context_and_counts_prefix():
    # prompt 1 2 3 4 1 2 ; gen 3 4 9 ; at t=0 suffix (1,2) matched at end 2 -> draft s[2:6] = 3 4 1 2 (K=4)
    s = plr.Seq([1, 2, 3, 4, 1, 2], [3, 4, 9], "t")
    d, a, n = s.ngram_round(0, 4, 1, 4)
    assert (d, a, n) == (4, 2, 2)
    # K larger than the known continuation: draft truncated at cur
    d, a, n = s.ngram_round(0, 10, 2, 2)
    assert d == 4 and a == 2


def test_plain_and_perfect_copy_totals():
    s = plr.Seq([1, 2, 3, 4, 5, 6, 7, 8, 1], [2, 3, 4, 5, 6, 7, 8], "t")
    p = plr.run(s, "plain")
    assert p["tokens"] == 7 and p["rounds"] == 7 and abs(p["ms_bucket"] - 7 * plr.PLAIN_MS) < 1e-9
    g = plr.run(s, "ngram", k=7, nmin=1, nmax=4)
    # one round: draft 2..8 (7 tokens) all accepted, capped at the 7 remaining tokens
    assert g["tokens"] == 7 and g["rounds"] == 1 and g["any_acc"] == 1
    assert g["ms_bucket"] == plr.VERIFY_MS[8]


def test_verify_cost_models():
    assert plr.verify_ms(6, "bucket") == plr.VERIFY_MS[6]
    assert plr.verify_ms(3, "bucket") == plr.VERIFY_MS[5]
    assert plr.verify_ms(9, "bucket") == plr.VERIFY_MS[16]
    mid = plr.verify_ms(12, "interp")
    assert abs(mid - (plr.VERIFY_MS[8] + plr.VERIFY_MS[16]) / 2) < 1e-9


def test_dspark_model_reproduces_measured_L():
    rng = random.Random(0)
    n = 200_000
    mean_a = sum(plr.dspark_accepts(rng) for _ in range(n)) / n
    assert abs(1 + mean_a - (1 + sum(plr.DSPARK_CUM))) < 0.02      # L = 3.385 at K = 5
