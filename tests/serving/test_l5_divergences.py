"""scripts/tpu/l5_divergences.py prepare (L5 GO rule (d)) on synthetic serve_smoke results with the real tokenizer
(fixtures/tokenizer): prompts rebuilt with serve_smoke's own builder and calibration reproduce the recorded token
counts, completions re-tokenize to the reported completion_tokens (a stop id counted), the first differing token and
the common prefix are right, and every way the rebuild can miss (completion count, prompt count, calibration, no
token-level divergence) is flagged `mismatch` (never judged). The output passes the gate's own item check."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from ergo_tpu.runtime import gates as G

ROOT = Path(__file__).resolve().parents[2]
TOKENIZER_DIR = ROOT / "fixtures" / "tokenizer"


def _mod(name):
    spec = importlib.util.spec_from_file_location(f"_t_{name}", ROOT / "scripts" / "tpu" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def l5():
    return _mod("l5_divergences")


@pytest.fixture(scope="module")
def base(l5, tok):
    """A serve_smoke result skeleton as the client records it: default config, chars_per_token from the client's own
    calibration, eq_prompt_tokens = the served token counts of its eq prompts."""
    smoke = l5.load_smoke()
    args = smoke.build_parser().parse_args(["--out", "x.json"])
    sm = smoke.Smoke(args, None)
    sm.cmpl = lambda text, n: {"status": 200, "prompt_tokens": len(tok.encode(text))}
    sm.calibrate()
    prompts = sm.eq_prompts()
    return {"config": vars(args), "prompts": prompts,
            "metrics": {"server": {"model": "amazon-ergo", "max_model_len": 32768},
                        "chars_per_token": round(sm.cpt, 3),
                        "eq_prompt_tokens": [len(tok.encode(p)) for p in prompts]}}


def _row(tok, i, got, want, fin=("length", "length"), ct=None):
    n = [len(tok.encode(t)) + (1 if f == "stop" else 0) for t, f in zip((got, want), fin)]
    return {"i": i, "prompt_len_target": 65, "first_div_char": 0, "early": False, "len": [len(got), len(want)],
            "completion_tokens": list(ct) if ct else n, "finish": list(fin), "got": got, "want": want}


def _doc(base, rows_by_check):
    checks = {"conc16_equality": {"status": "PASS", "detail": {"needs_near_tie_check": [], "divergences": []}},
              "shuf8_complete": {"status": "PASS", "detail": {}}}
    for check, rows in rows_by_check.items():
        checks[check] = {"status": "PASS", "detail": {"needs_near_tie_check": [r["i"] for r in rows],
                                                      "divergences": rows}}
    return {"verdict": "PASS", "config": base["config"], "metrics": json.loads(json.dumps(base["metrics"])),
            "checks": checks}


WANT = " It was converted into a museum about the history of transport.\nQuestion: What"
GOT = " It was converted into a museum about the history of transport.\n\nThe passage"


def test_round_trip_finds_the_first_differing_token(l5, tok, base):
    doc = _doc(base, {"conc32_equality": [_row(tok, 8, GOT, WANT), _row(tok, 29, " The old mill\nQuestion:",
                                                                         " The old mill", fin=("length", "stop"))]})
    items = l5.prepare_doc("l5a-r1", doc, tok.encode, tok.decode)
    assert [it["source"] for it in items] == ["l5a-r1:conc32_equality:i8", "l5a-r1:conc32_equality:i29"]
    a, b = items
    assert "mismatch" not in a and "mismatch" not in b, (a.get("mismatch"), b.get("mismatch"))
    assert a["prompt_text"] == base["prompts"][8] and len(a["prompt_ids"]) == base["metrics"]["eq_prompt_tokens"][8]
    assert a["prompt_ids"] == tok.encode(base["prompts"][8])
    w, g = tok.encode(WANT), tok.encode(GOT)
    j = next(k for k, (x, y) in enumerate(zip(w, g)) if x != y)
    assert a["first_diff_token"] == j and a["prefix_ids"] == w[:j] and (a["want_tok"], a["got_tok"]) == (w[j], g[j])
    assert WANT.startswith(tok.decode(a["prefix_ids"])) and GOT.startswith(tok.decode(a["prefix_ids"]))
    # the sequential run stopped (eos | ctrl100, not named by the API) where the concurrent one went on
    assert b["want_tok"] == l5.DIV_STOP and b["want_ids"][-1] == l5.DIV_STOP and b["got_tok"] != l5.DIV_STOP
    assert b["prefix_ids"] == tok.encode(" The old mill")
    assert not G.divergence_item_problems(a, tok.vocab_size) and not G.divergence_item_problems(b, tok.vocab_size)
    assert G.divergence_tokenizer_check({"rank": 0, "tokenizer": tok}, items)["ok"] is True


def test_retokenization_mismatch_is_flagged(l5, tok, base):
    n = len(tok.encode(GOT))
    doc = _doc(base, {"conc32_equality": [_row(tok, 8, GOT, WANT, ct=(n + 1, len(tok.encode(WANT))))]})
    it = l5.prepare_doc("r", doc, tok.encode, tok.decode)[0]
    assert any("got: retokenized" in m for m in it["mismatch"]), it["mismatch"]
    assert "want_tok" not in it and G.divergence_item_problems(it)
    assert G.divergence_item_problems(it)[0].startswith("retokenization mismatch")


def test_prompt_count_and_calibration_mismatches_are_flagged(l5, tok, base):
    doc = _doc(base, {"conc16_equality": [_row(tok, 3, GOT, WANT)]})
    doc["metrics"]["eq_prompt_tokens"][3] += 1
    it = l5.prepare_doc("r", doc, tok.encode, tok.decode)[0]
    assert any(m.startswith("prompt:") for m in it["mismatch"]), it["mismatch"]
    doc = _doc(base, {"conc16_equality": [_row(tok, 3, GOT, WANT)], "conc32_equality": [_row(tok, 5, GOT, WANT)]})
    doc["metrics"]["chars_per_token"] = round(doc["metrics"]["chars_per_token"] + 0.01, 3)
    items = l5.prepare_doc("r", doc, tok.encode, tok.decode)
    assert len(items) == 2 and all(any(m.startswith("calibration") for m in x["mismatch"]) for x in items)


def test_no_token_divergence_and_bad_finish_are_flagged(l5, tok, base):
    n = len(tok.encode(WANT))
    same = _row(tok, 8, WANT, WANT, ct=(n, n))                       # equal text and counts: no divergence at all
    unfinished = _row(tok, 9, GOT, WANT, fin=("error", "length"))
    missing = {"conc32_equality": {"status": "PASS", "detail": {"needs_near_tie_check": [11], "divergences": []}}}
    doc = _doc(base, {"conc32_equality": [same, unfinished]})
    items = l5.prepare_doc("r", doc, tok.encode, tok.decode)
    assert any("no token-level divergence" in m for m in items[0]["mismatch"])
    assert any("finish 'error'" in m for m in items[1]["mismatch"])
    doc["checks"].update(missing)
    it = l5.prepare_doc("r", doc, tok.encode, tok.decode)[0]
    assert any("without a divergences row" in m for m in it["mismatch"])


def test_cli_writes_the_gate_json_and_signals_mismatch(l5, tok, base, tmp_path, repo_root):
    if not (TOKENIZER_DIR / "tokenizer.json").is_file():
        pytest.skip("fixtures/tokenizer (gitignored) not present")
    good = _doc(base, {"conc32_equality": [_row(tok, 8, GOT, WANT)]})
    (tmp_path / "l5a-x-r1.json").write_text(json.dumps(good), encoding="utf-8")
    out = tmp_path / "gate.json"
    rc = l5.main(["prepare", "--tokenizer-dir", str(TOKENIZER_DIR), "--out", str(out),
                  str(tmp_path / "l5a-x-r1.json")])
    g = json.loads(out.read_text(encoding="utf-8"))
    assert rc == 0 and g["steps"] == ["divergence_judge"] and len(g["divergence_items"]) == 1
    assert g["_divergence_source"]["files"][0]["name"] == "l5a-x-r1.json" and g["_divergence_source"]["n_mismatch"] == 0
    assert g["divergence_items"][0]["source"] == "l5a-x-r1:conc32_equality:i8"
    lad = _mod("ladder")
    lad.preflight({"run_id": "x", "gate": g})                       # what the launch checks before the weight load
    bad = _doc(base, {"conc32_equality": [_row(tok, 8, GOT, WANT, ct=(1, 1))]})
    (tmp_path / "l5b-x-r1.json").write_text(json.dumps(bad), encoding="utf-8")
    rc = l5.main(["prepare", "--tokenizer-dir", str(TOKENIZER_DIR), "--out", str(out),
                  str(tmp_path / "l5a-x-r1.json"), str(tmp_path / "l5b-x-r1.json")])
    g = json.loads(out.read_text(encoding="utf-8"))
    assert rc == 3 and g["_divergence_source"]["n_mismatch"] == 1 and len(g["divergence_items"]) == 2


def test_report_lines(l5):
    res = {"status": "PASS", "reprefill_near_tie": 0.1, "batched_solo_gap": 0.1, "n_compared": 2, "n_expected": 2,
           "n_unique": 1, "n_sequences": 1, "sequence_verdict": {"ok": True}, "control": {"ok": False},
           "tokenizer_check": {"ok": True}, "invalid_reasons": [],
           "items": [{"source": "a", "judged": True, "first_diff_token": 3, "near_tie": True, "gap": 0.012,
                      "class_want": "agree", "class_got": "near_tie", "argmax_is": "want",
                      "judge_got": {"ok": True, "fragile": 1, "bad": 0}},
                     {"source": "b", "judged": False, "problems": ["retokenization mismatch: x"]}]}
    lines = l5.report_lines(res)
    assert lines[0].startswith("divergence_judge PASS") and "control ok False" in lines[0]
    assert "| a | 3 | True | agree | near_tie | 0.0120 | want | True / 1 |" in lines
    assert any("NOT JUDGED" in x for x in lines)


def test_unstable_boundary_and_identity_are_flagged(l5, tok, base):
    nl, nl2 = tok.encode("\n"), tok.encode("\n\n")
    assert len(nl) == 1 and len(nl2) == 1 and nl2 != nl
    # two newline ids generated in a row re-encode as one double-newline id: the judged divergence would move
    probs = l5.boundary_problems(nl + nl + [5], nl + nl2, 1, tok.encode, tok.decode)
    assert any("want prefix + token" in m for m in probs), probs
    doc = _doc(base, {"conc32_equality": [_row(tok, 8, GOT, WANT)]})
    it = l5.prepare_doc("r", doc, tok.encode, tok.decode)[0]
    assert it["prompt_tokens_server"] == base["metrics"]["eq_prompt_tokens"][8] == len(it["prompt_ids"])
    assert tok.decode(it["got_ids"]) == GOT and tok.decode(it["want_ids"]) == WANT
