"""L5 v2 rule (d') tooling (scripts/tpu/l5_oracle.py, notes/serve-smoke-handover.md "L5 v2"): serve_smoke --token-ids
JSONs -> oracle_todo.json (gate l5_oracle) + the result the deferred seal re-judges with bucket_oracle_verdict. Fast
tests: todo shape, judged sets (every set on every launch), dedup, merge verdict on designed oracle logits (PASS,
planted wrong token FAIL, must-FAIL control), harness problems INVALID vs serving defects FAIL, the rule's arms,
text_check (real fixture tokenizer), report-only comparisons, the verdict reader. Slow test: TINY engine outputs -> todo -> 2 oracle shards + merge on the
real CPU oracle path (PASS; a corrupted lane FAILs)."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ergo_tpu.runtime import gates as G

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.filterwarnings("ignore:Mismatch dtype between input and weight")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


L5 = _load("l5_oracle_t", "scripts/tpu/l5_oracle.py")
OP = _load("oracle_precompute_l5", "scripts/oracle_precompute.py")


@pytest.fixture(autouse=True)
def _cpu_platform(monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")          # the oracle script refuses anything else


# ------------------------------------------------------------------------------------------------ synthetic smokes
V = 300
SPECIAL = [0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 248]
N = 10
PROMPTS = [[20 + 10 * i + k for k in range(6)] for i in range(4)]
GENS = [list(range(100 + 20 * i, 100 + 20 * i + N)) for i in range(4)]
CONFIG = {"conc": 2, "shuf": 2, "stag": 2, "over": 4, "eq_max_tokens": N}
SETS = {"seq": 4, "conc16": 2, "shuf8": 2, "stag8": 2, "conc32": 4}
HEADER = {"contract_sha": G.contract_info(None)["sha"], "gate_spec": {}, "vocab_size": V, "special_ids": SPECIAL,
          "mxfp8_act": True, "round_route_weights_bf16": False, "shared_layout": "in_out", "key_params": {}}


def _rec(p, g, n_new=N):
    return {"prompt_token_ids": list(p), "token_ids": list(g), "max_tokens": n_new, "status": 200, "done": True,
            "finish_reason": "stop" if g and g[-1] in (1, 248) else "length", "error": None,
            "completion_tokens": len(g), "prompt_tokens": len(p)}


def _smoke(edit=None):
    """One serve_smoke --token-ids JSON: every set's request i = prompt i, the model's continuation GENS[i]."""
    sets = {name: {str(i): _rec(PROMPTS[i], GENS[i]) for i in range(n)} for name, n in SETS.items()}
    j = {"verdict": "PASS", "config": dict(CONFIG), "checks": {f"{n}_complete": {"status": "PASS"} for n in SETS},
         "token_ids": {"max_seq": 4096, "sets": sets}}
    if edit is not None:
        edit(j)
    return j


def _smokes(*specs):
    """specs: (label, spec, edit) -> l5_oracle smoke entries."""
    return [{"label": lab, "path": f"{lab}.json", "sha256": hashlib.sha256(lab.encode()).hexdigest(), "spec": sp,
             "verdict": "PASS",
             "json": _smoke(ed)} for lab, sp, ed in specs]


def _table(todo, off=None):
    """Designed oracle logits for every todo sequence: row of gen token k = that token at logit 10 (agree), unless
    off[(prompt tuple, gen prefix tuple incl. token k)] = (oracle argmax token, gap): that token 10 + gap."""
    off = off or {}
    table = {}
    for it in todo["items"]:
        p, g = it["prompt"], it["gen"]
        ids = tuple(p + g[:-1])
        lg = np.zeros((len(ids), V), np.float32)
        for k, tok in enumerate(g):
            r = len(p) - 1 + k
            lg[r, tok] = 10.0
            o = off.get((tuple(p), tuple(g[:k + 1])))
            if o is not None:
                lg[r, o[0]] = 10.0 + o[1]
        table[ids] = lg
    return table


def _seal(todo, res, table):
    ctx = G.todo_ctx(todo)
    provider = G.InlineOracle(ctx, oracle=G._FixedLogits(table))
    provider.source = "checker"
    return G.complete_deferred(todo, {"l5_oracle": res}, provider, ctx)["l5_oracle"]


def _div(set_name, i, k, tok):
    """edit: request i of set_name diverges at token k to `tok` (then continues with 150 + j)."""
    def ed(j):
        r = j["token_ids"]["sets"][set_name][str(i)]
        g = list(r["token_ids"][:k]) + [tok] + [150 + x for x in range(N - k - 1)]
        r["token_ids"], r["completion_tokens"] = g, len(g)
    return ed


# ------------------------------------------------------------------------------------------------ fast tests
def test_todo_shape_judged_sets_and_dedup():
    sm = _smokes(("l5a-r1", False, None), ("l5a-r2", False, _div("conc32", 3, 4, 199)), ("l5b-r1", True, None))
    todo, res = L5.build(sm, HEADER, "l5o-test")
    assert len(todo["items"]) == 3 * sum(SETS.values())          # every set (solo seq included) on every launch
    assert all(it["gate"] == "l5_oracle" and it["kind"] == "greedy_check" for it in todo["items"])
    assert {k: todo[k] for k in HEADER} == HEADER and todo["run_id"] == res["run_id"] == "l5o-test"
    assert [it["prompt"] for it in todo["items"]] == [PROMPTS[x["i"]] for x in res["lanes"]]
    assert [len(it["prompt"]) for it in todo["items"]] == res["lane_prompt_lens"]
    assert [it["gen"] for it in todo["items"]] == res["tokens"]
    assert res["expected_tokens"] == [N] * len(todo["items"]) and res["health"] is True
    assert {(x["run"], x["set"]) for x in res["lanes"] if x["set"] == "seq"} == \
        {("l5a-r1", "seq"), ("l5a-r2", "seq"), ("l5b-r1", "seq")}
    assert not res["prep_invalid_reasons"] and not res["serving_defects"]
    assert res["text_check"]["ok"] is None and len(res["l5_oracle_sha256"]) == 64
    seqs, _ = OP.todo_sequences(todo)                              # distinct oracle sequences: 4 prompts + 1 divergent
    assert len(seqs) == 5 == res["oracle_cost"]["n_oracle_sequences"]
    assert res["oracle_cost"]["oracle_tokens"] == sum(len(s) for s in seqs)


def test_merge_pass_dedups_and_control_fails_on_every_sequence():
    sm = _smokes(("l5a-r1", False, None), ("l5a-r2", False, _div("conc32", 3, 4, 199)), ("l5b-r1", True, None))
    todo, res = L5.build(sm, HEADER, "l5o-test")
    p3 = tuple(PROMPTS[3])
    near = {(p3, tuple(GENS[3][:4] + [199])): (GENS[3][4], 0.05)}   # the divergence is a near tie of the oracle
    out = _seal(todo, res, _table(todo, near))
    assert out["status"] == "PASS", (out["invalid_reasons"], out.get("oracle"))
    assert out["n_sequences"] == 5 and out["n_lanes"] == len(todo["items"])
    assert out["n_compared"] == out["n_expected"] == 5 * N
    assert out["control"]["ok"] is False and out["control"]["per_prompt_ok"] == [False] * 5
    assert out["l4_pooled_bad"]["ok"] and out["l4_pooled_bad"]["n_bad"] == 0
    # report-only: the batched divergence is listed, the verdict ignores it
    sb = {(r["run"], r["set"]): r for r in out["solo_vs_batched"]}
    assert sb[("l5a-r2", "conc32")]["divergent"] == [{"i": 3, "first_div_token": 4}]
    assert all(r["n_equal"] == r["n"] for k, r in sb.items() if k != ("l5a-r2", "conc32"))


def test_planted_wrong_token_fails(tmp_path):
    sm = _smokes(("l5a-r1", False, None), ("l5a-r2", False, _div("conc16", 1, 5, 77)))
    todo, res = L5.build(sm, HEADER, "l5o-test")
    p1 = tuple(PROMPTS[1])
    bad = {(p1, tuple(GENS[1][:5] + [77])): (GENS[1][5], 10.0)}      # the oracle prefers the real token by 10 nat
    out = _seal(todo, res, _table(todo, bad))
    assert out["status"] == "FAIL", out["invalid_reasons"]
    assert out["l4_pooled_bad"]["n_bad"] == 1 and out["l4_pooled_bad"]["ok"] is False
    v = tmp_path / "oracle_verdict.json"
    v.write_text(json.dumps({"ok": False, "status": {"l5_oracle": out["status"]}, "results": {"l5_oracle": out}},
                            default=str), encoding="utf-8")
    assert L5.main(["verdict", str(v)]) == 1
    assert L5.summarize(json.loads(v.read_text(encoding="utf-8")))[1]["pooled"]["n_bad"] == 1


def test_wrong_token_in_solo_output_is_judged_on_every_launch():
    """The solo baselines are judged on every launch (review fix: plain solo requests also run over HTTP on reused
    lanes, not the L4 path): a bad token there FAILs, spec or plain."""
    sm = _smokes(("l5b-r1", True, _div("seq", 2, 3, 88)))
    todo, res = L5.build(sm, HEADER, "l5o-test")
    bad = {(tuple(PROMPTS[2]), tuple(GENS[2][:3] + [88])): (GENS[2][3], 10.0)}
    assert _seal(todo, res, _table(todo, bad))["status"] == "FAIL"
    todo2, res2 = L5.build(_smokes(("l5a-r1", False, _div("seq", 2, 3, 88))), HEADER, "l5o-test")
    assert _seal(todo2, res2, _table(todo2, bad))["status"] == "FAIL"


def _drop_ids(j):
    j["token_ids"]["sets"]["conc32"]["2"]["token_ids"] = None


def _no_token_ids(j):
    del j["token_ids"]


def _no_ids_anywhere(j):
    for recs in j["token_ids"]["sets"].values():
        for r in recs.values():
            r["token_ids"] = r["prompt_token_ids"] = None


def _set_not_saved(j):
    del j["token_ids"]["sets"]["shuf8"]


def _count_mismatch(j):
    j["token_ids"]["sets"]["conc16"]["0"]["completion_tokens"] = N + 1


def _usage_missing(j):
    j["token_ids"]["sets"]["conc16"]["1"]["prompt_tokens"] = None


def _lost_request(j):
    del j["token_ids"]["sets"]["conc32"]["3"]


def _mandatory_skipped(j):
    j["checks"]["stag8_complete"] = {"status": "SKIP"}


def _max_tokens_wrong(j):
    j["token_ids"]["sets"]["conc32"]["0"]["max_tokens"] = N - 3


def _max_tokens_missing(j):
    del j["token_ids"]["sets"]["conc32"]["1"]["max_tokens"]


def _verdict_of(tmp_path, out):
    v = tmp_path / "oracle_verdict.json"
    v.write_text(json.dumps({"status": {"l5_oracle": out["status"]}, "results": {"l5_oracle": out}}, default=str),
                 encoding="utf-8")
    return L5.summarize(json.loads(v.read_text(encoding="utf-8")))


def _arms_ok(res):
    """The fast tests' results carry no text_check (no tokenizer): mark it ok so the reader judges the rest."""
    res = copy.deepcopy(res)
    res["text_check"] = {"ok": True}
    return res


ARMS3 = (("l5a-r1", False, None), ("l5a-r2", False, None))


@pytest.mark.parametrize("edit,what", [(_no_token_ids, "no token_ids"), (_no_ids_anywhere, "no request carries ids"),
                                       (_set_not_saved, "has no saved ids"), (_lost_request, "expected"),
                                       (_mandatory_skipped, "mandatory set"), (_max_tokens_wrong, "eq_max_tokens"),
                                       (_max_tokens_missing, "not a positive int")])
def test_harness_problems_are_invalid(edit, what, tmp_path):
    sm = _smokes(ARMS3[0], ("l5a-r2", False, edit), ("l5b-r1", True, None))
    todo, res = L5.build(sm, HEADER, "l5o-test")
    assert any(what in r for r in res["prep_invalid_reasons"]), res["prep_invalid_reasons"]
    assert not res["serving_defects"], res["serving_defects"]
    out = _seal(todo, _arms_ok(res), _table(todo))
    assert out["status"] == "INVALID" and any(what in r for r in out["invalid_reasons"])
    assert _verdict_of(tmp_path, out)[0] == "INVALID"


@pytest.mark.parametrize("edit,what", [(_drop_ids, "while other requests have them"),
                                       (_count_mismatch, "completion_tokens"), (_usage_missing, "usage counts missing")])
def test_serving_defects_fail_and_are_never_invalid(edit, what, tmp_path):
    """Review fix: anomalies in the server's own output are FAIL (no re-run), even when the seal is INVALID."""
    sm = _smokes(ARMS3[0], ("l5a-r2", False, edit), ("l5b-r1", True, None))
    todo, res = L5.build(sm, HEADER, "l5o-test")
    assert any(what in r for r in res["serving_defects"]), res["serving_defects"]
    assert res["health"] is False
    out = _seal(todo, _arms_ok(res), _table(todo))
    assert out["status"] in ("FAIL", "INVALID")
    st, keep = _verdict_of(tmp_path, out)
    assert st == "FAIL" and keep["n_serving_defects"] >= 1
    # a defect plus an unrelated harness INVALID (oracle seal INVALID) is still FAIL at the reader
    bad = _arms_ok(res)
    bad["prep_invalid_reasons"] = ["planted harness reason"]
    out2 = _seal(todo, bad, _table(todo))
    assert out2["status"] == "INVALID" and _verdict_of(tmp_path, out2)[0] == "FAIL"


def test_short_output_is_a_defect_and_a_stop_id_shortens_expected(tmp_path):
    def short(j):
        r = j["token_ids"]["sets"]["conc32"]["1"]
        r["token_ids"], r["completion_tokens"] = r["token_ids"][:6], 6
    todo, res = L5.build(_smokes(ARMS3[0], ("l5a-r2", False, short), ("l5b-r1", True, None)), HEADER, "l5o-test")
    assert any("short output" in d for d in res["serving_defects"])
    out = _seal(todo, _arms_ok(res), _table(todo))
    assert out["status"] == "INVALID" and out["n_compared"] < out["n_expected"]
    assert _verdict_of(tmp_path, out)[0] == "FAIL"

    def stop(j):
        r = j["token_ids"]["sets"]["conc32"]["1"]
        r["token_ids"] = r["token_ids"][:5] + [1]
        r["completion_tokens"], r["finish_reason"] = 6, "stop"
    todo, res = L5.build(_smokes(ARMS3[0], ("l5a-r2", False, stop), ("l5b-r1", True, None)), HEADER, "l5o-test")
    assert 6 in res["expected_tokens"] and not res["serving_defects"]
    out = _seal(todo, _arms_ok(res), _table(todo))
    assert out["status"] == "PASS" and out["n_compared"] == out["n_expected"], out["invalid_reasons"]
    assert _verdict_of(tmp_path, out)[0] == "PASS"


def test_one_token_output_is_flagged_at_todo_time():
    def one(j):
        r = j["token_ids"]["sets"]["conc16"]["0"]
        r["token_ids"], r["completion_tokens"], r["finish_reason"] = [1], 1, "stop"
    todo, res = L5.build(_smokes(("l5a-r1", False, one)), HEADER, "l5o-test")
    assert any("1-token output" in r for r in res["prep_invalid_reasons"])     # before the oracle runs
    out = _seal(todo, res, _table(todo))
    assert out["status"] == "INVALID" and out["control"]["ok"] is None


def test_request_not_whole_is_not_pass():
    def err(j):
        j["token_ids"]["sets"]["stag8"]["1"]["status"] = 500
    todo, res = L5.build(_smokes(("l5a-r1", False, err)), HEADER, "l5o-test")
    assert res["health"] is False
    assert _seal(todo, res, _table(todo))["status"] == "FAIL"


def test_stale_result_tokens_are_invalid():
    todo, res = L5.build(_smokes(("l5a-r1", False, None)), HEADER, "l5o-test")
    bad = copy.deepcopy(res)
    bad["tokens"][0][0] += 1
    assert _seal(todo, bad, _table(todo))["status"] == "INVALID"


def test_solo_vs_solo_report_only():
    sm = _smokes(("l5a-r1", False, None), ("l5a-r2", False, None), ("l5b-r1", True, _div("seq", 0, 2, 199)))
    todo, res = L5.build(sm, HEADER, "l5o-test")
    ss = {(r["a"], r["b"], r["set"]): r for r in res["solo_vs_solo"]}
    assert ss[("l5a-r1", "l5a-r2", "seq")]["n_equal"] == 4
    ab = ss[("l5a-r1", "l5b-r1", "seq")]
    assert ab["n"] == 4 and ab["n_equal"] == 3 and ab["divergent"] == [{"i": 0, "first_div_token": 2, "len": [N, N]}]
    near = {(tuple(PROMPTS[0]), tuple(GENS[0][:2] + [199])): (GENS[0][2], 0.05)}
    assert _seal(todo, res, _table(todo, near))["status"] == "PASS"


def test_stall_sets_are_judged_when_they_ran():
    def stall(j):
        j["config"]["stall_n"] = 2
        j["checks"]["stall_complete"] = {"status": "PASS"}
        sets = j["token_ids"]["sets"]
        sets["stall"] = {"0": _rec(PROMPTS[0], GENS[0]), "1": _rec(PROMPTS[3], GENS[3]), "2": _rec(PROMPTS[0], GENS[0])}
        sets["stall_ref"] = {"0": _rec(PROMPTS[0], GENS[0]), "1": _rec(PROMPTS[3], GENS[3])}
    todo, res = L5.build(_smokes(("l5a-r1", False, stall), ("l5b-r1", True, stall)), HEADER, "l5o-test")
    sets = [(x["run"], x["set"]) for x in res["lanes"]]
    assert sets.count(("l5a-r1", "stall")) == 3 and sets.count(("l5a-r1", "stall_ref")) == 2
    assert sets.count(("l5b-r1", "stall_ref")) == 2
    sb = {(r["run"], r["set"]): r for r in res["solo_vs_batched"]}
    assert sb[("l5a-r1", "stall")]["n_equal"] == 3
    assert _seal(todo, res, _table(todo))["status"] == "PASS"


def _src(lab, spec, sha=None):
    return {"label": lab, "spec": spec, "sha256": sha or hashlib.sha256(lab.encode()).hexdigest()}


RUN_A = {"run_id": "l5a2-x", "runtime": {}}
RUN_B = {"run_id": "l5b2-x", "runtime": {}, "spec": {"enabled": True}}
GOOD = [_src("l5a2-x-r1", False), _src("l5a2-x-r2", False), _src("l5b2-x-r1", True)]


@pytest.mark.parametrize("sources,runs,what", [
    (GOOD[:1] + GOOD[2:], [RUN_A, RUN_B], "1 plain + 1 --spec"),                    # r2 missing
    (GOOD[:2] + [_src("l5b2-x-r1", False)], [RUN_A, RUN_B], "3 plain + 0 --spec"),   # B passed without --spec
    ([GOOD[0], _src("l5a2-x-r2", False, GOOD[0]["sha256"]), GOOD[2]], [RUN_A, RUN_B], "distinct sha256"),  # r1 twice
    (GOOD, [RUN_A], "1 --run-json"),                                                  # B's run.json missing
    (GOOD, [RUN_A, dict(RUN_B, spec={"enabled": False})], "one of each"),             # no spec launch
    (GOOD, [RUN_A, dict(RUN_B, run_id="l5a2-x")], "distinct"),
    ([GOOD[0], GOOD[1], _src("l5a2-x-r3", True)], [RUN_A, RUN_B], "not named l5b2-x-*"),  # spec JSON from launch A
])
def test_arms_problems_refuse_inputs_that_are_not_the_rule(sources, runs, what):
    assert L5.arms_problems(GOOD, [RUN_A, RUN_B]) == []
    bad = L5.arms_problems(sources, runs)
    assert any(what in b for b in bad), bad


def test_todo_cli_refuses_wrong_arms_before_any_oracle_work(tmp_path):
    paths = []
    for lab in ("l5a2-x-r1", "l5a2-x-r2"):
        f = tmp_path / f"{lab}.json"
        f.write_text(json.dumps(_smoke()), encoding="utf-8")
        paths.append(str(f))
    ra = tmp_path / "ra.json"
    ra.write_text(json.dumps(RUN_A), encoding="utf-8")
    # 2 plain, no --spec, one run.json: refused (exit 2) with no files written
    assert L5.main(["todo", *paths, "--run-json", str(ra), "--out-dir", str(tmp_path / "o"), "--run-id", "x",
                    "--tokenizer-dir", "none"]) == 2
    assert not (tmp_path / "o").exists()


def test_verdict_reader_needs_text_check_and_the_rule_arms(tmp_path):
    sm = _smokes(("l5a-r1", False, None), ("l5a-r2", False, None), ("l5b-r1", True, None))
    todo, res = L5.build(sm, HEADER, "l5o-test")
    out = _seal(todo, res, _table(todo))
    assert out["status"] == "PASS"
    st, keep = _verdict_of(tmp_path, out)                     # no tokenizer -> text_check ok None
    assert st == "INVALID" and any("text_check" in r for r in keep["reader_invalid"])
    assert _verdict_of(tmp_path, _seal(todo, _arms_ok(res), _table(todo)))[0] == "PASS"
    two = _arms_ok(res)
    two["sources"] = two["sources"][:2]                         # a todo built from 2 JSONs only
    st, keep = _verdict_of(tmp_path, _seal(todo, two, _table(todo)))
    assert st == "INVALID" and any("plain" in r for r in keep["reader_invalid"])


def _text_lane(tok, prompt_text, gen_text, eos=True):
    p = [int(t) for t in tok.encode(prompt_text, allow_special=False)]
    g = [int(t) for t in tok.encode(gen_text, allow_special=False)] + ([tok.control_ids["eos"]] if eos else [])
    return {"run": "l5a2-x-r1", "set": "conc16", "i": 0, "prompt": p, "gen": g, "prompt_text": prompt_text,
            "text": gen_text, "reasoning": ""}


def test_text_check_ties_ids_to_the_texts_with_the_served_tokenizer():
    """Review fix: the judged ids must be the prompt the client sent and the text it received (real fixture
    tokenizer, the server's OutputParser); a mismatch is a serving defect, a missing text leaves it undecided."""
    from ergo_tpu.runtime.worker import load_tokenizer
    tok = load_tokenizer(str(ROOT / "fixtures" / "tokenizer"))
    good = _text_lane(tok, "Passage 3: the river bends twice before the sea.", " It then splits into three arms.")
    rep, bad = L5.text_check([good], tok)
    assert rep["ok"] is True and bad == [] and rep["n_checked"] == 1
    swapped = dict(good, text=" Something else entirely.")                 # ids of one output, text of another
    rep, bad = L5.text_check([good, swapped], tok)
    assert rep["ok"] is False and len(bad) == 1 and "text the client received" in bad[0]
    wrong_prompt = dict(good, prompt=good["prompt"][:-1] + [good["prompt"][-1] + 1])
    rep, bad = L5.text_check([wrong_prompt], tok)
    assert rep["ok"] is False and "prompt_token_ids" in bad[0]
    rep, bad = L5.text_check([dict(good, text=None)], tok)
    assert rep["ok"] is None and rep["n_missing_text"] == 1 and bad == []
    assert L5.text_check([good], None)[0]["ok"] is None
    # through build: the mismatch lands in serving_defects (FAIL), health false
    sm = _smokes(("l5a-r1", False, None))
    lanes, _, _, _ = L5.collect(sm)
    assert lanes and lanes[0]["text"] is None                               # designed records carry no text


def test_verdict_reader_missing_gate_is_invalid(tmp_path):
    v = tmp_path / "v.json"
    v.write_text(json.dumps({"ok": False, "refused": ["no shard manifest"]}), encoding="utf-8")
    assert L5.main(["verdict", str(v)]) == 3


def test_header_refuses_runs_that_disagree_on_the_oracle_settings(tmp_path):
    with pytest.raises(ValueError, match="disagree"):
        L5.make_header([{"runtime": {"mxfp8_act": True}}, {"runtime": {"mxfp8_act": False}}], str(tmp_path),
                       "none", None)


def test_todo_cli_refuses_without_smokes(tmp_path):
    assert L5.main(["todo", "--out-dir", str(tmp_path), "--run-id", "x", "--run-json", str(tmp_path / "no.json")]) == 2


# ------------------------------------------------------------------------------------------------ --arms lc3v3
LC3 = ["lc3v3-o-r1-20261206-010000", "lc3v3-q-r1-20261206-011000", "lc3v3-q-r2-20261206-012000",
       "lc3v3-o-r2-20261206-013000", "lc3v3-o-r3-20261206-014000", "lc3v3-q-r3-20261206-015000"]
LONG = [12 + (k % 200) for k in range(L5.ORACLE_MAX_TOKENS)]       # prompt + max_tokens N > the oracle cap


def _lc3_run(lab, **kw):
    arm = lab.split("-")[1]
    r = {"run_id": lab, "commit": "c" * 40, "mode": "serve", "spec": {},
         "runtime": dict(L5.LC3V3_RUNTIME[arm], expert_placement="configs/placement/rs1.json")}
    r.update(kw)
    return r


def _with_stall(edit=None):
    """serve_smoke with the LC3 stall set: 2 short chats + the long prompt at i 1, solo refs stall_ref 0 / 1."""
    def ed(j):
        j["config"]["stall_n"] = 2
        j["checks"]["stall_complete"] = {"status": "PASS"}
        j["token_ids"]["max_seq"] = 32768                                  # the served max_seq (LONG fits)
        sets = j["token_ids"]["sets"]
        sets["stall"] = {"0": _rec(PROMPTS[0], GENS[0]), "1": _rec(LONG, GENS[3]), "2": _rec(PROMPTS[0], GENS[0])}
        sets["stall_ref"] = {"0": _rec(PROMPTS[0], GENS[0]), "1": _rec(LONG, GENS[3])}
        if edit is not None:
            edit(j)
    return ed


def _lc3_smokes(edits=None):
    edits = edits or {}
    return _smokes(*[(lab, False, _with_stall(edits.get(lab))) for lab in LC3])


LC3_SRC = [_src(lab, False) for lab in LC3]
LC3_RUNS = [_lc3_run(lab) for lab in LC3]


def test_lc3v3_arms_accept_the_rotated_ab_and_l5v2_checks_are_unchanged():
    assert L5.lc3v3_problems(LC3_SRC, LC3_RUNS) == [] and L5.lc3v3_problems(LC3_SRC) == []
    assert L5.arms_problems_for("lc3v3", LC3_SRC, LC3_RUNS) == []
    assert L5.arms_problems_for("l5v2", LC3_SRC, LC3_RUNS)             # the L5 v2 arms still refuse this set
    assert L5.arms_problems_for("l5v2", GOOD, [RUN_A, RUN_B]) == []
    assert L5.arms_problems_for("lc3v3", GOOD, [RUN_A, RUN_B])          # and LC3 v3 refuses the L5 v2 set
    assert L5.arms_problems_for("nope", GOOD)


def _swap_utc(i, j):
    a, b = LC3[i].rsplit("-", 2), LC3[j].rsplit("-", 2)
    return a[0] + "-" + "-".join(b[1:]), b[0] + "-" + "-".join(a[1:])


@pytest.mark.parametrize("sources,runs,what", [
    (LC3_SRC[:5], None, "5 plain + 0 --spec"),
    (LC3_SRC[:5] + [_src(LC3[5], True)], None, "5 plain + 1 --spec"),
    (LC3_SRC[:5] + [_src(LC3[5], False, LC3_SRC[0]["sha256"])], None, "distinct sha256"),
    (LC3_SRC[:5] + [_src("lc3-q-r3-20261206-015000", False)], None, "is not named lc3v3-"),
    ([_src(x, False) for x in (*_swap_utc(0, 1), *LC3[2:])], None, "is not O Q | Q O | O Q"),   # Q first
    (LC3_SRC[:5] + [_src("lc3v3-q-r2-20261206-015000", False)], None, "is not O Q | Q O | O Q"),  # r2 twice
    (LC3_SRC, LC3_RUNS[:5], "5 --run-json"),
    (LC3_SRC, LC3_RUNS[:5] + [_lc3_run("lc3v3-q-r3-20261206-015001")], "are not the smoke labels"),
    (LC3_SRC, LC3_RUNS[:5] + [_lc3_run(LC3[5], commit="d" * 40)], "one launch commit"),
    (LC3_SRC, LC3_RUNS[:5] + [_lc3_run(LC3[5], mode="gate")], "not serve"),
    (LC3_SRC, LC3_RUNS[:5] + [_lc3_run(LC3[5], spec={"enabled": True})], "spec.enabled"),
    (LC3_SRC, LC3_RUNS[:5] + [_lc3_run(LC3[5], runtime_preset="serve-short-calls")], "no --preset"),
    (LC3_SRC, LC3_RUNS[:5] + [_lc3_run(LC3[5], runtime=dict(LC3_RUNS[5]["runtime"], call_len_table=[]))],
     "call_len_table"),
    (LC3_SRC, [_lc3_run(LC3[0], runtime=dict(LC3_RUNS[0]["runtime"], prefill_interleave=True))] + LC3_RUNS[1:],
     "['prefill_interleave'] differ from arm O"),
    (LC3_SRC, [_lc3_run(LC3[0], runtime=dict(LC3_RUNS[0]["runtime"], flight_recorder_path=None))] + LC3_RUNS[1:],
     "flight_recorder_path"),
    (LC3_SRC, LC3_RUNS[:5] + [_lc3_run(LC3[5], runtime=dict(LC3_RUNS[5]["runtime"], prefill_budget_chunks=2))],
     "['prefill_budget_chunks'] differ from arm Q"),                    # an extra override is not the arm
    (LC3_SRC, LC3_RUNS[:5] + [_lc3_run(LC3[5], runtime=dict(L5.LC3V3_RUNTIME["q"]))], "['expert_placement']"),
])
def test_lc3v3_arms_refuse_inputs_that_are_not_the_ab(sources, runs, what):
    bad = L5.lc3v3_problems(sources, runs)
    assert any(what in b for b in bad), bad


def test_lc3v3_todo_must_run_from_the_launch_commit_tree(tmp_path):
    c = "0123456789ab" + "c" * 28
    assert L5.lc3v3_tree_problem(c, tmp_path / "0123456789ab") is None
    assert "not the launch commit's staged tree" in L5.lc3v3_tree_problem(c, tmp_path / "0123456789ac")
    assert "40-hex" in L5.lc3v3_tree_problem("0123456789ab", tmp_path / "0123456789ab")
    assert L5.lc3v3_tree_problem(c) is not None                          # this checkout is not .../src/<sha12>


def test_lc3v3_build_holds_back_only_the_long_stall_lanes_and_reads_pass(tmp_path):
    todo, res = L5.build(_lc3_smokes(), dict(HEADER, launch_commit="c" * 40), "lc3v3o-test", arms="lc3v3")
    assert res["arms"] == "lc3v3" and not res["prep_invalid_reasons"] and not res["serving_defects"]
    assert res["launch_commit"] == "c" * 40
    held = res["not_oracle_judged"]
    assert len(held) == 12 and {(h["set"], h["i"]) for h in held} == {("stall", 1), ("stall_ref", 1)}
    assert all(len(it["prompt"]) + N <= L5.ORACLE_MAX_TOKENS for it in todo["items"])
    per_run = sum(SETS.values()) + 2 + 1                                  # sets + 2 stall shorts + stall_ref/0
    assert len(todo["items"]) == 6 * per_run == len(res["lanes"]) == len(res["tokens"])
    sb = {(r["run"], r["set"]): r for r in res["solo_vs_batched"]}
    assert sb[(LC3[0], "stall")]["n"] == 3 and sb[(LC3[0], "stall")]["n_equal"] == 3   # long lane still reported
    out = _seal(todo, _arms_ok(res), _table(todo))
    assert out["status"] == "PASS", out["invalid_reasons"]
    st, keep = _verdict_of_arms(tmp_path, out, "lc3v3")
    assert st == "PASS" and keep["failing_arms"] == [] and keep["n_not_oracle_judged"] == 12, keep["reader_invalid"]
    assert keep["launch_commit"] == "c" * 40 and keep["arms"] == "lc3v3"
    st, keep = _verdict_of_arms(tmp_path, out, "l5v2")                   # the default reader refuses it
    assert st == "INVALID" and any("arms 'lc3v3'" in x for x in keep["reader_invalid"])
    bad = copy.deepcopy(out)
    bad["not_oracle_judged"] = bad["not_oracle_judged"][1:]              # a run's held list tampered
    assert _verdict_of_arms(tmp_path, bad, "lc3v3")[0] == "INVALID"


def _verdict_of_arms(tmp_path, out, arms, *extra):
    v = tmp_path / "oracle_verdict.json"
    v.write_text(json.dumps({"status": {"l5_oracle": out["status"]}, "results": {"l5_oracle": out}}, default=str),
                 encoding="utf-8")
    rc = L5.main(["verdict", str(v), "--arms", arms, *extra])
    ef = L5._expect_list(extra[1]) if extra else None
    st, keep = L5.summarize(json.loads(v.read_text(encoding="utf-8")), arms, ef)
    assert rc == L5.VERDICT_EXIT.get(st, 3)
    return st, keep


def test_l5v2_result_is_invalid_under_the_lc3v3_reader(tmp_path):
    sm = _smokes(("l5a-r1", False, None), ("l5a-r2", False, None), ("l5b-r1", True, None))
    todo, res = L5.build(sm, HEADER, "l5o-test")
    assert res["arms"] == "l5v2" and res["not_oracle_judged"] == []
    out = _seal(todo, _arms_ok(res), _table(todo))
    assert _verdict_of(tmp_path, out)[0] == "PASS"
    st, keep = _verdict_of_arms(tmp_path, out, "lc3v3")
    assert st == "INVALID" and keep["reader_invalid"]
    legacy = copy.deepcopy(out)
    del legacy["arms"]                                                   # an L5 v2 result written before --arms
    assert _verdict_of(tmp_path, legacy)[0] == "PASS"


def test_lc3v3_failures_are_attributed_to_the_arm(tmp_path):
    todo, res = L5.build(_lc3_smokes({LC3[1]: _div("conc32", 3, 4, 199)}), HEADER, "lc3v3o-test", arms="lc3v3")
    far = {(tuple(PROMPTS[3]), tuple(GENS[3][:4] + [199])): (GENS[3][4], 10.0)}  # one BAD row (gap 10 nat)
    out = _seal(todo, _arms_ok(res), _table(todo, far))
    assert out["status"] == "FAIL" and out["l4_pooled_bad"]["ok"] is False
    st, keep = _verdict_of_arms(tmp_path, out, "lc3v3")
    assert st == "FAIL" and keep["failing_arms"] == ["Q"]
    assert {(x["run"], x["set"], x["i"]) for x in keep["failing_lanes"]} == {(LC3[1], "conc32", 3)}


def test_lc3v3_defects_in_held_lanes_still_fail_and_other_long_lanes_are_invalid(tmp_path):
    def long_short(j):                                                    # the held long lane is short: a defect
        r = j["token_ids"]["sets"]["stall"]["1"]
        r["token_ids"], r["completion_tokens"] = r["token_ids"][:5], 5
    todo, res = L5.build(_lc3_smokes({LC3[3]: long_short}), HEADER, "lc3v3o-test", arms="lc3v3")
    assert any(d.startswith(f"{LC3[3]}/stall/1: short output") for d in res["serving_defects"])
    assert res["health"] is False
    st, keep = _verdict_of_arms(tmp_path, _seal(todo, _arms_ok(res), _table(todo)), "lc3v3")
    assert st == "FAIL" and keep["defect_arms"] == ["O"]

    def long_conc(j):
        j["token_ids"]["sets"]["conc16"]["0"] = _rec(LONG, GENS[0])
    todo, res = L5.build(_lc3_smokes({LC3[0]: long_conc}), HEADER, "lc3v3o-test", arms="lc3v3")
    assert any("ORACLE_MAX_TOKENS" in x for x in res["prep_invalid_reasons"])
    assert all(len(it["prompt"]) + N <= L5.ORACLE_MAX_TOKENS for it in todo["items"])

    def no_stall(j):
        j["checks"]["stall_complete"] = {"status": "SKIP"}
    _, res = L5.build(_lc3_smokes({LC3[2]: no_stall}), HEADER, "lc3v3o-test", arms="lc3v3")
    assert any(f"{LC3[2]}/stall: mandatory set (lc3v3)" in x for x in res["prep_invalid_reasons"])


def test_todo_cli_lc3v3_refuses_wrong_arms_before_any_oracle_work(tmp_path):
    args = []
    for lab in LC3[:5]:
        f = tmp_path / f"{lab}.json"
        f.write_text(json.dumps(_smoke(_with_stall())), encoding="utf-8")
        args.append(str(f))
    for r in LC3_RUNS[:5]:
        f = tmp_path / f"run-{r['run_id']}.json"
        f.write_text(json.dumps(r), encoding="utf-8")
        args += ["--run-json", str(f)]
    assert L5.main(["todo", *args, "--arms", "lc3v3", "--out-dir", str(tmp_path / "o"), "--run-id", "x",
                    "--tokenizer-dir", "none"]) == 2
    assert not (tmp_path / "o").exists()


# ------------------------------------------------------------------------------------------------ L5-4 soak arms
SK = L5._soak_mod()
ATTEMPT1 = ROOT / "tests" / "fixtures" / "recorded" / "l5s1-20261205-110954-s1.json"
SOAK_CFG = ["--n", "16", "--len-mix", "40,90", "--mt-mix", "16,24", "--needle-len", "0"]
SOAK_RUN = {"run_id": "l5s1-x", "commit": "c" * 40, "mode": "serve", "runtime_preset": None,
            "spec": {"enabled": False}, "runtime": dict(SK.EXPECTED_RUNTIME), "control": {}}
LOOP_UNIT, PROSE = " ab. ", (" The valley holds a quiet river, three old farms, a mill that grinds barley in "
                             "autumn, and a road that climbs north past orchards toward the pass and the lake.")


def _stok():
    from ergo_tpu.runtime.worker import load_tokenizer
    return load_tokenizer(str(ROOT / "fixtures" / "tokenizer"))


def _parse(tok, ids):
    from ergo_tpu.serving.parse import OutputParser
    ps = OutputParser(False, tok)
    d, f = ps.feed(ids), ps.finish()
    return d["content"] + f["content"]


def _soak_json(tok, run_id="l5s1-x", loops=(), edit=None, v3=True):
    """A serve_soak JSON of the small plan: every greedy soak request in `loops` emits a periodic text (loop_flag),
    every other request prose; prompt sha / prompt-id count + sha as the client records them."""
    a = SK.build_parser().parse_args(["--run-id", run_id, "--out", "x"] + SOAK_CFG)
    plan, max_seq, chars, pt = SK.build_plan(a), 4096, 2000, 400
    cpt = SK.calibrated_cpt(chars, pt)
    recs = []
    for k, p in enumerate(plan):
        text = SK.plan_prompt(p, max_seq, cpt)
        ids = [int(t) for t in tok.encode(text, allow_special=False)]
        src = LOOP_UNIT * 40 if p["i"] in loops else PROSE * 3
        g = [int(t) for t in tok.encode(src, allow_special=False)][:p["max_tokens"]]
        recs.append({"kind": "soak", "k": k, "i": p["i"], "target_len": p["target_len"],
                     "max_tokens": p["max_tokens"], "sampled": p["sampled"], "prompt_sha": SK.text_sha(text),
                     "status": 200, "done": True, "finish_reason": "length", "error": None,
                     "prompt_tokens": len(ids), "completion_tokens": len(g), "n_prompt_ids": len(ids),
                     "prompt_ids_sha": SK.ids_sha(ids), "token_ids": g, "text": _parse(tok, g)})
    flagged = sorted(r["i"] for r in recs if SK.loop_flag(r))
    j = {"verdict": "PENDING-ORACLE" if flagged else "PASS", "run_id": run_id, "config": vars(a),
         "checks": {"calibrate": {"status": "PASS", "detail": {"chars": chars, "prompt_tokens": pt}}},
         "metrics": {"max_seq": max_seq, "chars_per_token": round(cpt, 3),
                     "run_json": {"run_id": run_id, "commit": SOAK_RUN["commit"]}}, "requests": recs}
    if v3:
        j["oracle_select"] = {"flagged": flagged, "sample": SK.oracle_sample(plan, flagged)}
        j["client_sha256"] = SK.client_sha256()
    if edit is not None:
        edit(j)
    return j


def _soaks(tok, specs):
    """specs: (label, loops, edit) -> soak sources as load_soaks makes them."""
    out = []
    for lab, loops, ed in specs:
        rid = lab.rsplit("-s", 1)[0]
        j = _soak_json(tok, rid, loops, ed)
        out.append({"label": lab, "path": f"{lab}.json", "sha256": hashlib.sha256(lab.encode()).hexdigest(),
                    "spec": False, "verdict": j["verdict"], "run_id": rid, "json": j})
    return out


def _greedy(tok, n=2):
    """The first n greedy soak plan indices of the small plan."""
    a = SK.build_parser().parse_args(["--run-id", "x", "--out", "x"] + SOAK_CFG)
    return sorted(p["i"] for p in SK.build_plan(a) if not p["sampled"])[:n]


def _soak_header(todo_lanes_ids):
    v = max(todo_lanes_ids) + 8
    return dict(HEADER, vocab_size=v, special_ids=[i for i in SPECIAL if i not in set(todo_lanes_ids)])


def _soak_table(todo, v, off=None):
    """off: {(prompt, row k): token (oracle prefers it by 4 nat: BAD) | (token, logit) (by logit - 10 nat)}."""
    off, table = off or {}, {}
    for it in todo["items"]:
        p, g = it["prompt"], it["gen"]
        lg = np.zeros((len(p) + len(g) - 1, v), np.float32)
        for k, t in enumerate(g):
            lg[len(p) - 1 + k, t] = 10.0
            if (tuple(p), k) in off:
                o = off[(tuple(p), k)]
                tk, val = o if isinstance(o, tuple) else (o, 14.0)
                lg[len(p) - 1 + k, tk] = val          # oracle prefers another token
        table[tuple(p + g[:-1])] = lg
    return table


def _soak_build_and_seal(tok, soaks, arms, off=None):
    probe, _ = L5.build_soak(soaks, HEADER, "l5m-test", tokenizer=tok, arms=arms)
    ids = [t for it in probe["items"] for t in it["prompt"] + it["gen"]] or [0]
    hdr = _soak_header(ids)
    todo, res = L5.build_soak(soaks, hdr, "l5m-test", tokenizer=tok, arms=arms)
    return todo, res, _seal(todo, res, _soak_table(todo, hdr["vocab_size"], off))


def test_soak_prompts_rebuild_exactly_from_the_attempt1_json():
    """The mechanism test's input: every soak prompt of attempt 1 is rebuilt byte-exactly from the JSON (plan from
    config, chars per token from the calibration), loop_flag selects exactly its 5 flagged greedy requests, and
    without the served tokenizer nothing is judged (INVALID)."""
    j = json.loads(ATTEMPT1.read_text(encoding="utf-8"))
    import types
    plan = SK.build_plan(types.SimpleNamespace(**j["config"]))
    cal = j["checks"]["calibrate"]["detail"]
    cpt = SK.calibrated_cpt(cal["chars"], cal["prompt_tokens"])
    byi = {p["i"]: p for p in plan if p["kind"] == "soak"}
    soak_recs = [r for r in j["requests"] if r["kind"] == "soak"]
    assert len(soak_recs) == 128
    assert all(SK.text_sha(SK.plan_prompt(byi[r["i"]], j["metrics"]["max_seq"], cpt)) == r["prompt_sha"]
               for r in soak_recs)
    assert sorted(r["i"] for r in j["requests"] if SK.loop_flag(r)) == [30, 42, 46, 59, 102]
    src = L5.load_soaks([str(ATTEMPT1)])
    assert src[0]["sha256"] == "fa0e38ebd228b5180521fd5363860932732b68f84259aa16155b38eb66e339b9"
    a1_run = dict(SOAK_RUN, run_id="l5s1-20261205-110954", commit="d35442724e1f8143d4d9bbaadbaa81e0cdbc4970")
    assert L5.soak_problems("soakmech", src, [a1_run]) == []
    assert any("metrics.run_json" in x for x in L5.soak_problems("soakmech", src, [dict(a1_run, commit="c" * 40)]))
    lanes, prep, defects, sel = L5.soak_collect(src, "soakmech", None)
    assert lanes == [] and defects == [] and len(prep) == 5 and all("never judged" in x for x in prep)
    assert sel == {"l5s1-20261205-110954-s1": {"flagged": [30, 42, 46, 59, 102], "sample": [], "not_judged": []}}
    # the gating loop onset of the 5 saved outputs: every one is token-periodic from row 0
    byi_r = {r["i"]: r for r in soak_recs}
    assert [L5.loop_onset(byi_r[i]["token_ids"]) for i in (30, 42, 46, 59, 102)] == [
        (0, 41), (0, 16), (0, 23), (0, 26), (0, 31)]
    assert not any(SK.loop_over_cap(r) for r in soak_recs)
    # fixtures/tokenizer is the Ergo tokenizer: the 5 rebuilt prompts give exactly the engine's recorded prompt ids
    # (count + sha), and the server's parser over the saved ids gives exactly the texts the client received
    tok = _stok()
    lanes, prep, defects, _ = L5.soak_collect(src, "soakmech", tok)
    assert prep == [] and defects == [] and [ln["i"] for ln in lanes] == [30, 42, 46, 59, 102]
    assert [len(ln["prompt"]) for ln in lanes] == [1010, 2109, 4204, 7995, 2111]
    assert [len(ln["gen"]) for ln in lanes] == [128, 128, 128, 256, 128]
    assert L5.text_check(lanes, tok)[0]["ok"] is True
    assert max(len(ln["prompt"]) + ln["n_new"] for ln in lanes) == 8251 <= SK.SOAK_ORACLE_MAX_TOKENS
    # a tokenizer that encodes differently misses the recorded sha -> INVALID, never judged
    shifted = types.SimpleNamespace(encode=lambda t, allow_special=False: [x + 1 for x in tok.encode(t)])
    lanes, prep, _, _ = L5.soak_collect(src, "soakmech", shifted)
    assert lanes == [] and len(prep) == 5 and all("served-tokenizer prompt ids" in x for x in prep)
    assert "soakv3 needs 3" in L5.soak_problems("soakv3", src)[0]


def test_soakmech_judges_exactly_the_flagged_loops_pass_and_fail(tmp_path):
    tok = _stok()
    loops = _greedy(tok, 2)
    soaks = _soaks(tok, [("l5s1-x-s1", loops, None)])
    todo, res, out = _soak_build_and_seal(tok, soaks, "soakmech")
    assert [(ln["i"], ln["role"]) for ln in res["lanes"]] == [(i, "flagged") for i in loops]
    assert res["prep_invalid_reasons"] == [] and res["serving_defects"] == [] and res["text_check"]["ok"] is True
    j = soaks[0]["json"]
    for it, i in zip(todo["items"], loops):                     # prompt = served-tokenizer ids of the rebuilt text
        r = next(x for x in j["requests"] if x["i"] == i)
        assert len(it["prompt"]) == r["n_prompt_ids"] and SK.ids_sha(it["prompt"]) == r["prompt_ids_sha"]
        assert it["gen"] == r["token_ids"]
    assert out["status"] == "PASS" and out["control"]["ok"] is False
    st, keep = _verdict_of_arms(tmp_path, out, "soakmech")
    assert st == "PASS" and [len(s["lanes"]) for s in keep["per_sequence"]] == [1, 1]
    assert _verdict_of_arms(tmp_path, out, "l5v2")[0] == "INVALID"           # other readers refuse it
    assert _verdict_of_arms(tmp_path, out, "soakv3")[0] == "INVALID"
    # an oracle that disagrees on many loop tokens by 4 nat (>= 3.8 BAD) -> FAIL
    p0 = tuple(todo["items"][0]["prompt"])
    off = {(p0, k): 5 for k in range(len(todo["items"][0]["gen"]))}
    _, _, bad = _soak_build_and_seal(tok, soaks, "soakmech", off)
    assert bad["status"] == "FAIL" and _verdict_of_arms(tmp_path, bad, "soakmech")[0] == "FAIL"
    tampered = copy.deepcopy(out)
    tampered["lanes"] = tampered["lanes"][:1]                                 # judged != the selection
    assert any("soak_selection" in x for x in _verdict_of_arms(tmp_path, tampered, "soakmech")[1]["reader_invalid"])


def _set_req(i, **kw):
    def ed(j):
        next(r for r in j["requests"] if r["i"] == i).update(kw)
    return ed


@pytest.mark.parametrize("field,value,what", [
    ("prompt_sha", "0" * 16, "rebuilt prompt text sha"),
    ("prompt_ids_sha", "0" * 16, "served-tokenizer prompt ids"),
    ("target_len", 41, "plan's greedy item"),
])
def test_soak_prompt_mismatch_is_invalid_and_never_judged(field, value, what):
    tok = _stok()
    loops = _greedy(tok, 2)
    soaks = _soaks(tok, [("l5s1-x-s1", loops, _set_req(loops[0], **{field: value}))])
    _, res = L5.build_soak(soaks, HEADER, "l5m-test", tokenizer=tok, arms="soakmech")
    assert [ln["i"] for ln in res["lanes"]] == loops[1:]
    assert any(what in x for x in res["prep_invalid_reasons"]), res["prep_invalid_reasons"]
    assert res["serving_defects"] == []


def test_soak_n_prompt_ids_mismatch_and_serving_defects():
    tok = _stok()
    loops = _greedy(tok, 2)
    one = _soaks(tok, [("l5s1-x-s1", loops, _set_req(loops[0], n_prompt_ids=3))])
    _, res = L5.build_soak(one, HEADER, "l5m-test", tokenizer=tok, arms="soakmech")
    assert any("prompt ids" in x for x in res["prep_invalid_reasons"]) and len(res["lanes"]) == 1
    for ed, what in ((_set_req(loops[0], completion_tokens=3), "usage completion_tokens"),
                     (_set_req(loops[0], text=" ab. ab. ab. ab. ab."), "text the client received")):   # a loop
        _, res = L5.build_soak(_soaks(tok, [("l5s1-x-s1", loops, ed)]), HEADER, "l5m-test", tokenizer=tok,
                               arms="soakmech")
        assert any(what in x for x in res["serving_defects"]), res["serving_defects"]
        assert res["health"] is False
    _, res = L5.build_soak(_soaks(tok, [("l5s1-x-s1", [], None)]), HEADER, "l5m-test", tokenizer=tok,
                           arms="soakmech")
    assert res["lanes"] == [] and "no judged request" in res["prep_invalid_reasons"]


def test_soakv3_judges_flagged_plus_the_sample_of_every_run(tmp_path):
    tok = _stok()
    loops = _greedy(tok, 1)
    specs = [("l5s1-x-s1", loops, None), ("l5s1-x-s2", loops, None), ("l5s2-x-s3", (), None)]
    soaks = _soaks(tok, specs)
    runs = [SOAK_RUN, dict(SOAK_RUN, run_id="l5s2-x")]
    assert L5.soak_problems("soakv3", soaks, runs) == []
    todo, res, out = _soak_build_and_seal(tok, soaks, "soakv3")
    for s in soaks:
        sel = res["soak_selection"][s["label"]]
        assert sel["flagged"] == ([] if s["label"].endswith("s3") else loops)
        assert len(sel["sample"]) == SK.ORACLE_SAMPLE_N and not set(sel["sample"]) & set(sel["flagged"])
        assert sorted(ln["i"] for ln in res["lanes"] if ln["run"] == s["label"]) == sorted(
            sel["flagged"] + sel["sample"])
    assert res["prep_invalid_reasons"] == [] and out["n_sequences"] < len(res["lanes"])   # identical runs dedup
    st, keep = _verdict_of_arms(tmp_path, out, "soakv3")
    assert st == "PASS", keep
    # a client whose sample differs from the plan's, or an old client without oracle_select: INVALID
    bad = _soaks(tok, [specs[0], specs[1], ("l5s2-x-s3", (), lambda j: j["oracle_select"].update(sample=[0]))])
    assert any("oracle_select.sample" in x for x in L5.build_soak(bad, HEADER, "t", tokenizer=tok,
                                                                  arms="soakv3")[1]["prep_invalid_reasons"])
    old = _soaks(tok, [specs[0], specs[1], ("l5s2-x-s3", (), lambda j: j.pop("oracle_select"))])
    assert any("v3 client" in x for x in L5.build_soak(old, HEADER, "t", tokenizer=tok,
                                                       arms="soakv3")[1]["prep_invalid_reasons"])


@pytest.mark.parametrize("mutate,runs_mut,what", [
    (lambda s: s[:2], None, "soakv3 needs 3"),
    (lambda s: [s[0], s[1], dict(s[2], label="l5s1-x-s3", run_id="l5s1-x")], None, "A != B"),
    (lambda s: [s[0], s[1], dict(s[2], verdict="FAIL")], None, "verdict 'FAIL'"),
    (lambda s: [s[0], s[1], dict(s[2], sha256=s[0]["sha256"])], None, "distinct sha256"),
    (lambda s: [s[0], s[1], dict(s[2], label="l5s2-x-final")], None, "is not named"),
    (lambda s: s, lambda r: r[:1], "1 --run-json"),
    (lambda s: s, lambda r: [r[0], dict(r[1], commit="d" * 40)], "one launch commit"),
    (lambda s: s, lambda r: [r[0], dict(r[1], runtime={"compile_census_skip": ["kv_copy"]})], "not the soak arm"),
    (lambda s: s, lambda r: [r[0], dict(r[1], run_id="l5s3-x")], "not the soak launches"),
])
def test_soakv3_arms_refuse_inputs_that_are_not_the_rule(mutate, runs_mut, what):
    src = [{"label": lab, "sha256": hashlib.sha256(lab.encode()).hexdigest(), "spec": False, "verdict": v,
            "run_id": lab.rsplit("-s", 1)[0]}
           for lab, v in (("l5s1-x-s1", "PASS"), ("l5s1-x-s2", "PENDING-ORACLE"), ("l5s2-x-s3", "PASS"))]
    runs = [SOAK_RUN, dict(SOAK_RUN, run_id="l5s2-x")]
    assert L5.soak_problems("soakv3", src, runs) == []
    bad = L5.soak_problems("soakv3", mutate(src), runs_mut(runs) if runs_mut else runs)
    assert any(what in b for b in bad), bad


def test_soak_cli_refuses_mixed_inputs_before_any_oracle_work(tmp_path):
    tok = _stok()
    f = tmp_path / "l5s1-x-s1.json"
    f.write_text(json.dumps(_soak_json(tok, "l5s1-x", _greedy(tok, 1))), encoding="utf-8")
    sm = tmp_path / "l5a2-x-r1.json"
    sm.write_text(json.dumps(_smoke()), encoding="utf-8")
    rj = tmp_path / "run.json"
    rj.write_text(json.dumps(SOAK_RUN), encoding="utf-8")
    common = ["--run-json", str(rj), "--out-dir", str(tmp_path / "o"), "--run-id", "x", "--tokenizer-dir", "none"]
    assert L5.main(["todo", str(sm), "--soak", str(f), "--arms", "soakmech", *common]) == 2   # smoke + soak arm
    assert L5.main(["todo", str(sm), "--soak", str(f), *common]) == 2                         # --soak under l5v2
    assert L5.main(["todo", "--soak", str(f), "--arms", "soakv3", *common]) == 2              # 1 JSON for v3
    assert not (tmp_path / "o").exists()


def test_loop_onset():
    assert L5.loop_onset([1, 2, 3, 1, 2, 3, 1]) == (0, 3)
    assert L5.loop_onset([5, 1, 2, 1, 2]) == (1, 2)
    assert L5.loop_onset([1, 2, 3, 4]) is None and L5.loop_onset([]) is None and L5.loop_onset([7]) is None
    assert L5.loop_onset([1, 2, 1, 2, 1, 2]) == (0, 2) and L5.loop_onset([4, 4]) == (0, 1)


def _flagged_seq(out):
    """(sequence index, lane index, onset end row s + p) of the first flagged lane of a sealed soak result."""
    li = next(x for x, ln in enumerate(out["lanes"]) if ln["role"] == "flagged")
    st, p = L5.loop_onset(out["tokens"][li])
    return out["lane_sequence"][li], li, st + p


def test_soak_onset_window_is_gating(tmp_path):
    """Flagged lanes: a BAD row in the onset window [0, s + p] = FAIL even when the seal passes; the re-entry row
    s + p off-argmax (non-near-tie, < 3.8 nat) = INCONCLUSIVE (exit 4); no token period = INCONCLUSIVE; an oracle
    entry without row lists = INVALID."""
    tok = _stok()
    loops = _greedy(tok, 2)
    soaks = _soaks(tok, [("l5s1-x-s1", loops, None)])
    todo, res, out = _soak_build_and_seal(tok, soaks, "soakmech")
    st, keep = _verdict_of_arms(tmp_path, out, "soakmech")
    assert st == "PASS" and keep["inconclusive"] == [] and keep["onset_fail"] == []
    assert [r["verdict"] for r in keep["onset"]] == ["PASS", "PASS"] and keep["onset"][0]["entry"] == \
        "agree_or_near_tie"
    q, li, end = _flagged_seq(out)
    p0 = tuple(todo["items"][li]["prompt"])
    # the re-entry row off by 1 nat (not BAD): the seal passes (per-sequence bar), the reader says INCONCLUSIVE
    _, _, inc = _soak_build_and_seal(tok, soaks, "soakmech", {(p0, end): (5, 11.0)})
    assert inc["status"] == "PASS", inc.get("invalid_reasons")
    st, keep = _verdict_of_arms(tmp_path, inc, "soakmech")
    assert st == "INCONCLUSIVE" and keep["onset"][q]["entry"] == "off" and keep["onset"][q]["entry_row"] == end
    # the same off row AFTER the window is only counted by the bars: PASS
    _, _, late = _soak_build_and_seal(tok, soaks, "soakmech", {(p0, end + 1): (5, 11.0)})
    assert _verdict_of_arms(tmp_path, late, "soakmech")[0] == "PASS"
    # a BAD row inside the window: FAIL whatever the seal says (reader-level: the seal's own count is untouched)
    bad = copy.deepcopy(out)
    bad["oracle"][q].update(off_k=[0], bad_k=[0], n_bad=1, n_over_max_gap=1)
    st, keep = _verdict_of_arms(tmp_path, bad, "soakmech")
    assert st == "FAIL" and keep["onset_fail"] and keep["onset"][q]["bad_in_window"] == [0]
    # no token period at all (tokens of the result replaced): INCONCLUSIVE
    nop = copy.deepcopy(out)
    nop["tokens"][li] = list(range(100, 100 + len(nop["tokens"][li])))
    st, keep = _verdict_of_arms(tmp_path, nop, "soakmech")
    assert st == "INCONCLUSIVE" and keep["onset"][q]["onset"] is None
    unk = copy.deepcopy(out)
    unk["oracle"][q].pop("bad_k")
    st, keep = _verdict_of_arms(tmp_path, unk, "soakmech")
    assert st == "INVALID" and any("onset check" in x for x in keep["reader_invalid"])


def test_soakmech_expect_flagged(tmp_path):
    tok = _stok()
    loops = _greedy(tok, 2)
    soaks = _soaks(tok, [("l5s1-x-s1", loops, None)])
    probe, _ = L5.build_soak(soaks, HEADER, "l5m-test", tokenizer=tok, arms="soakmech")
    ids = [t for it in probe["items"] for t in it["prompt"] + it["gen"]]
    hdr = _soak_header(ids)
    todo, res = L5.build_soak(soaks, hdr, "l5m-test", tokenizer=tok, arms="soakmech", expect_flagged=loops)
    assert res["prep_invalid_reasons"] == [] and res["expect_flagged"] == loops
    out = _seal(todo, res, _soak_table(todo, hdr["vocab_size"]))
    ef = ",".join(map(str, loops))
    assert _verdict_of_arms(tmp_path, out, "soakmech", "--expect-flagged", ef)[0] == "PASS"
    st, keep = _verdict_of_arms(tmp_path, out, "soakmech", "--expect-flagged", str(loops[0]))
    assert st == "INVALID" and any("--expect-flagged" in x for x in keep["reader_invalid"])
    _, res2 = L5.build_soak(soaks, hdr, "l5m-test", tokenizer=tok, arms="soakmech", expect_flagged=loops[:1])
    assert any("--expect-flagged" in x for x in res2["prep_invalid_reasons"])


def test_soakv3_one_id_sample_lane_is_not_judged_and_flag_cap(tmp_path, monkeypatch):
    from ergo_tpu.config import STOP_IDS
    tok = _stok()
    loops = _greedy(tok, 1)
    a = SK.build_parser().parse_args(["--run-id", "x", "--out", "x"] + SOAK_CFG)
    s0 = SK.oracle_sample(SK.build_plan(a), [])[0]
    stop = int(sorted(STOP_IDS)[0])
    ed = _set_req(s0, token_ids=[stop], completion_tokens=1, finish_reason="stop", text="")
    specs = [("l5s1-x-s1", loops, None), ("l5s1-x-s2", loops, None), ("l5s2-x-s3", (), ed)]
    soaks = _soaks(tok, specs)
    todo, res, out = _soak_build_and_seal(tok, soaks, "soakv3")
    assert res["soak_selection"]["l5s2-x-s3"]["not_judged"] == [s0] and res["prep_invalid_reasons"] == []
    assert ("l5s2-x-s3", s0) not in {(ln["run"], ln["i"]) for ln in res["lanes"]}
    assert res["n_flagged_total"] == 2 and res["over_flag_cap"] is False
    assert _verdict_of_arms(tmp_path, out, "soakv3")[0] == "PASS"
    forged = copy.deepcopy(out)                                   # a flagged lane cannot be dropped as not judged
    forged["soak_selection"]["l5s1-x-s1"]["not_judged"] = loops
    assert _verdict_of_arms(tmp_path, forged, "soakv3")[0] == "INVALID"
    monkeypatch.setattr(L5, "SOAK_V3_FLAG_CAP", 1)               # more flagged loops than the cap: INCONCLUSIVE
    st, keep = _verdict_of_arms(tmp_path, out, "soakv3")
    assert st == "INCONCLUSIVE" and any("SOAK_V3_FLAG_CAP" in x for x in keep["inconclusive"])


def test_soakv3_client_pins_and_run_json_commit():
    tok = _stok()
    loops = _greedy(tok, 1)
    runs = [SOAK_RUN, dict(SOAK_RUN, run_id="l5s2-x")]
    pin = lambda j: j.update(client_sha256={"serve_soak.py": "0" * 64, "serve_smoke.py": "1" * 64})  # noqa: E731
    rjc = lambda j: j["metrics"]["run_json"].update(commit="d" * 40)  # noqa: E731
    for ed, what in ((pin, "client_sha256"), (rjc, "metrics.run_json")):
        soaks = _soaks(tok, [("l5s1-x-s1", loops, None), ("l5s1-x-s2", loops, None), ("l5s2-x-s3", (), ed)])
        bad = L5.soak_problems("soakv3", soaks, runs)
        assert any(what in b for b in bad), bad


# ------------------------------------------------------------------------------------------------ soak arm o / q (v3-Q)
SOAK_RUN_Q = dict(SOAK_RUN, runtime=dict(L5.SOAK_Q_RUNTIME))
Q_RUNS = [SOAK_RUN_Q, dict(SOAK_RUN_Q, run_id="l5s2-x")]
O_RUNS = [SOAK_RUN, dict(SOAK_RUN, run_id="l5s2-x")]
V3_LABELS = ("l5s1-x-s1", "l5s1-x-s2", "l5s2-x-s3")


def _as_q(j):
    """What serve_soak_q.py writes: "arm": "q" and client_sha256 + the wrapper's (pinned) sha."""
    j["arm"] = "q"
    j["client_sha256"] = dict(SK.client_sha256(), **{L5.SERVE_SOAK_Q: L5.SERVE_SOAK_Q_SHA256})


def _then(*eds):
    def ed(j):
        for e in eds:
            e(j)
    return ed


def _v3(tok, edits, loops):
    """3 v3 soak sources (s1, s2 flagged `loops`; s3 none) with per-source edits."""
    return _soaks(tok, [(lab, loops if k < 2 else (), edits[k]) for k, lab in enumerate(V3_LABELS)])


def _verdict_soak_arm(tmp_path, out, arms, soak_arm):
    v = tmp_path / "oracle_verdict.json"
    v.write_text(json.dumps({"status": {"l5_oracle": out["status"]}, "results": {"l5_oracle": out}}, default=str),
                 encoding="utf-8")
    rc = L5.main(["verdict", str(v), "--arms", arms, "--soak-arm", soak_arm])
    st, keep = L5.summarize(json.loads(v.read_text(encoding="utf-8")), arms, None, soak_arm)
    assert rc == L5.VERDICT_EXIT.get(st, 3)
    return st, keep


def test_soak_q_pins_and_runtime():
    """The oracle's Q runtime == the wrapper's; the wrapper file is at the pinned sha; serve_soak.py at the v3 pin."""
    tp = ROOT / "scripts" / "tpu"
    assert hashlib.sha256((tp / "serve_soak_q.py").read_bytes()).hexdigest() == L5.SERVE_SOAK_Q_SHA256
    assert hashlib.sha256((tp / "serve_soak.py").read_bytes()).hexdigest() == \
        "ad4230fc149bd9a4cff95dabd240c8f74941e4fd13fe22579a824bf3e1934a80"
    wq = _load("serve_soak_q_t", "scripts/tpu/serve_soak_q.py")
    assert wq.Q_RUNTIME == L5.SOAK_Q_RUNTIME and wq.SELF == L5.SERVE_SOAK_Q
    assert L5.soak_arm_runtime("o") == SK.EXPECTED_RUNTIME and L5.soak_arm_runtime("q") == L5.SOAK_Q_RUNTIME
    assert SK.EXPECTED_RUNTIME == SOAK_RUN["runtime"]            # importing the wrapper patched nothing
    # LC3 v3 arm Q minus flight_recorder_path + the production placement
    lc3q = {k: v for k, v in L5.LC3V3_RUNTIME["q"].items() if k != "flight_recorder_path"}
    assert L5.SOAK_Q_RUNTIME == dict(lc3q, **L5.LC3V3_PLACEMENT)


def test_soak_arm_o_unchanged_and_recorded():
    """A JSON without "arm" is arm o: the attempt-1 JSON and every existing o check behave as before; the arm is
    only recorded (sources[].arm, soak_arm); an old result without those fields still reads as o."""
    src = L5.load_soaks([str(ATTEMPT1)])
    assert src[0]["arm"] == "o" and "arm" not in src[0]["json"]
    a1_run = dict(SOAK_RUN, run_id="l5s1-20261205-110954", commit="d35442724e1f8143d4d9bbaadbaa81e0cdbc4970")
    assert L5.soak_problems("soakmech", src, [a1_run]) == []
    assert any("not the soak arm" in x for x in L5.soak_problems("soakmech", src, [dict(a1_run, runtime=dict(
        L5.SOAK_Q_RUNTIME))]))
    tok = _stok()
    loops = _greedy(tok, 1)
    soaks = _v3(tok, [None, None, None], loops)
    assert L5.soak_problems("soakv3", soaks, O_RUNS) == [] and L5.soak_arm_of(soaks) == ("o", [])
    _, res = L5.build_soak(soaks, HEADER, "t", tokenizer=tok, arms="soakv3")
    assert res["soak_arm"] == "o" and [x["arm"] for x in res["sources"]] == ["o"] * 3
    assert res["prep_invalid_reasons"] == []


def test_soak_arm_o_verdict_and_old_results(tmp_path):
    tok = _stok()
    loops = _greedy(tok, 1)
    _, res, out = _soak_build_and_seal(tok, _v3(tok, [None, None, None], loops), "soakv3")
    st, keep = _verdict_of_arms(tmp_path, out, "soakv3")
    assert st == "PASS" and keep["soak_arm"] == "o"
    assert _verdict_soak_arm(tmp_path, out, "soakv3", "o")[0] == "PASS"
    st, keep = _verdict_soak_arm(tmp_path, out, "soakv3", "q")
    assert st == "INVALID" and any("--soak-arm 'q'" in x for x in keep["reader_invalid"])
    old = copy.deepcopy(out)                                      # a result written before the arm fields
    old.pop("soak_arm")
    for x in old["sources"]:
        x.pop("arm")
    assert _verdict_of_arms(tmp_path, old, "soakv3")[0] == "PASS"


def test_soak_arm_q_accepted_only_with_the_q_runtime_and_the_pinned_wrapper(tmp_path):
    tok = _stok()
    loops = _greedy(tok, 1)
    soaks = _v3(tok, [_as_q] * 3, loops)
    assert L5.soak_problems("soakv3", soaks, Q_RUNS) == [] and L5.soak_arm_of(soaks) == ("q", [])
    # arm q against O's run.json (and arm o against Q's): not the soak arm
    assert any("not the soak arm" in x for x in L5.soak_problems("soakv3", soaks, O_RUNS))
    assert any("not the soak arm" in x for x in L5.soak_problems("soakv3", _v3(tok, [None] * 3, loops), Q_RUNS))
    # LC3's Q (flight_recorder_path) is not the soak arm either
    lc3 = [dict(r, runtime=dict(L5.SOAK_Q_RUNTIME, flight_recorder_path="flight.jsonl")) for r in Q_RUNS]
    assert any("not the soak arm" in x for x in L5.soak_problems("soakv3", soaks, lc3))
    # q without the wrapper's sha, or with another wrapper: refused
    no_w = _v3(tok, [_as_q, _as_q, _then(_as_q, lambda j: j["client_sha256"].pop(L5.SERVE_SOAK_Q))], loops)
    assert any("arm q needs" in x for x in L5.soak_problems("soakv3", no_w, Q_RUNS))
    other = _v3(tok, [_as_q, _as_q, _then(_as_q, lambda j: j["client_sha256"].update({L5.SERVE_SOAK_Q: "0" * 64}))],
                loops)
    bad = L5.soak_problems("soakv3", other, Q_RUNS)
    assert any("arm q needs" in x for x in bad) and any("this tree's v3 client" in x for x in bad)
    mech = _soaks(tok, [("l5s1-x-s1", loops, _then(_as_q, lambda j: j.pop("client_sha256")))])
    assert any("arm q needs" in x for x in L5.soak_problems("soakmech", mech, Q_RUNS[:1]))
    assert L5.soak_problems("soakmech", _soaks(tok, [("l5s1-x-s1", loops, _as_q)]), Q_RUNS[:1]) == []
    # an o JSON (no arm field) that names the wrapper is ambiguous
    amb = _v3(tok, [None, None, lambda j: j["client_sha256"].update({L5.SERVE_SOAK_Q: L5.SERVE_SOAK_Q_SHA256})],
              loops)
    assert any("ambiguous arm" in x for x in L5.soak_problems("soakv3", amb, O_RUNS))
    # judged and recorded as q; the reader with --soak-arm q passes, --soak-arm o refuses
    _, res, out = _soak_build_and_seal(tok, soaks, "soakv3")
    assert res["soak_arm"] == "q" and [x["arm"] for x in res["sources"]] == ["q"] * 3
    assert res["prep_invalid_reasons"] == []
    st, keep = _verdict_soak_arm(tmp_path, out, "soakv3", "q")
    assert st == "PASS" and keep["soak_arm"] == "q", keep["reader_invalid"]
    assert _verdict_of_arms(tmp_path, out, "soakv3")[0] == "PASS"
    assert _verdict_soak_arm(tmp_path, out, "soakv3", "o")[0] == "INVALID"
    forged = copy.deepcopy(out)                                   # result soak_arm != its sources' arm
    forged["soak_arm"] = "o"
    st, keep = _verdict_of_arms(tmp_path, forged, "soakv3")
    assert st == "INVALID" and any("its sources' arm" in x for x in keep["reader_invalid"])


def test_soak_mixed_or_unknown_arms_are_invalid(tmp_path):
    tok = _stok()
    loops = _greedy(tok, 1)
    mixed = _v3(tok, [_as_q, _as_q, None], loops)
    for runs in (Q_RUNS, O_RUNS, None):
        bad = L5.soak_problems("soakv3", mixed, runs)
        assert any("mixed soak arms" in x for x in bad), bad
    assert L5.soak_arm_of(mixed)[0] is None
    _, res = L5.build_soak(mixed, HEADER, "t", tokenizer=tok, arms="soakv3")
    assert res["soak_arm"] is None and any("mixed soak arms" in x for x in res["prep_invalid_reasons"])
    unk = _v3(tok, [lambda j: j.update(arm="x")] * 3, loops)
    assert any("is not one of" in x for x in L5.soak_problems("soakv3", unk, O_RUNS))
    # the reader: sources of a result with mixed arms = INVALID
    _, _, out = _soak_build_and_seal(tok, _v3(tok, [_as_q] * 3, loops), "soakv3")
    out["sources"][2]["arm"] = "o"
    st, keep = _verdict_of_arms(tmp_path, out, "soakv3")
    assert st == "INVALID" and any("mixed soak arms" in x for x in keep["reader_invalid"])


def test_soak_arm_cli(tmp_path, monkeypatch):
    """todo --soak-arm must match the JSONs' arm (refused otherwise, before any oracle work); only for soak arms."""
    monkeypatch.setattr(L5, "make_header", lambda runs, ckpt, tdir, cache: dict(   # no checkpoint in tests
        HEADER, serve_runs=[r.get("run_id") for r in runs]))
    tok = _stok()
    loops = _greedy(tok, 1)
    fo, fq = tmp_path / "o" / "l5s1-x-s1.json", tmp_path / "q" / "l5s1-x-s1.json"
    fo.parent.mkdir()
    fq.parent.mkdir()
    fo.write_text(json.dumps(_soak_json(tok, "l5s1-x", loops)), encoding="utf-8")
    fq.write_text(json.dumps(_soak_json(tok, "l5s1-x", loops, _as_q)), encoding="utf-8")
    ro, rq = tmp_path / "run-o.json", tmp_path / "run-q.json"
    ro.write_text(json.dumps(SOAK_RUN), encoding="utf-8")
    rq.write_text(json.dumps(SOAK_RUN_Q), encoding="utf-8")

    def todo(f, rj, out, *extra):
        return L5.main(["todo", "--soak", str(f), "--run-json", str(rj), "--arms", "soakmech", "--out-dir",
                        str(tmp_path / out), "--run-id", "x", "--tokenizer-dir", "none", *extra])
    assert todo(fo, ro, "a", "--soak-arm", "q") == 2 and not (tmp_path / "a").exists()
    assert todo(fq, rq, "b", "--soak-arm", "o") == 2 and not (tmp_path / "b").exists()
    assert todo(fq, ro, "c") == 2 and not (tmp_path / "c").exists()          # q JSON, O launch
    assert todo(fo, rq, "d") == 2 and not (tmp_path / "d").exists()          # o JSON, Q launch
    assert todo(fq, rq, "e", "--soak-arm", "q") == 3                         # accepted (no tokenizer: INVALID)
    res = json.loads((tmp_path / "e" / "gate-l5_oracle.rank0.json").read_text(encoding="utf-8"))
    assert res["soak_arm"] == "q" and res["sources"][0]["arm"] == "q"
    assert todo(fo, ro, "f") == 3
    assert json.loads((tmp_path / "f" / "gate-l5_oracle.rank0.json").read_text(encoding="utf-8"))["soak_arm"] == "o"
    sm = tmp_path / "l5a2-x-r1.json"
    sm.write_text(json.dumps(_smoke()), encoding="utf-8")
    assert L5.main(["todo", str(sm), "--run-json", str(ro), "--out-dir", str(tmp_path / "g"), "--run-id", "x",
                    "--tokenizer-dir", "none", "--soak-arm", "o"]) == 2      # l5v2 has no soak arm
    v = tmp_path / "v.json"
    v.write_text(json.dumps({"status": {}, "results": {}}), encoding="utf-8")
    assert L5.main(["verdict", str(v), "--arms", "l5v2", "--soak-arm", "o"]) == 3


# ------------------------------------------------------------------------------------------------ TINY oracle (slow)
from tests.integration.test_gates import stack  # noqa: E402,F401  (module-scoped TINY engine fixture)


def _hygiene(tmp_path) -> list[str]:
    (tmp_path / "proc").mkdir(exist_ok=True)
    (tmp_path / "self").mkdir(exist_ok=True)
    mi = tmp_path / "meminfo"
    mi.write_text("MemTotal: 400000000 kB\nMemAvailable: 390000000 kB\n", encoding="utf-8")
    return ["--proc-root", str(tmp_path / "proc"), "--proc-self", str(tmp_path / "self"), "--meminfo", str(mi),
            "--cgroup", str(tmp_path / "nocg"), "--nice", "0", "--ckpt-root", str(tmp_path / "ck")]


@pytest.mark.slow
def test_l5_oracle_tiny_end_to_end_shards_merge(stack, tmp_path, monkeypatch):
    """TINY engine outputs (solo b1, batched b4) as a serve_smoke --token-ids JSON -> l5_oracle todo (header from the
    TINY checkpoint) -> 2 oracle shards + merge with oracle_precompute -> PASS; a corrupted batched lane -> FAIL."""
    ctx, ckpt = stack
    rt, vocab = ctx["cfg"].runtime, ctx["cfg"].model.vocab_size
    n_new = 8
    prompts = [G.default_prompt(vocab, 20 + 3 * i, 50 + i) for i in range(4)]
    solo = [G.greedy_lanes(ctx, [p], n_new, 1)[0][0] for p in prompts]
    b4, health = G.greedy_lanes(ctx, prompts, n_new, max(rt.decode_lane_buckets))
    assert all(health)
    b2, _ = G.greedy_lanes(ctx, prompts[:2], n_new, max(rt.decode_lane_buckets))
    rec = lambda p, g: _rec(p, [int(x) for x in g], n_new)    # noqa: E731
    smoke = {"verdict": "PASS", "config": {"conc": 4, "shuf": 2, "stag": 2, "over": 4},
             "checks": {f"{n}_complete": {"status": "PASS"} for n in ("seq", "conc16", "shuf8", "stag8", "conc32")},
             "token_ids": {"max_seq": int(rt.max_seq), "sets": {
                 "seq": {str(i): rec(p, g) for i, (p, g) in enumerate(zip(prompts, solo))},
                 "conc16": {str(i): rec(p, g) for i, (p, g) in enumerate(zip(prompts, b4))},
                 "shuf8": {str(i): rec(p, g) for i, (p, g) in enumerate(zip(prompts[:2], b2))},
                 "stag8": {str(i): rec(p, g) for i, (p, g) in enumerate(zip(prompts[:2], b2))},
                 "conc32": {str(i): rec(p, g) for i, (p, g) in enumerate(zip(prompts, b4))}}}}
    smoke["config"]["eq_max_tokens"] = n_new
    # the rule's arms: launch A (plain) r1 + r2, launch B (spec) r1; TINY ids have no text -> text_check stubbed
    monkeypatch.setattr(L5, "text_check", lambda lanes, tok: ({"ok": True, "stub": "TINY ids have no text"}, []))
    sps = [tmp_path / f"{lab}.json" for lab in ("l5ta-r1", "l5ta-r2", "l5tb-r1")]
    for k, f in enumerate(sps):
        f.write_text(json.dumps(dict(smoke, utc=str(k))), encoding="utf-8")
    sp = sps[1]
    rts = {"mxfp8_act": rt.mxfp8_act, "round_route_weights_bf16": rt.round_route_weights_bf16}
    runa, runb = tmp_path / "run-a.json", tmp_path / "run-b.json"
    runa.write_text(json.dumps({"run_id": "l5ta", "runtime": rts}), encoding="utf-8")
    runb.write_text(json.dumps({"run_id": "l5tb", "runtime": rts, "spec": {"enabled": True}}), encoding="utf-8")
    args = [str(sps[0]), str(sps[1]), "--spec", str(sps[2]), "--run-json", str(runa), "--run-json", str(runb),
            "--ckpt", str(ckpt), "--tokenizer-dir", "none"]
    out_dir = tmp_path / "l5o"
    rc = L5.main(["todo", *args, "--out-dir", str(out_dir), "--run-id", "l5o-tiny"])
    assert rc == 0
    todo = json.loads((out_dir / "oracle_todo.json").read_text(encoding="utf-8"))
    assert len(todo["items"]) == 3 * (4 + 4 + 2 + 2 + 4)
    assert todo["special_ids"] == [int(i) for i in np.flatnonzero(ctx["mask"])]
    assert todo["l5_oracle_sha256"] == L5._self_sha()
    assert todo["key_params"] == G.oracle_key_params(ctx)            # the shards' key check passes

    dirs = []
    for i in range(2):
        so = tmp_path / f"shard{i}.json"
        rc = OP.main(["--todo", str(out_dir / "oracle_todo.json"), "--ckpt", str(ckpt), "--cache-dir",
                      str(tmp_path / "cache"), "--shard-out", str(tmp_path / "so"), "--shard", f"{i}/2", "--out",
                      str(so), "--threads", "2"] + _hygiene(tmp_path))
        rep = json.loads(so.read_text(encoding="utf-8"))
        assert rc == 0 and rep["ok"], rep
        dirs.append(rep["shard"]["dir"])
    mo = out_dir / "oracle_verdict.json"
    rc = OP.main(["--todo", str(out_dir / "oracle_todo.json"), "--merge-shards", ",".join(dirs), "--out", str(mo),
                  "--shard-out", str(tmp_path / "so")] + _hygiene(tmp_path))
    m = json.loads(mo.read_text(encoding="utf-8"))
    assert rc == 0 and m["status"] == {"l5_oracle": "PASS"}, (m.get("refused"), m["results"]["l5_oracle"].get(
        "invalid_reasons"))
    r = m["results"]["l5_oracle"]
    assert r["oracle_source"] == "deferred:checker" and r["control"]["ok"] is False
    assert r["n_compared"] == r["n_expected"] > 0 and r["n_sequences"] == len({(tuple(p), tuple(g)) for p, g in zip(
        [it["prompt"] for it in todo["items"]], [it["gen"] for it in todo["items"]])})
    assert r["sources"] and r["serving_defects"] == [] and r["text_check"]["ok"] is True   # carried to the merge
    assert L5.main(["verdict", str(mo)]) == 0

    # a corrupted batched lane (every token + 1) is judged by the same oracle path -> FAIL
    smoke["token_ids"]["sets"]["conc32"]["2"]["token_ids"] = [(t + 1) % vocab for t in b4[2]]
    sp.write_text(json.dumps(smoke), encoding="utf-8")
    bad_dir = tmp_path / "l5o-bad"
    assert L5.main(["todo", *args, "--out-dir", str(bad_dir), "--run-id", "l5o-bad"]) == 0
    vo = bad_dir / "oracle_verdict.json"
    rc = OP.main(["--todo", str(bad_dir / "oracle_todo.json"), "--ckpt", str(ckpt), "--cache-dir",
                  str(tmp_path / "cache"), "--out", str(vo), "--threads", "2"] + _hygiene(tmp_path))
    v = json.loads(vo.read_text(encoding="utf-8"))
    assert rc != 0 and v["status"] == {"l5_oracle": "FAIL"}, v["results"]["l5_oracle"].get("invalid_reasons")
    assert L5.main(["verdict", str(vo)]) == 1
