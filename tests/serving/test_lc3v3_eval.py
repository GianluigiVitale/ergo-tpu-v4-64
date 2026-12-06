"""scripts/tpu/lc3v3_eval.py: the LC3 v3 A/B judge (clauses + outcome mapping), on the VOID O-vs-Q runs renamed to
LC3 v3 ids (seen data, disclosed in the rule) and on synthetic outcomes."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "tests" / "fixtures" / "recorded" / "lc3q"
VOID_IDS = ["lc3-o-r1-20261205-011040", "lc3-q-r1-20261205-011932", "lc3-q-r2-20261205-012830",
            "lc3-o-r2-20261205-013724", "lc3-o-r3-20261205-014617", "lc3-q-r3-20261205-015512"]


def _mod():
    spec = importlib.util.spec_from_file_location("lc3v3_eval_t", ROOT / "scripts" / "tpu" / "lc3v3_eval.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


E = _mod()


LONG_P, LONG_G = list(range(100, 140)), [7, 8, 9, 10]


def _held(j, gen=LONG_G, ref=LONG_G):
    """The VOID runs had no --token-ids: add the held 30K lanes (stall long lane at long_pos + stall_ref/1)."""
    lp = j["metrics"]["stall"]["long_pos"]
    j["token_ids"] = {"sets": {"stall": {str(lp): {"prompt_token_ids": LONG_P, "token_ids": list(gen)}},
                               "stall_ref": {"1": {"prompt_token_ids": LONG_P, "token_ids": list(ref)}}}}
    return j


def _stage(tmp_path, ids=VOID_IDS, edit=None):
    """Copy the VOID runs as <dir>/lc3v3-<x>-r<r>-<utc>.{json,log,flight.jsonl} with the held lanes equal (_held);
    edit(new_id, smoke) may change one."""
    d = tmp_path / "ab"
    d.mkdir()
    for old in ids:
        new = old.replace("lc3-", "lc3v3-", 1)
        j = _held(json.loads((SRC / old / f"{old}.json").read_text(encoding="utf-8")))
        if edit is not None:
            edit(new, j)
        (d / f"{new}.json").write_text(json.dumps(j), encoding="utf-8")
        shutil.copy(SRC / old / f"{old}.log", d / f"{new}.log")
        shutil.copy(SRC / old / "flight.jsonl", d / f"{new}.flight.jsonl")
    return d


def _oracle(d, **kw):
    """An l5_oracle verdict --arms lc3v3 stdout tied to the runs in d (sources = labels + sha256 of the bytes)."""
    src = [{"label": p.stem, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "spec": False, "verdict": "PASS"}
           for p in sorted(d.glob("lc3v3-*.json"))]
    o = {"status": "PASS", "failing_arms": [], "defect_arms": [], "n_not_oracle_judged": 12, "arms": "lc3v3",
         "sources": src, "l5_oracle_sha256": E.L5_SHA, "launch_commit": "c" * 40, "prep_invalid_reasons": []}
    o.update(kw)
    return o


def _clean(d, rc=1, skip=()):
    """Rank-log check output: one CHECKED line per run and host (rc 1 = grep found nothing)."""
    return "".join(f"CHECKED {p.stem} w{h} rc={rc}\n" for p in sorted(d.glob("lc3v3-*.json")) for h in range(8)
                   if (p.stem, h) not in skip)


def test_void_runs_measured_clauses_pass_and_outcome_waits_for_the_oracle(tmp_path):
    d = _stage(tmp_path)
    outcome, out = E.evaluate(d, None, None)
    assert outcome == "PENDING", out["why"]
    ok, clean = _oracle(d), _clean(d)
    rel = out["relative"]
    assert rel["e"] and rel["f"] and rel["g"] and 0.98 < rel["g_ratio"] < 0.99
    q = [r for r in out["runs"] if r["arm"] == "Q"]
    assert len(q) == 3 and all(r["h"] == r["h_robust"] == "PASS" and r["i"] and not r["a_fail"] for r in q)
    assert all(not r["a_fail"] for r in out["runs"])
    assert E.evaluate(d, ok, clean)[0] == "GO"
    assert E.evaluate(d, ok, None)[0] == "PENDING"                          # rank logs not checked
    assert E.evaluate(d, ok, "")[0] == "PENDING"                            # an empty file is not a check
    hits = "/dev/shm/ergo/runs/lc3v3-q-r2-20261205-012830/rank3.log: worker_error x\n"
    assert E.evaluate(d, ok, clean + hits)[0] == "NO-GO"
    hits_o = "/dev/shm/ergo/runs/lc3v3-o-r2-20261205-013724/rank0.log: different launch id\n"
    assert E.evaluate(d, ok, clean + hits_o)[0] == "VOID"
    rc = E.main(["--dir", str(d)])
    assert rc == 3


def test_oracle_outcome_mapping(tmp_path):
    d = _stage(tmp_path)
    clean = _clean(d)
    ev = lambda **kw: E.evaluate(d, _oracle(d, **kw), clean)[0]       # noqa: E731
    assert ev(status="FAIL", failing_arms=["Q"]) == "NO-GO"
    assert ev(status="FAIL", defect_arms=["Q"]) == "NO-GO"
    assert ev(status="FAIL", failing_arms=["O", "Q"]) == "VOID"
    assert ev(status="FAIL", defect_arms=["O"]) == "VOID"
    assert ev(status="FAIL") == "VOID"                                  # nothing attributable
    assert ev(status="INVALID") == "INVALID"
    one_q = ["lc3v3-q-r2-20261205-012830/conc32/3: 1-token output: the shifted control cannot be decided"]
    one_o = ["lc3v3-o-r3-20261205-014617/seq/1: 1-token output: the shifted control cannot be decided"]
    assert ev(status="INVALID", prep_invalid_reasons=one_q) == "NO-GO"  # rule: NO-GO pending diagnosis
    assert ev(status="INVALID", prep_invalid_reasons=one_o + one_q) == "VOID"
    p = tmp_path / "v.json"
    p.write_text(json.dumps(_oracle(d)), encoding="utf-8")
    h = tmp_path / "hits.txt"
    h.write_text(clean, encoding="utf-8")
    assert E.main(["--dir", str(d), "--oracle", str(p), "--rank-hits", str(h)]) == 0


def test_oracle_verdict_must_be_of_these_runs(tmp_path):
    d = _stage(tmp_path)
    clean, good = _clean(d), _oracle(d)
    stale = copy.deepcopy(good)
    stale["sources"][0]["sha256"] = "0" * 64                            # a verdict of other bytes (first attempt)
    swapped = copy.deepcopy(good)
    swapped["sources"][0]["label"], swapped["sources"][1]["label"] = (swapped["sources"][1]["label"],
                                                                      swapped["sources"][0]["label"])
    bad = [{"status": "PASS"}, stale, swapped, dict(good, sources=good["sources"][:5]), dict(good, arms="l5v2"),
           dict(good, n_not_oracle_judged=11), dict(good, l5_oracle_sha256="f" * 64), dict(good, launch_commit=None)]
    for o in bad:
        outcome, out = E.evaluate(d, o, clean)
        assert outcome == "INVALID" and any(w.startswith("(d')") for w in out["why"]), out["why"]
    assert E.evaluate(d, good, clean)[0] == "GO"


def test_rank_log_check_must_cover_every_host(tmp_path):
    d = _stage(tmp_path)
    ok, rid = _oracle(d), "lc3v3-q-r1-20261205-011932"
    assert E.evaluate(d, ok, _clean(d, skip={(rid, 5)}))[0] == "PENDING"            # a host never checked
    assert E.evaluate(d, ok, _clean(d) + f"CHECKED {rid} w5 rc=255\n")[0] == "PENDING"  # ssh failed: re-check
    assert E.evaluate(d, ok, _clean(d) + f"CHECKED {rid} w5 rc=255\nCHECKED {rid} w5 rc=1\n")[0] == "GO"
    outcome, out = E.evaluate(d, ok, _clean(d) + f"CHECKED {rid} w5 rc=2\n")          # rank*.log missing
    assert outcome == "INVALID" and any("unreadable" in w for w in out["why"])
    assert E.evaluate(d, ok, _clean(d, rc=0))[0] == "VOID"      # grep rc 0 = a match, even without its line


def _ev(d):
    return E.evaluate(d, _oracle(d), _clean(d))


def test_held_30k_lanes_must_equal_their_solo_reference(tmp_path):
    """Finding 1: stall_equality passes 8/9 with the long lane garbled; the held lane's ids gate (a') instead."""
    k = 0

    def stage(edit):
        nonlocal k
        k += 1
        (tmp_path / str(k)).mkdir()
        return _stage(tmp_path / str(k), edit=edit)

    def q_garbled(new, j):                     # Q's long lane wrong from token 0, solo ref fine
        if new.startswith("lc3v3-q-r2"):
            _held(j, gen=[99, 98, 97, 96])
    outcome, out = _ev(stage(q_garbled))
    assert outcome == "NO-GO" and any("held 30K lane: stall token_ids != stall_ref/1 (first diff at token 0)" in w
                                      for w in out["why"]), out["why"]

    def o_garbled(new, j):
        if new.startswith("lc3v3-o-r2"):
            _held(j, gen=LONG_G[:3] + [1])
    outcome, out = _ev(stage(o_garbled))
    assert outcome == "VOID" and "token 3" in out["why"][0]

    def q_solo_differs(new, j):                # Q's run consistent with itself, but its solo path differs from O
        if new.startswith("lc3v3-q-r3"):
            _held(j, gen=[5, 5], ref=[5, 5])
    outcome, out = _ev(stage(q_solo_differs))
    assert outcome == "NO-GO" and any("!= lc3v3-o-r1's stall_ref/1" in w for w in out["why"])

    def o_solo_differs(new, j):
        if new.startswith("lc3v3-o-r3"):
            _held(j, gen=[5, 5], ref=[5, 5])
    assert _ev(stage(o_solo_differs))[0] == "VOID"

    def no_ids(new, j):                        # smoke without --token-ids: unverifiable
        if new.startswith("lc3v3-q-r1"):
            del j["token_ids"]
    outcome, out = _ev(stage(no_ids))
    assert outcome == "NO-GO" and any("no token_ids" in w for w in out["why"])

    def other_prompt(new, j):                  # long_pos pointing at a short lane
        if new.startswith("lc3v3-q-r1"):
            j["metrics"]["stall"]["long_pos"] = 0
    outcome, out = _ev(stage(other_prompt))
    assert outcome == "NO-GO" and any("same non-empty prompt ids" in w for w in out["why"])


def test_q_clause_failures_are_no_go_and_o_failures_void(tmp_path):
    def slow_q(new, j):                       # (g): Q r1-r3 conc16 agg at 0.9 x
        if "-q-" in new:
            j["metrics"]["conc16"]["agg_tok_s"] *= 0.9
    outcome, out = _ev(_stage(tmp_path, edit=slow_q))
    assert outcome == "NO-GO" and "(g) FAIL" in out["why"]

    def no_cancel(new, j):                    # (i) on one Q run
        if new.startswith("lc3v3-q-r2"):
            j["checks"]["cancel_prefill_frees_lane"]["detail"]["prefill_cancelled_total"] = 0
    (tmp_path / "b").mkdir()
    outcome, out = _ev(_stage(tmp_path / "b", edit=no_cancel))
    assert outcome == "NO-GO" and any("(i)" in w for w in out["why"])

    def o_cross(new, j):                      # (a') on an O run -> VOID even if Q also fails
        if new.startswith("lc3v3-o-r3"):
            j["checks"]["conc32_equality"]["detail"]["cross_request"] = [{"i": 1}]
        if "-q-" in new:
            j["metrics"]["conc16"]["agg_tok_s"] *= 0.9
    (tmp_path / "c").mkdir()
    outcome, out = _ev(_stage(tmp_path / "c", edit=o_cross))
    assert outcome == "VOID" and "lc3v3-o-r3" in out["why"][0]


def test_inputs_not_the_rotated_six_are_invalid(tmp_path):
    outcome, out = _ev(_stage(tmp_path, ids=VOID_IDS[:5]))
    assert outcome == "INVALID" and any("5 plain" in w for w in out["why"])
    (tmp_path / "y").mkdir()
    d = _stage(tmp_path / "y")
    (d /"lc3v3-q-r3-20261205-015512.flight.jsonl").unlink()
    outcome, out = _ev(d)
    assert outcome == "INVALID" and any("missing" in w for w in out["why"])


def test_run_row_reads_exit_and_skipped():
    old = VOID_IDS[0]
    j = _held(json.loads((SRC / old / f"{old}.json").read_text(encoding="utf-8")))
    flight = (SRC / old / "flight.jsonl").read_text(encoding="utf-8").splitlines()
    assert E.run_row("lc3v3-o-r1-x", j, "...\nEXIT 0\n", flight, [])["a_fail"] == []
    bad = copy.deepcopy(j)
    bad["skipped"] = ["stall"]
    row = E.run_row("lc3v3-o-r1-x", bad, "EXIT 1\n", flight, [])
    assert any("exit" in x for x in row["a_fail"]) and any("skipped" in x for x in row["a_fail"])
    for missing in (None, ""):                 # skipped must be exactly []
        bad = copy.deepcopy(j)
        bad["skipped"] = missing
        assert any("skipped" in x for x in E.run_row("lc3v3-o-r1-x", bad, "EXIT 0\n", flight, [])["a_fail"])
    del bad["skipped"]
    assert any("skipped" in x for x in E.run_row("lc3v3-o-r1-x", bad, "EXIT 0\n", flight, [])["a_fail"])


@pytest.mark.skipif(shutil.which("sh") is None or sys.platform == "win32", reason="POSIX sh")
def test_oracle_shard_loop_resumes_on_1_75_137_only(tmp_path):
    """scripts/tpu/oracle_shard_loop.sh: reruns on exit 1 / 75 / 137 up to max tries (a Traceback rc 1 only once),
    stops on anything else, FINAL once."""
    loop = str(ROOT / "scripts" / "tpu" / "oracle_shard_loop.sh")
    env = dict(os.environ, ORACLE_LOOP_SLEEP="0")
    seq = tmp_path / "codes"

    def run(codes, tries):
        seq.write_text(" ".join(map(str, codes)), encoding="utf-8")
        log = tmp_path / f"log-{'-'.join(map(str, codes))}-{tries}"
        fake = (f'set -- $(cat {seq}); c=$1; shift; echo "$*" > {seq}; echo attempt; '
                'case $c in *t) echo "Traceback (most recent call last):"; c=${c%t};; esac; exit $c')
        rc = subprocess.run(["sh", loop, str(log), str(tries), "sh", "-c", fake], env=env).returncode
        lines = log.read_text(encoding="utf-8").split("\n")
        return rc, [x for x in lines if x.startswith(("EXIT", "FINAL"))], lines.count("attempt")

    assert run([75, 1, 0], 4) == (0, ["EXIT 75", "EXIT 1", "EXIT 0", "FINAL 0"], 3)
    assert run([1, 1, 1, 0], 2) == (1, ["EXIT 1", "EXIT 1", "FINAL 1"], 2)     # max tries reached
    assert run([3, 0], 4) == (3, ["EXIT 3", "FINAL 3"], 1)                     # any other exit: never rerun
    assert run([137, 0], 4) == (0, ["EXIT 137", "EXIT 0", "FINAL 0"], 2)        # OOM-killed: resumed
    assert run(["1t", "1t", 0], 4) == (1, ["EXIT 1", "EXIT 1", "FINAL 1"], 2)   # same crash twice: stop
    assert run(["1t", 1, "1t", 0], 4) == (0, ["EXIT 1"] * 3 + ["EXIT 0", "FINAL 0"], 4)  # not consecutive
