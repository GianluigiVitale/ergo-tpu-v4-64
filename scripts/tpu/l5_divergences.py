"""L5 GO rule (d) helper (notes/serve-smoke-handover.md (unpublished)): turn the divergences of serve_smoke result JSONs into the
gate input of the device step `divergence_judge` (scripts/tpu/divergence_judge.py), and summarize its result.

  prepare  host only, needs the SERVED tokenizer (fixtures/tokenizer on the PC, /dev/shm/ergo/tokenizer/current on
           w0; the gate re-encodes every text with the served tokenizer on rank 0 and is INVALID on any difference):
             python scripts/tpu/l5_divergences.py prepare --tokenizer-dir DIR --out GATE.json L5.json [L5.json ...]
           For every `*_equality` check of every file and every request index in its `needs_near_tie_check`:
             - rebuild the exact prompt with serve_smoke's own builder (Smoke.prompt / eq_prompts, the run's config,
               chars_per_token re-calibrated with Smoke.calibrate on the tokenizer and checked against the recorded
               value; max_seq = the recorded max_model_len) and tokenize it as /v1/completions does
               (ErgoTokenizer.encode(text), no special parsing, no BOS); its length must equal eq_prompt_tokens[i];
             - tokenize the want (sequential baseline) and got (concurrent) completions; finish "stop" appends a stop
               marker (-1 = eos | ctrl100: the device counts the stop id in completion_tokens, the API drops it from
               the text); each length must equal the reported completion_tokens;
             - decode(ids) == text for prompt, want and got;
             - first differing token j; decode(prefix) must be a prefix of both texts; the prefix and prefix + each
               divergent token must re-encode from their decoded text to themselves (boundary stability);
             - prompt_tokens_server (= eq_prompt_tokens[i]) is carried in the item (the gate re-checks every count);
           any miss -> the item is written with `mismatch` (never judged, the gate run is INVALID) and the exit code
           is 3. Output: the template (configs/ladder_l5_divergences.json) + `divergence_items` + `_divergence_source`
           = the complete --gate-json file.
  report   python scripts/tpu/l5_divergences.py report gate-divergence_judge.rank0.json
           -> markdown lines for notes/r1-tpu-results.md (unpublished) (status, per item classes / near_tie / gap, sequences).

Stdlib + ergo_tpu.serving.tokenizer (tokenizers, numpy); no JAX.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DIV_STOP = -1          # == gates.DIV_STOP (a stop id the API does not name)
TEMPLATE = ROOT / "configs" / "ladder_l5_divergences.json"


def load_smoke():
    """scripts/tpu/serve_smoke.py as a module (its prompt builder and calibration are reused verbatim)."""
    spec = importlib.util.spec_from_file_location("_l5_serve_smoke", Path(__file__).with_name("serve_smoke.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def rebuild_prompts(doc: dict, encode, smoke=None) -> tuple[list[str], list[str]]:
    """-> (the run's eq prompts, problems): Smoke built from the run's recorded config, max_seq = the recorded
    max_model_len, chars_per_token re-calibrated by Smoke.calibrate with `encode` standing in for the server's
    prompt_tokens; a calibration that does not reproduce the recorded chars_per_token is a problem (every prompt of the
    run would differ)."""
    smoke = smoke or load_smoke()
    metrics = doc.get("metrics") or {}
    sm = smoke.Smoke(argparse.Namespace(**(doc.get("config") or {})), None)
    mml = (metrics.get("server") or {}).get("max_model_len")
    if mml:
        sm.max_seq = int(mml)
    sm.cmpl = lambda text, max_tokens: {"status": 200, "prompt_tokens": len(encode(text))}
    sm.calibrate()
    rec = metrics.get("chars_per_token")
    probs = []
    if rec is None or round(sm.cpt, 3) != round(float(rec), 3):
        probs.append(f"calibration: chars_per_token {round(sm.cpt, 3)} != recorded {rec}")
    return sm.eq_prompts(), probs


def completion_ids(text: str, finish: str | None, encode) -> list[int]:
    """Server-side token ids of a completion text: encode(text), + DIV_STOP when it finished on a stop id."""
    return [int(t) for t in encode(text or "")] + ([DIV_STOP] if finish == "stop" else [])


def no_stop(ids: list[int]) -> list[int]:
    return [int(t) for t in ids if int(t) != DIV_STOP]


def boundary_problems(wi: list[int], gi: list[int], j: int, encode, decode) -> list[str]:
    """Tokenization stability at the divergence (the API returns text, not ids; the ids are re-encoded): the common
    prefix, and the prefix + each side's divergent token, must re-encode from their own decoded text to the same ids
    (a merge / split across the boundary, e.g. '\n' + '\n' vs '\n\n', would make the re-encoded first divergence
    differ from the generated one). A stop marker side is checked on the prefix only."""
    out = []
    for what, ids in (("common prefix", wi[:j]), ("want prefix + token", wi[:j + 1]),
                      ("got prefix + token", gi[:j + 1])):
        ids = list(ids)
        if ids and ids[-1] == DIV_STOP:
            continue
        if ids and [int(t) for t in encode(decode(ids))] != ids:
            out.append(f"boundary: {what} does not re-encode to itself (tokenization unstable at the divergence)")
    return out


def first_diff(a: list[int], b: list[int]) -> int:
    return next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def make_item(name: str, check: str, i: int, row: dict | None, prompts: list[str], prompt_tokens: list | None,
              base_probs: list[str], encode, decode) -> dict:
    """One gate item (see the module docstring); `mismatch` lists why it cannot be judged."""
    item: dict = {"source": f"{name}:{check}:i{i}", "run": name, "check": check, "i": int(i)}
    probs = list(base_probs)
    if row is None:
        item["mismatch"] = probs + ["listed in needs_near_tie_check without a divergences row"]
        return item
    got_t, want_t = row.get("got") or "", row.get("want") or ""
    ct_got, ct_want = (row.get("completion_tokens") or [None, None])[:2]
    fin_got, fin_want = (row.get("finish") or [None, None])[:2]
    prompt = prompts[i] if 0 <= i < len(prompts) else None
    pids = [int(t) for t in encode(prompt)] if prompt is not None else []
    want_pt = prompt_tokens[i] if prompt_tokens and 0 <= i < len(prompt_tokens) else None
    if prompt is None:
        probs.append(f"no eq prompt {i}")
    elif want_pt is None or int(want_pt) != len(pids):
        probs.append(f"prompt: {len(pids)} tokens re-encoded, server counted {want_pt}")
    gi = completion_ids(got_t, fin_got, encode)
    wi = completion_ids(want_t, fin_want, encode)
    for side, fin, ids, ct in (("got", fin_got, gi, ct_got), ("want", fin_want, wi, ct_want)):
        if fin not in ("stop", "length"):
            probs.append(f"{side}: finish {fin!r} (only stop / length are judgeable)")
        if ct is None or int(ct) != len(ids):
            probs.append(f"{side}: retokenized {len(ids)} tokens (stop id counted), server completion_tokens {ct}")
    if prompt is not None and decode(pids) != prompt:
        probs.append("prompt: decode(encode(text)) != text")
    for side, ids, text in (("got", gi, got_t), ("want", wi, want_t)):
        if decode(no_stop(ids)) != text:
            probs.append(f"{side}: decode(encode(text)) != text")
    j = first_diff(wi, gi)
    if j >= min(len(wi), len(gi)):
        probs.append(f"no token-level divergence (one id list is a prefix of the other, j={j})")
    else:
        pre_txt = decode(wi[:j])
        if not (want_t.startswith(pre_txt) and got_t.startswith(pre_txt)):
            probs.append("decode(common prefix) is not a prefix of both texts")
        probs += boundary_problems(wi, gi, j, encode, decode)
    item.update(prompt_len_target=row.get("prompt_len_target"), first_div_char=row.get("first_div_char"),
                finish=[fin_got, fin_want], completion_tokens=[ct_got, ct_want], prompt_text=prompt,
                prompt_tokens_server=want_pt, want_text=want_t, got_text=got_t, prompt_ids=pids, want_ids=wi,
                got_ids=gi)
    if probs:
        item["mismatch"] = probs
    else:
        item.update(first_diff_token=j, prefix_ids=wi[:j], want_tok=wi[j], got_tok=gi[j])
    return item


def prepare_doc(name: str, doc: dict, encode, decode, smoke=None) -> list[dict]:
    """Items of one serve_smoke result, in check order, one per needs_near_tie_check entry."""
    prompts, base = rebuild_prompts(doc, encode, smoke)
    pt = (doc.get("metrics") or {}).get("eq_prompt_tokens")
    out = []
    for check, c in (doc.get("checks") or {}).items():
        if not check.endswith("_equality"):
            continue
        det = (c or {}).get("detail") or {}
        rows = {int(d["i"]): d for d in det.get("divergences") or []}
        for i in det.get("needs_near_tie_check") or []:
            out.append(make_item(name, check, int(i), rows.get(int(i)), prompts, pt, base, encode, decode))
    return out


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build_gate(template: dict, items: list[dict], meta: dict) -> dict:
    g = {k: v for k, v in template.items() if k != "divergence_items"}
    g["divergence_items"] = items
    g["_divergence_source"] = meta
    return g


def describe(item: dict, piece) -> str:
    if item.get("mismatch"):
        return f"{item['source']}: MISMATCH {item['mismatch']}"

    def show(t):
        return "<stop>" if t == DIV_STOP else ascii(piece(t))
    return (f"{item['source']}: j={item['first_diff_token']} prompt={len(item['prompt_ids'])} tok "
            f"want={show(item['want_tok'])} got={show(item['got_tok'])}")


def cmd_prepare(a) -> int:
    from ergo_tpu.serving.tokenizer import ErgoTokenizer
    tdir = Path(a.tokenizer_dir)
    tok = ErgoTokenizer.from_dir(tdir)
    smoke = load_smoke()
    items, files = [], []
    for f in a.results:
        p = Path(f)
        doc = json.loads(p.read_text(encoding="utf-8"))
        name = p.name[:-5] if p.name.endswith(".json") else p.name
        items += prepare_doc(name, doc, tok.encode, tok.decode, smoke)
        files.append({"name": p.name, "sha256": sha256_file(p), "verdict": doc.get("verdict")})
    template = json.loads(Path(a.template).read_text(encoding="utf-8"))
    bad = [it for it in items if it.get("mismatch")]
    meta = {"preparer": "scripts/tpu/l5_divergences.py prepare", "files": files, "tokenizer_dir": str(tdir),
            "tokenizer_json_sha256": sha256_file(tdir / "tokenizer.json"), "n_items": len(items),
            "n_mismatch": len(bad), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    Path(a.out).write_text(json.dumps(build_gate(template, items, meta)), encoding="utf-8")
    for it in items:
        print(describe(it, tok.id_to_piece))
    print(f"[l5_divergences] {len(items)} items ({len(bad)} mismatch) from {len(files)} files -> {a.out}")
    return 3 if bad or not items else 0


def report_lines(res: dict) -> list[str]:
    """Markdown summary of a sealed divergence_judge result."""
    ctl = res.get("control") or {}
    sv = res.get("sequence_verdict") or {}
    out = [f"divergence_judge {res.get('status')} (GATES v2.3 judge: reprefill_near_tie {res.get('reprefill_near_tie')}, "
           f"v1 batched_solo_gap {res.get('batched_solo_gap')}; n_compared {res.get('n_compared')}/"
           f"{res.get('n_expected')}, distinct {res.get('n_unique')}, got sequences {res.get('n_sequences')} "
           f"verdict ok {sv.get('ok')}; shifted control ok {ctl.get('ok')} (must be False); "
           f"tokenizer_check {(res.get('tokenizer_check') or {}).get('ok')})"]
    if res.get("invalid_reasons"):
        out.append(f"- invalid_reasons: {res['invalid_reasons']}")
    out.append("| source | j | near_tie | class want | class got | gap want-got | argmax | judge(got) ok / off |")
    out.append("|---|---|---|---|---|---|---|---|")
    for r in res.get("items") or []:
        if not r.get("judged"):
            out.append(f"| {r.get('source')} | - | NOT JUDGED | - | - | - | - | {r.get('problems')} |")
            continue
        gap = r.get("gap")
        jg = r.get("judge_got") or {}
        off = (jg.get("fragile") or 0) + (jg.get("bad") or 0) if jg else None
        out.append(f"| {r.get('source')} | {r.get('first_diff_token')} | {r.get('near_tie')} | "
                   f"{r.get('class_want')} | {r.get('class_got')} | {'-' if gap is None else f'{gap:.4f}'} | "
                   f"{r.get('argmax_is')} | {jg.get('ok') if jg else '-'} / {off if jg else '-'} |")
    return out


def cmd_report(a) -> int:
    res = json.loads(Path(a.result).read_text(encoding="utf-8"))
    print("\n".join(report_lines(res)))
    return 0 if res.get("status") == "PASS" else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="serve_smoke results -> divergence_judge --gate-json file")
    p.add_argument("results", nargs="+", help="serve_smoke result JSONs")
    p.add_argument("--tokenizer-dir", required=True, help="the served tokenizer (tokenizer.json [+ .model])")
    p.add_argument("--template", default=str(TEMPLATE))
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_prepare)
    r = sub.add_parser("report", help="markdown summary of gate-divergence_judge.rank0.json")
    r.add_argument("result")
    r.set_defaults(fn=cmd_report)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
