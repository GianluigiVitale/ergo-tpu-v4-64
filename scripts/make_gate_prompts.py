"""Build REAL chat-formatted parity prompts (token ids) for the L3/L4 gates, controller side, CPU only.

Random-token prompts (the gates' default) give flat next-token distributions unlike real text, so they are a weak
parity test. This renders chat conversations with the real tokenizer + chat template (ergo_tpu.serving) and writes a
gate spec JSON for `ergo launch --gate-json @FILE`.

v1 (no --long-lengths): python scripts/make_gate_prompts.py --out scratch/gate_prompts.json
  Keys: prefill_prompts (~64, ~1024 tokens, code prompt) and decode_prompts.

v2 (PLAN B3, docs/GATES.md §7):
  python scripts/make_gate_prompts.py --tokenizer fixtures/tokenizer --out scratch/gate_prompts_v2.json
      --long-lengths 480,600,1000,1030,1250,2100 --bench-lanes 16 --spec-prompts 21
  Writes the gate set + scratch/perf_prompts.json (`bench_prompts`) + scratch/spec_prompts.json (`spec_prompts`).
  Text: real, non-repeating paragraphs of prompts/corpus/{design,ergo-reference-math}.md (deterministic; a
  cursor walks the corpus so prompts do not share text until it wraps). Long prompts have EXACT lengths: template
  prefix + body tokens (truncated) + question/template suffix. Keys: prefill_prompts [65, 987, 1030, 2100, 70],
  decode_prompts [65 (thinking), long lengths... (non-thinking, so decode == re-prefill runs), 66 (non-thinking 65)],
  layer_prompts [987]; `_lengths`, `_sha` (sha256 of the ids per key), `_source_sha`, `_chunks`, `_coverage`
  (decode positions covering 511-513 / 1023-1025 / 639-641 / 1279-1281 within n_new; the build fails otherwise).

Held-out set (track expert-balance; prompt-disjoint test prompts of a placement trained on `bench_prompts`):
  python scripts/make_gate_prompts.py --heldout-lanes 16 --heldout-out scratch/heldout_prompts.json
  `heldout_prompts`: the bench length profile (500-1000, thinking) built from a DIFFERENT corpus (HELDOUT_BENCH_CORPUS:
  other published docs, no paragraph shared with CORPUS), one cursor pass (the build fails if it wraps), so
  no body text is shared with any gate / bench / spec prompt. Needs no --long-lengths.

Spec S3 ladder (SPEC-DECODE §9 S3, docs/GATES.md v2.2 §9): --spec-ladder-out configs/ladder_spec_s3.json writes the
`spec_prompts` set (lengths SPEC_LENGTHS incl. 600 / 1100: crossing 512 / 1024) inside a gate:ladder spec
(SPEC_S3_LADDER: spec_wiring -> spec_greedy -> spec_wiring_variants, the admission-prone step last, DONT-REPEAT #40).

Held-out decode set (docs/GATES.md v2.3 §7, audit #12): --heldout-ladder-out configs/ladder_heldout_v23.json writes
HELDOUT_LADDER (decode_parity + bucket_parity) with a decode set of the same geometry built from HELDOUT_CORPUS /
HELDOUT_QUESTIONS / HELDOUT_SYSTEM / HELDOUT_SHORT: text no v2 prompt (and so no calibration or debugging run) used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Public release: the corpora are FROZEN copies of published docs under prompts/corpus/ (prompts/README.md); the
# historical runs in docs/RESULTS.md used the same builders on an unpublished internal corpus (other prompt shas).
CORPUS = ("prompts/corpus/design.md", "prompts/corpus/ergo-reference-math.md")
# held-out corpus (expert-balance): frozen docs, disjoint from CORPUS (tests/integration/test_gates.py)
HELDOUT_BENCH_CORPUS = ("prompts/corpus/spec-decode.md", "prompts/corpus/oracle-sharding.md",
                        "prompts/corpus/dspark-facts.md", "prompts/corpus/topology-collectives.md",
                        "prompts/corpus/single-chat-ceiling.md", "prompts/corpus/dspark-headroom.md",
                        "prompts/corpus/prompt-lookup-replay.md")   # expert-balance held-out bench set
LAYER_LEN = 987
PREFILL_LONG = (987, 1030, 2100)
WINDOWS = ((511, 513), (1023, 1025), (639, 641), (1279, 1281))
# gate:ladder spec of stage S3 (the prompts are added by --spec-ladder-out); one launch: G-S0 + G-S1 + G-S3
SPEC_S3_LADDER = {
    "steps": ["spec_wiring", "spec_greedy", "spec_wiring_variants"],
    "n_new": 512, "gs3_every": 64, "gs3_count": 8, "free_running": True,
    "wiring_prompts": 8, "wiring_n_new": 256, "census": True, "dump": True,
}
SPEC_LENGTHS = (96, 128, 160, 192, 224, 256, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1400,
                1600, 2000)
QUESTIONS = (
    "Summarize the text above in five bullet points, then name the single most important decision it describes.",
    "Explain the main design choice described above, its trade-offs, and one way it could fail in practice.",
    "List the numerical precision rules mentioned above and explain why each one matters for correctness.",
    "Write a short technical review of the text above: what is clear, what is ambiguous, and what is missing.",
    "Rewrite the key ideas of the text above as a step-by-step checklist for an engineer new to the project.",
    "Which claims in the text above are measured and which are estimates? Explain how you can tell.",
)
SEP = chr(10) * 2         # blank line between the (truncated) body and the question
SYSTEM_LONG = "You are a careful senior engineer reviewing technical documentation."

# Held-out decode set (GATES v2.3 §7, audit #12): text, questions and system prompt no v2 prompt uses, so no
# calibration or debugging run has seen it. Same decode geometry as v2 (short pair + exact long lengths).
HELDOUT_CORPUS = ("prompts/corpus/gates.md",)
HELDOUT_QUESTIONS = (
    "What problem does the text above describe, what was tried, and what finally worked? Answer in one paragraph.",
    "Name three risks the text above warns about and, for each, the earliest signal that it is happening.",
    "Turn the text above into a short incident report: context, symptom, root cause, fix, and lesson.",
    "Which statements above would you verify first before relying on them, and how would you verify each one?",
    "Explain the text above to a new team member in plain words, without jargon, in at most eight sentences.",
    "What would you measure to decide whether the approach described above is worth its cost? List the metrics.",
)
HELDOUT_SYSTEM = "You are a patient reviewer who answers precisely and briefly."
HELDOUT_SHORT = "In two sentences, explain why ice floats on liquid water."
# gate:ladder spec of the v2.3 sign-off on the held-out set (the prompts are added by --heldout-ladder-out):
# L4 (oracle deferred -> oracle_precompute.py --todo seals it off-device) + mid-bucket batched vs solo
HELDOUT_LADDER = {
    "steps": ["decode_parity", "bucket_parity"], "requires": {}, "n_new": 64, "oracle": "defer",
    "oracle_cache": "gs://YOUR_BUCKET/ergo-tpu/oracle-cache/",
    "step_overrides": {"bucket_parity": {"buckets": [5, 8]}},
    "_bundle": "GATES v2.3 sign-off (audit #12): L4 + bucket_parity on the held-out decode set",
}

SHORT = "Explain in two sentences why the sky is blue during the day and red at sunset."
CODE = ("Write a Python function that merges two sorted lists into one sorted list in linear time, "
        "then explain its complexity.")
LONG_PARAGRAPHS = [
    "The Industrial Revolution began in Great Britain in the late eighteenth century and spread to continental Europe "
    "and North America over the following decades. It transformed economies that had been based on agriculture and "
    "handicrafts into economies based on large-scale industry, mechanized manufacturing, and the factory system.",
    "New machines, new power sources, and new ways of organizing work made existing industries more productive and "
    "efficient. The steam engine, improved by James Watt, became the emblem of the period, powering pumps, mills, "
    "locomotives and ships, and freeing factories from the need to sit beside fast-flowing rivers.",
    "Textile production was the first industry to be transformed. The spinning jenny, the water frame and the power "
    "loom multiplied the output of each worker, while the cotton gin in the United States increased the supply of raw "
    "cotton, tying the new factories to the plantation economy and to slavery.",
    "Urbanization followed industrialization. Cities such as Manchester and Birmingham grew rapidly as workers left "
    "the countryside in search of wages. Housing was crowded, sanitation was poor, and outbreaks of cholera and "
    "typhus were frequent, prompting the first public-health reforms in the middle of the nineteenth century.",
    "Working conditions in early factories were harsh. Shifts of twelve to fourteen hours were common, children "
    "worked alongside adults, and accidents with unguarded machinery were frequent. Over time, factory acts limited "
    "working hours, restricted child labour and introduced inspections, while trade unions organized to bargain "
    "collectively for better pay and conditions.",
    "Transportation was revolutionized by canals, turnpike roads and, above all, railways. The Liverpool and "
    "Manchester Railway opened in 1830 and within two decades a dense network connected the major towns of Britain, "
    "cutting travel times, lowering freight costs and creating national markets for goods and news.",
    "Historians continue to debate why the revolution started in Britain. Explanations include abundant coal and iron "
    "ore, a stable political system, secure property rights, access to colonial markets and raw materials, high "
    "wages that encouraged labour-saving invention, and a culture of practical science and tinkering.",
    "La rivoluzione industriale ebbe anche conseguenze profonde sulla società italiana, sebbene in ritardo rispetto "
    "all'Inghilterra: le prime industrie tessili e meccaniche si svilupparono soprattutto nel nord, tra Piemonte, "
    "Lombardia e Liguria, alla fine dell'Ottocento.",
]
LONG_Q = ("Read the text above carefully. Then write a structured summary with three sections: causes, "
          "social consequences, and technological innovations. For each section give at least three points.")


def build(tok_dir: Path) -> dict:
    from ergo_tpu.serving.chat import render_chat
    from ergo_tpu.serving.tokenizer import ErgoTokenizer
    tok = ErgoTokenizer.from_dir(tok_dir)

    def ids(user: str, *, system: str | None = None) -> list[int]:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        return list(render_chat(msgs, tokenizer=tok).ids)

    short = ids(SHORT)
    code = ids(CODE)
    body = ""
    k = 0
    while True:                                   # grow the long prompt to ~1024 tokens (<= 1024)
        cand = body + LONG_PARAGRAPHS[k % len(LONG_PARAGRAPHS)] + "\n\n"
        if len(ids(cand + LONG_Q, system="You are a careful history teacher.")) > 1024:
            break
        body, k = cand, k + 1
    long = ids(body + LONG_Q, system="You are a careful history teacher.")
    return {"prefill_prompts": [short, long, code], "decode_prompts": [short, code],
            "_lengths": [len(short), len(long), len(code)], "_source": "scripts/make_gate_prompts.py"}


# ------------------------------------------------------------------------------------------------ v2 (PLAN B3)
def ids_sha(prompts) -> str:
    return hashlib.sha256(json.dumps([list(map(int, p)) for p in prompts]).encode()).hexdigest()


def corpus_paragraphs(root: Path = ROOT, files=CORPUS) -> tuple[list[str], dict]:
    """Prose paragraphs (blank-line separated; tables, code fences, headings and short lines dropped; exact
    duplicates dropped) of the corpus files, in file order; + sha256 of each file (recorded in the JSON)."""
    paras, seen, shas = [], set(), {}
    for rel in files:
        raw = (root / rel).read_bytes()
        shas[rel] = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
        for block in raw.decode("utf-8").replace("\r\n", "\n").split("\n\n"):
            t = block.strip()
            if len(t) < 120 or t.startswith(("|", "```", "#", "<!--")) or "```" in t:
                continue
            letters = sum(c.isalpha() for c in t)
            if letters < 0.6 * len(t) or t in seen:
                continue
            seen.add(t)
            paras.append(t)
    if not paras:
        raise ValueError(f"no prose paragraphs in {files}")
    return paras, shas


def plan_chunks(n: int, chunks) -> list[tuple[int, int]]:
    from ergo_tpu.runtime.engine import plan_chunks as pc
    return pc(n, chunks)


def coverage(lengths, n_new: int, windows=WINDOWS) -> dict:
    """{"lo-hi": prompt length whose generated positions [L, L + n_new - 1] contain the window, or None}."""
    out = {}
    for lo, hi in windows:
        out[f"{lo}-{hi}"] = next((L for L in lengths if L <= lo and hi <= L + n_new - 1), None)
    return out


class V2Builder:
    """Deterministic exact-length chat prompts from the corpus (one cursor over the paragraphs)."""

    def __init__(self, tok, paras: list[str], *, questions=QUESTIONS, system: str = SYSTEM_LONG):
        from ergo_tpu.serving.chat import render_chat
        self.tok, self.paras, self.cursor, self._render = tok, paras, 0, render_chat
        self.n_q = 0
        self.questions, self.system = tuple(questions), system

    def chat(self, user: str, *, system: str | None = None, thinking: bool = True) -> list[int]:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        return list(self._render(msgs, tokenizer=self.tok, enable_thinking=thinking).ids)

    def _body(self, n_tokens: int) -> str:
        """Consecutive paragraphs from the cursor, >= n_tokens tokens; no paragraph twice in one body."""
        parts, total, start = [], 0, self.cursor
        while total < n_tokens:
            if parts and self.cursor == start:
                raise ValueError(f"corpus too small for a {n_tokens}-token body")
            p = self.paras[self.cursor]
            self.cursor = (self.cursor + 1) % len(self.paras)
            parts.append(p)
            total += len(self.tok.encode(p)) + 1
        return "\n\n".join(parts)

    def exact(self, n: int, *, thinking: bool, system: str | None = None) -> list[int]:
        """A chat prompt of exactly n tokens: template prefix + corpus body tokens (truncated) + question/suffix."""
        system = self.system if system is None else system
        q = self.questions[self.n_q % len(self.questions)]
        self.n_q += 1
        full = self.chat(self._body(n + 64) + "\n\n" + q, system=system, thinking=thinking)
        qonly = self.chat(q, system=system, thinking=thinking)
        pre = 0
        while pre < min(len(full), len(qonly)) and full[pre] == qonly[pre]:
            pre += 1
        suf = 0
        while suf < len(qonly) - pre and full[-1 - suf] == qonly[-1 - suf]:
            suf += 1
        sep = list(self.tok.encode(SEP))          # the truncated body stays separated from the question
        need = n - pre - suf - len(sep)
        middle = full[pre:len(full) - suf]
        if need <= 0 or need > len(middle):
            raise ValueError(f"cannot build an exact {n}-token prompt (prefix {pre}, suffix {suf}, body {len(middle)})")
        out = full[:pre] + middle[:need] + sep + full[len(full) - suf:]
        assert len(out) == n
        return out


def build_v2(tok_dir: Path, long_lengths, *, n_new: int = 64, prefill_chunks=(1024,), bench_lanes: int = 0,
             spec_prompts: int = 0, root: Path = ROOT) -> dict:
    """-> {"gate": gate spec, "perf": perf spec | None, "spec": spec-decode spec | None} (see module doc)."""
    from ergo_tpu.serving.tokenizer import ErgoTokenizer
    tok = ErgoTokenizer.from_dir(tok_dir)
    paras, shas = corpus_paragraphs(root)
    b = V2Builder(tok, paras)
    short_think = b.chat(SHORT)
    short_plain = b.chat(SHORT, thinking=False)
    code = b.chat(CODE)
    long_lengths = [int(x) for x in long_lengths]
    cache: dict[int, list[int]] = {}

    def long(n):            # one prompt per length, shared by the prefill / decode / layer sets
        if n not in cache:
            cache[n] = b.exact(n, thinking=False)
        return cache[n]
    prefill = [short_think] + [long(n) for n in PREFILL_LONG] + [code]
    decode = [short_think] + [long(n) for n in long_lengths] + [short_plain]
    layer = [long(LAYER_LEN)]
    dec_lens = [len(p) for p in decode]
    cov = coverage(dec_lens, n_new)
    missing = [w for w, L in cov.items() if L is None]
    if missing:
        raise ValueError(f"decode lengths {dec_lens} + n_new {n_new} miss windows {missing}")
    src = {"_source": "scripts/make_gate_prompts.py v2", "_source_sha": shas}
    gate = {"prefill_prompts": prefill, "decode_prompts": decode, "layer_prompts": layer,
            "_lengths": {"prefill_prompts": [len(p) for p in prefill], "decode_prompts": dec_lens,
                         "layer_prompts": [len(p) for p in layer]},
            "_sha": {"prefill_prompts": ids_sha(prefill), "decode_prompts": ids_sha(decode),
                     "layer_prompts": ids_sha(layer)},
            "_chunks": {str(len(p)): plan_chunks(len(p), prefill_chunks) for p in prefill},
            "_coverage": cov, "_n_new": n_new,
            "_decode_variants": {"thinking": [0], "non_thinking": list(range(1, len(decode)))}, **src}
    out = {"gate": gate, "perf": None, "spec": None}
    if bench_lanes:
        lens = bench_lengths(bench_lanes)
        bench = [b.exact(n, thinking=True) for n in lens]
        out["perf"] = {"bench_prompts": bench, "_lengths": {"bench_prompts": lens},
                       "_sha": {"bench_prompts": ids_sha(bench)}, **src}
    if spec_prompts:
        lens = list(SPEC_LENGTHS[:spec_prompts])
        while len(lens) < spec_prompts:
            lens.append(SPEC_LENGTHS[len(lens) % len(SPEC_LENGTHS)] + 16 * (len(lens) // len(SPEC_LENGTHS)))
        sp = [b.exact(n, thinking=True) for n in lens]
        out["spec"] = {"spec_prompts": sp, "_lengths": {"spec_prompts": lens}, "_sha": {"spec_prompts": ids_sha(sp)},
                       **src}
    for k in ("gate", "perf", "spec"):
        if out[k] is not None:
            out[k]["_sha_all"] = ids_sha([p for key, v in out[k].items() if not key.startswith("_") for p in v])
    return out


def bench_lengths(n: int) -> list[int]:
    """The bench length profile: n exact lengths spread over 500-1000 tokens."""
    return [500 + round(i * 500 / max(1, n - 1)) for i in range(n)]


def build_heldout_bench(tok_dir: Path, n: int, *, root: Path = ROOT, files=HELDOUT_BENCH_CORPUS) -> dict:
    """`heldout_prompts`: n thinking prompts with the bench length profile from the held-out corpus, ONE cursor pass
    (ValueError if the corpus would wrap: a later prompt would repeat an earlier one's text)."""
    from ergo_tpu.serving.tokenizer import ErgoTokenizer
    if set(files) & set(CORPUS):
        raise ValueError("held-out corpus overlaps the gate / bench corpus")
    tok = ErgoTokenizer.from_dir(tok_dir)
    paras, shas = corpus_paragraphs(root, files)
    train_paras, _ = corpus_paragraphs(root, CORPUS)
    shared = set(paras) & set(train_paras)
    if shared:
        raise ValueError(f"{len(shared)} held-out paragraphs also in the gate / bench corpus")
    b = V2Builder(tok, paras)
    lens = bench_lengths(n)
    out, used = [], 0
    for L in lens:
        c0 = b.cursor
        out.append(b.exact(L, thinking=True))
        used += (b.cursor - c0) % len(paras) or len(paras)
        if used > len(paras):
            raise ValueError(f"held-out corpus ({len(paras)} paragraphs) wraps before {n} prompts")
    d = {"heldout_prompts": out, "_lengths": {"heldout_prompts": lens}, "_sha": {"heldout_prompts": ids_sha(out)},
         "_source": "scripts/make_gate_prompts.py heldout", "_source_sha": shas, "_paragraphs_used": used,
         "_paragraphs": len(paras)}
    d["_sha_all"] = ids_sha(out)
    return d


def build_heldout(tok_dir: Path, long_lengths, *, n_new: int = 64, root: Path = ROOT) -> dict:
    """The held-out decode set (GATES v2.3 §7): [short thinking] + exact long lengths (non-thinking) + [short
    non-thinking], from HELDOUT_CORPUS / HELDOUT_QUESTIONS / HELDOUT_SYSTEM / HELDOUT_SHORT (no v2 text)."""
    from ergo_tpu.serving.tokenizer import ErgoTokenizer
    tok = ErgoTokenizer.from_dir(tok_dir)
    paras, shas = corpus_paragraphs(root, HELDOUT_CORPUS)
    b = V2Builder(tok, paras, questions=HELDOUT_QUESTIONS, system=HELDOUT_SYSTEM)
    decode = [b.chat(HELDOUT_SHORT, system=HELDOUT_SYSTEM)] + \
        [b.exact(int(n), thinking=False) for n in long_lengths] + \
        [b.chat(HELDOUT_SHORT, system=HELDOUT_SYSTEM, thinking=False)]
    dec_lens = [len(p) for p in decode]
    cov = coverage(dec_lens, n_new)
    missing = [w for w, L in cov.items() if L is None]
    if missing:
        raise ValueError(f"held-out decode lengths {dec_lens} + n_new {n_new} miss windows {missing}")
    out = {"decode_prompts": decode, "_lengths": {"decode_prompts": dec_lens},
           "_sha": {"decode_prompts": ids_sha(decode)}, "_coverage": cov, "_n_new": n_new,
           "_decode_variants": {"thinking": [0], "non_thinking": list(range(1, len(decode)))},
           "_heldout": "GATES v2.3 §7", "_source": "scripts/make_gate_prompts.py heldout", "_source_sha": shas}
    out["_sha_all"] = ids_sha(decode)
    return out


def heldout_ladder(heldout_set: dict) -> dict:
    """The v2.3 sign-off gate:ladder spec: HELDOUT_LADDER + the held-out decode set."""
    return {**HELDOUT_LADDER, **heldout_set}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tokenizer", type=Path, default=ROOT / "fixtures" / "tokenizer")
    ap.add_argument("--out", type=Path, default=None, help="gate spec output (required unless --heldout-lanes)")
    ap.add_argument("--long-lengths", default=None,
                    help="v2: decode prompt lengths, e.g. 480,600,1000,1030,1250,2100 (exact token counts)")
    ap.add_argument("--bench-lanes", type=int, default=0, help="v2: write N bench_prompts (500-1000 tok) to --perf-out")
    ap.add_argument("--spec-prompts", type=int, default=0, help="v2: write N spec_prompts to --spec-out")
    ap.add_argument("--n-new", type=int, default=64, help="v2: decode tokens for the window-coverage check")
    ap.add_argument("--prefill-chunks", default="1024", help="v2: runtime prefill chunks (recorded `_chunks`)")
    ap.add_argument("--perf-out", type=Path, default=None, help="default: <out dir>/perf_prompts.json")
    ap.add_argument("--spec-out", type=Path, default=None, help="default: <out dir>/spec_prompts.json")
    ap.add_argument("--spec-ladder-out", type=Path, default=None,
                    help="also write the S3 gate:ladder spec (SPEC_S3_LADDER + spec_prompts), e.g. "
                         "configs/ladder_spec_s3.json")
    ap.add_argument("--heldout-lanes", type=int, default=0,
                    help="write N held-out prompts (bench profile, HELDOUT_BENCH_CORPUS) to --heldout-out and exit")
    ap.add_argument("--heldout-out", type=Path, default=None, help="default: <out dir>/heldout_prompts.json")
    ap.add_argument("--heldout-ladder-out", type=Path, default=None,
                    help="also write the GATES v2.3 held-out sign-off gate:ladder spec (HELDOUT_LADDER + the held-out "
                         "decode set at --long-lengths), e.g. configs/ladder_heldout_v23.json")
    a = ap.parse_args(argv)
    if a.heldout_lanes:
        path = a.heldout_out or (a.out.parent if a.out else ROOT / "scratch") / "heldout_prompts.json"
        d = build_heldout_bench(a.tokenizer, a.heldout_lanes)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(d), encoding="utf-8")
        print("heldout", d["_lengths"], "sha", d["_sha_all"][:12], f"paragraphs {d['_paragraphs_used']}/"
              f"{d['_paragraphs']}", "->", path)
        return 0
    if a.out is None:
        ap.error("--out is required")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if not a.long_lengths:
        if a.bench_lanes or a.spec_prompts or a.heldout_ladder_out:
            ap.error("--bench-lanes / --spec-prompts / --heldout-ladder-out need --long-lengths (v2)")
        spec = build(a.tokenizer)
        a.out.write_text(json.dumps(spec), encoding="utf-8")
        print("lengths", spec["_lengths"], "->", a.out)
        return 0
    res = build_v2(a.tokenizer, a.long_lengths.split(","), n_new=a.n_new,
                   prefill_chunks=tuple(int(x) for x in a.prefill_chunks.split(",")), bench_lanes=a.bench_lanes,
                   spec_prompts=a.spec_prompts)
    a.out.write_text(json.dumps(res["gate"]), encoding="utf-8")
    print("gate", res["gate"]["_lengths"], "sha", res["gate"]["_sha_all"][:12], "->", a.out)
    for key, default in (("perf", "perf_prompts.json"), ("spec", "spec_prompts.json")):
        if res[key] is None:
            continue
        path = getattr(a, f"{key}_out") or a.out.parent / default
        path.write_text(json.dumps(res[key]), encoding="utf-8")
        print(key, res[key]["_lengths"], "sha", res[key]["_sha_all"][:12], "->", path)
    if a.spec_ladder_out:
        if res["spec"] is None:
            ap.error("--spec-ladder-out needs --spec-prompts N")
        lad = spec_ladder(res["spec"])
        a.spec_ladder_out.parent.mkdir(parents=True, exist_ok=True)
        a.spec_ladder_out.write_text(json.dumps(lad), encoding="utf-8")
        print("spec ladder", lad["steps"], "sha", lad["_sha_all"][:12], "->", a.spec_ladder_out)
    if a.heldout_ladder_out:
        lad = heldout_ladder(build_heldout(a.tokenizer, a.long_lengths.split(","), n_new=a.n_new))
        a.heldout_ladder_out.parent.mkdir(parents=True, exist_ok=True)
        a.heldout_ladder_out.write_text(json.dumps(lad), encoding="utf-8")
        print("heldout ladder", lad["steps"], lad["_lengths"], "sha", lad["_sha_all"][:12], "->", a.heldout_ladder_out)
    return 0


def spec_ladder(spec_set: dict) -> dict:
    """The S3 gate:ladder spec: SPEC_S3_LADDER + the spec prompt set (ids, `_lengths`, `_sha`, sources)."""
    return {**SPEC_S3_LADDER, **spec_set}


if __name__ == "__main__":
    raise SystemExit(main())
