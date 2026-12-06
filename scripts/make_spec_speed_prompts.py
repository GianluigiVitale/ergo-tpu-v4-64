"""Build configs/ladder_spec_speed.json: the G-S6 speed ladder (scripts/tpu/spec_speed.py) with REAL-text prompts.

Controller side, CPU only. Same chat rendering and exact-length construction as scripts/make_gate_prompts.py v2
(V2Builder: template prefix + corpus body truncated + question; thinking on, as the S3 spec_prompts), but over a
LARGER corpus (SPEED_CORPUS, ~80K tokens of prose) so the 32K prompt never repeats a paragraph (a repeated body would
let the draft copy and inflate L) and no two prompts share text (one cursor, no wrap: the build fails instead).

  python scripts/make_spec_speed_prompts.py --tokenizer fixtures/tokenizer --out configs/ladder_spec_speed.json

Keys written: steps ["spec_speed"], ks, speed_prompts {"2k": [3 prompts 1900/2000/2100], "32k": [1 prompt
max_seq - 2048 = 30720]}, `_lengths`, `_sha` (per ctx), `_sha_all`, `_source`, `_source_sha` (corpus files, LF).

Extra prompts (track multilane-spec ml2p, 2026-12-04): `--extra-2k 2000` continues the SAME builder (same cursor, same
question cycle) after the base prompts, so an extra prompt shares no text with the base set, and writes them under
`extra_prompts` {ctx: [...]} (+ `_extra_lengths`, `_extra_sha`); the base keys are byte-identical to a run without it
(check `_sha` against configs/ladder_spec_speed.json). The base set is built from the frozen public corpus
(prompts/corpus/, its `_source_sha`); `--root <dir>` reads the SPEED_CORPUS files from another checkout; the
2-lane set (configs/ladder_spec_2lane.json speed_prompts_lanes) = the 3 base 2k prompts + extra 2k prompt(s).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

SPEED_CORPUS = ("prompts/corpus/design.md", "prompts/corpus/ergo-reference-math.md", "prompts/corpus/spec-decode.md",
                "prompts/corpus/gates.md", "prompts/corpus/oracle-sharding.md", "prompts/corpus/dspark-facts.md",
                "prompts/corpus/topology-collectives.md", "prompts/corpus/single-chat-ceiling.md",
                "prompts/corpus/dspark-headroom.md", "prompts/corpus/prompt-lookup-replay.md")
LENGTHS = {"2k": (1900, 2000, 2100), "32k": (30720,)}
LADDER = {"steps": ["spec_speed"], "ks": [4, 5, 7]}


def build(tok_dir: Path, lengths: dict[str, tuple[int, ...]] = LENGTHS, *, root: Path = ROOT,
          files=SPEED_CORPUS, extra: dict[str, tuple[int, ...]] | None = None) -> dict:
    import make_gate_prompts as M
    from ergo_tpu.serving.tokenizer import ErgoTokenizer
    tok = ErgoTokenizer.from_dir(tok_dir)
    paras, shas = M.corpus_paragraphs(root, files)
    b = M.V2Builder(tok, paras)
    out: dict = {**LADDER, "speed_prompts": {}, "_lengths": {}, "_sha": {}}
    for ctx, lens in lengths.items():
        ps = []
        for n in lens:
            start = b.cursor
            ps.append(b.exact(int(n), thinking=True))
            if b.cursor < start or (b.cursor == start and n > 0):
                raise ValueError(f"corpus wrapped while building the {n}-token prompt: add files to SPEED_CORPUS")
        out["speed_prompts"][ctx] = ps
        out["_lengths"][ctx] = [len(p) for p in ps]
        out["_sha"][ctx] = M.ids_sha(ps)
    out["_sha_all"] = M.ids_sha([p for ps in out["speed_prompts"].values() for p in ps])
    if extra:       # continued after the base prompts: same cursor / question cycle, the base keys stay unchanged
        out["extra_prompts"], out["_extra_lengths"], out["_extra_sha"] = {}, {}, {}
        for ctx, lens in extra.items():
            ps = []
            for n in lens:
                start = b.cursor
                ps.append(b.exact(int(n), thinking=True))
                if b.cursor < start or (b.cursor == start and n > 0):
                    raise ValueError(f"corpus wrapped while building the extra {n}-token prompt")
            out["extra_prompts"][ctx] = ps
            out["_extra_lengths"][ctx] = [len(p) for p in ps]
            out["_extra_sha"][ctx] = M.ids_sha(ps)
    out["_source"] = "scripts/make_spec_speed_prompts.py v1 (make_gate_prompts.V2Builder, thinking on)"
    out["_source_sha"] = shas
    out["_corpus_cursor_end"] = b.cursor
    out["_corpus_paragraphs"] = len(paras)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tokenizer", type=Path, default=ROOT / "fixtures" / "tokenizer")
    ap.add_argument("--out", type=Path, default=ROOT / "configs" / "ladder_spec_speed.json")
    ap.add_argument("--len-2k", default="1900,2000,2100")
    ap.add_argument("--len-32k", default="30720", help="'' drops the 32K bucket")
    ap.add_argument("--extra-2k", default="", help="extra 2k prompt lengths built after the base set (e.g. 2000)")
    ap.add_argument("--root", type=Path, default=ROOT, help="dir holding the SPEED_CORPUS files (default the repo)")
    a = ap.parse_args(argv)
    lengths = {"2k": tuple(int(x) for x in a.len_2k.split(",") if x)}
    if a.len_32k:
        lengths["32k"] = tuple(int(x) for x in a.len_32k.split(",") if x)
    extra = {"2k": tuple(int(x) for x in a.extra_2k.split(",") if x)} if a.extra_2k else None
    res = build(a.tokenizer, lengths, root=a.root, extra=extra)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res), encoding="utf-8", newline="\n")
    print("spec speed ladder", res["_lengths"], "sha", res["_sha_all"][:12], "extra", res.get("_extra_lengths"),
          "->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
