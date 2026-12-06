# Prompt corpus (frozen)

The gate, bench and speed prompt sets in `configs/*.json` are real chat-formatted prompts (Ergo token ids) built by
`scripts/make_gate_prompts.py` and `scripts/make_spec_speed_prompts.py` from the text files in `corpus/`:

| builder constant | files | used for |
|---|---|---|
| `CORPUS` | `design.md`, `ergo-reference-math.md` | v2 gate set (prefill / decode / layer prompts), bench prompts, spec prompts |
| `HELDOUT_BENCH_CORPUS` | `spec-decode.md`, `oracle-sharding.md`, `dspark-facts.md`, `topology-collectives.md`, `single-chat-ceiling.md`, `dspark-headroom.md`, `prompt-lookup-replay.md` | held-out route-statistics prompts (`configs/ladder_route_stats.json`) |
| `HELDOUT_CORPUS` | `gates.md` | held-out decode set (`configs/ladder_heldout_v23.json`, cp1 / cp2 tail prompts) |
| `SPEED_CORPUS` | all of the above | DSpark speed prompts (2k and 32k contexts) |

The files are frozen copies of published docs (`docs/DESIGN.md`, `docs/reference/ERGO-REFERENCE-MATH.md`,
`docs/GATES.md`, `docs/SPEC-DECODE.md`, ...) taken when this release was cut. They are a separate copy on purpose:
editing a doc must not change the prompt token ids (the configs record `_source_sha` = sha256 of each corpus file, and
the tests rebuild the sets and compare).

The prompt sets keep the geometry of the internal sets used for the historical runs (exact lengths, window coverage
511-513 / 1023-1025 / 639-641 / 1279-1281, thinking / non-thinking variants, held-out disjointness), but their text and
therefore their token ids and shas differ: verdicts in `results/` and `docs/RESULTS.md` record the shas of the internal
sets. Rebuilding needs the Ergo tokenizer, which is not shipped: copy `tokenizer.json`, `tokenizer_config.json`,
`config.json`, `chat_template.jinja` and `generation_config.json` from the Hugging Face repo `Amazon-FMR/Ergo` into
`fixtures/tokenizer/` (gitignored); the tests that need it are skipped without it. Then, for example:

```
python scripts/make_gate_prompts.py --tokenizer fixtures/tokenizer --out scratch/gate_prompts_v2.json \
  --long-lengths 480,600,1000,1030,1250,2100 --bench-lanes 16 --spec-prompts 21
python scripts/make_spec_speed_prompts.py --tokenizer fixtures/tokenizer --out scratch/ladder_spec_speed.json
```
