# ergo-tpu: Amazon Ergo on one TPU v4-64 slice (JAX + Pallas)

## What is this

This repository is an inference engine that runs **Amazon Ergo**
([`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo)), a large open-weights language model (about 1.1 trillion
parameters, of which about 55 billion are used per token), on **one Google TPU v4-64 slice** (32 TPU chips spread over
8 host machines). The model is a mixture-of-experts (MoE): of its 64 layers, the first is dense and each of the other
63 has 256 small routed "expert" networks plus one shared expert; each token uses 8 of the routed experts. The
weights ship in MXFP4, a 4-bit number format; TPU v4 has no 4-bit math units, so the engine
keeps the weights 4-bit in memory and expands them to bf16 inside its own kernels. It is written in JAX, with custom
kernels in Pallas (JAX's language for TPU kernels), and serves an OpenAI-compatible HTTP API. It is a research engine,
measured and checked on one slice, not a general-purpose serving product.

## Results at a glance

All numbers are measured on one TPU v4-64 slice. Run ids, caveats and the full tables are in
[docs/RESULTS.md](docs/RESULTS.md). "tok/s" = generated tokens per second.

| what | result | details |
|---|---|---|
| One chat, with DSpark speculative decoding (2k-token context) | **101.8 tok/s**, vs 51.1 without it (1.99x) | [RESULTS: Speed](docs/RESULTS.md#speed) |
| One chat, with DSpark, 32k-token context | **78.4 tok/s**, vs 49.9 without it (1.57x) | [RESULTS: Speed](docs/RESULTS.md#speed) |
| Two chats at once, with DSpark | 141 tok/s in total (about 70.7 per chat) | [RESULTS: Speed](docs/RESULTS.md#speed) |
| Serving over HTTP, one request | 53 tok/s plain; 116-117 tok/s with the DSpark serve preset (short prompt); time to first token 0.47 s for a 106-token prompt, 4.6 s for 7991 tokens | [RESULTS: Serving](docs/RESULTS.md#serving-http-openai-compatible-server) |
| Serving, 16 requests at once (smoke workload) | default config: longest pause in a stream 12.4-13.6 s; opt-in "arm Q" config: 0.61-0.62 s | [`results/2026-12-05-lc3v3/lc3v3_eval.json`](results/2026-12-05-lc3v3/lc3v3_eval.json) |
| Correctness, checked against a CPU reference | held-out decode 488/488; decode at 2/5/8 lanes 886/886; HTTP serving 869/869 rows; LC3 v3 (baseline + arm Q) 1599/1599; L5-4 mechanism test 768/768 (0 bad) | [RESULTS: Correctness](docs/RESULTS.md#correctness-cpu-oracle-pre-registered-gates), [`results/2026-12-05-l5v2/`](results/2026-12-05-l5v2/), [`results/2026-12-05-l5m/`](results/2026-12-05-l5m/) |

In the correctness row, "n/n" counts the rows compared against the rows expected, not rows that match the reference
exactly. PASS means the pooled count of BAD rows (off the reference argmax by >= 3.8 nat) is within the gate's
binomial bound; it is 0 in the HTTP serving, LC3 v3 and L5-4 verdicts. Rows off the argmax by less than that are
allowed (those three verdicts have 21, 13 and 5 such rows); see [docs/GATES.md](docs/GATES.md).

**Speculative decoding** means a small, fast "draft" model guesses the next few tokens and the big model checks all of
them in one step, so one chat gets several tokens per step. **DSpark** is the official draft model released with Ergo
([`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark), 3.24B parameters). "K5" in the docs means 5
drafted tokens per round.

Why one chat does not go much faster: each generated token needs about 130 synchronizations across all 32 chips, at
about 45-55 microseconds each, so the step is limited by latency rather than memory bandwidth. The analysis estimates
a realistic ceiling for one chat on this slice of about 109-116 tok/s on device at 2k context (about 120-127 tok/s
over HTTP on short prompts), and only if further step-time work lands
([single-chat ceiling analysis](docs/analysis/single-chat-ceiling-2026-12-05.md)).

## How it works

- **Sharding mesh:** the 32 chips form an 8 x 4 grid. The "feature" axis is the 4 chips inside one host (big matrices
  are split 4 ways); the "expert" axis runs across the 8 hosts (each host holds 1/8 of the experts). The decode state is
  copied on every chip, so small steps need no data movement apart from about two sums across all chips per layer (attention output and
  FFN/MoE output) plus one for the embedding.
- **MXFP4 kernels:** the expert weights stay 4-bit (MXFP4: 4-bit values plus one shared scale per block of 32) in the
  chips' HBM (high-bandwidth memory, about 33 GB usable per chip). Pallas grouped-matmul kernels decode them to bf16 on the fly,
  only for the experts that the current tokens selected. Everything else stays bf16/fp32 as in the checkpoint.
- **MoE expert placement:** which expert lives on which chip comes from a placement file (`configs/placement/rs1.json`)
  chosen from measured routing statistics so that no chip row gets far more work than the others.
- **KV cache** (the stored attention keys and values of past tokens): bf16. The 48 sliding-window layers keep only the
  last 512 positions in a ring buffer; the 16 global layers keep the whole context (up to 32768 tokens). Default: 16
  lanes (concurrent sequences).
- **Decode loop on device:** many decode steps, sampling and stop detection run inside one compiled TPU program, so
  the host is not on the critical path.
- **Speculative decoding (DSpark):** the draft runs on the same 32 chips; the big model verifies the drafted tokens as
  one ordinary decode step on K+1 rows. With greedy decoding the output is token-identical to normal decoding in the
  CPU tests; on TPU the K+1-row verify step and the 1-row decode step are different bf16 programs, so the TPU gate
  (G-S1) checks agreement up to bf16 near-ties (per prompt agree-or-near-tie >= 0.83, BAD rows within a binomial
  bound), not token identity. With sampling the output keeps the target distribution (exact on CPU; checked on TPU
  by G-S5 at K5 only). K depends on context length (`configs/spec_kctx.json`: K5 up to 4096 tokens, K4 up to 32768); a 2-lane
  variant serves two chats (`configs/spec_2lane.json`). Design: [docs/SPEC-DECODE.md](docs/SPEC-DECODE.md).
- **Serving:** an OpenAI-compatible FastAPI server on host 0 (default `127.0.0.1:8000`) with `/v1/chat/completions`,
  `/v1/completions` (streaming), `/v1/models`, `/health`, `/metrics` and an optional browser chat page at `/`;
  Bearer API-key auth. Presets: `serve-buckets`, `serve-short-calls`, `serve-spec-2lane`.

Full design: [docs/DESIGN.md](docs/DESIGN.md) (written before bring-up; [docs/RESULTS.md](docs/RESULTS.md) has the
final state).

## What you need

- A **TPU v4-64 slice** (32 chips, 8 hosts), reachable by `ssh` or `gcloud compute tpus tpu-vm ssh` from a controller
  machine (Linux, or Windows with Git Bash).
- A **Google Cloud Storage bucket** with the Ergo MXFP4 checkpoint (65 safetensors shards, Hugging Face layout) and the
  Ergo-dspark draft.
- Python 3.12 and `jax`/`jaxlib` 0.11.2 (on the pod: `jax[tpu]==0.11.2`, `google-cloud-storage`; libtpu 0.0.48.1 was
  used). Other dependencies are in `pyproject.toml`; the test extra adds `pytest` and CPU `torch`.
- The **tokenizer files**, which are not shipped: copy `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`,
  `config.json` and `generation_config.json` from `Amazon-FMR/Ergo` into `fixtures/tokenizer/` (gitignored).
- A runtime directory `/dev/shm/ergo/` on every host (staged code, virtualenv, packed weight cache, run dirs).

## Quickstart

Setup-specific names were replaced by placeholders. Set them first:

| placeholder | where | how to set it |
|---|---|---|
| `YOUR_BUCKET` | default paths and the bucket allowlist in `ergo_tpu/`, `scripts/`, `configs/`, `tests/` (the loader refuses other buckets) | `grep -rl YOUR_BUCKET ergo_tpu scripts configs tests \| xargs sed -i 's/YOUR_BUCKET/<your-bucket>/g'` |
| hosts (`your-tpu-w0` .. `your-tpu-w7`) | `ergo_tpu/launcher/hosts.py` | `export ERGO_HOSTS="gcloud:YOUR_TPU_NAME:YOUR_ZONE"` or `"ssh:host0,host1,...,host7"` (rank = position) |
| `YOUR_W0_INTERNAL_IP:8476` (coordinator) | `ergo_tpu/launcher/launch.py` | `export ERGO_COORDINATOR=<internal IP of host 0>:8476` or `--coordinator` |
| optional pause file | `ergo_tpu/launcher/launch.py`, `scripts/tpu/run_single_host.sh` | off by default; for a slice shared with other jobs, `ERGO_PAUSE_FILE` (launcher) / `ERGO_PAUSE_CHECK=1` (single-host runner) make a start refuse (the single-host runner exits 4) unless that file exists on the hosts in `ERGO_PAUSE_WORKERS` |

Commit the replacements (`git commit -am 'set placeholders'`): a real `launch` stages the committed tree with
`git archive` and refuses a dirty working tree (only `--dry-run` tolerates one; `--allow-dirty` overrides).

Then, from the controller checkout (`scripts/ergo.sh` wraps `python -m ergo_tpu`):

```bash
# 1. checkpoints: copy Amazon-FMR/Ergo (MXFP4) and Amazon-FMR/Ergo-dspark into the bucket
#    gs://YOUR_BUCKET/models/Ergo-mxfp4/  and  gs://YOUR_BUCKET/models/Ergo-dspark/
export ERGO_HOSTS="gcloud:YOUR_TPU_NAME:YOUR_ZONE"
export ERGO_COORDINATOR=COORD_IP:8476

# 2. pod virtualenv: prints the build/restore steps for /dev/shm/ergo/venv; review them, then run them on the pod
scripts/ergo.sh bootstrap-venv

# 3. dry run: prints the per-host plan (stage, preflight, start command), runs nothing
scripts/ergo.sh launch --dry-run --source gs://YOUR_BUCKET/models/Ergo-mxfp4/

# 4. serve (plain decode, production defaults; the kv_copy census skip is required today, see Limitations)
scripts/ergo.sh launch --mode serve --source gs://YOUR_BUCKET/models/Ergo-mxfp4/ \
  --runtime-json '{"compile_census_skip":["kv_copy"]}' --run-id serve-1
#    with DSpark speculative decoding, add ONE of (both need --draft-source gs://YOUR_BUCKET/models/Ergo-dspark/):
#    --spec-json @configs/spec_kctx_sampling.json      sampled requests (Ergo's recommended temperature 1.0,
#                                                       top_p 0.99) are sped up too; one chat at a time
#    --preset serve-spec-2lane --spec-json @configs/spec_2lane.json
#                                                       up to 2 chats, but only greedy (temperature 0) requests are
#                                                       sped up; sampled requests run plain decode (~52 tok/s)

# 5. check, query, stop
scripts/ergo.sh status --run-id serve-1
scripts/ergo.sh logs --run-id serve-1 --rank 0 --tail 50
ssh -L 8000:127.0.0.1:8000 <host 0>          # in another terminal: tunnel the API port
ERGO_URL=http://127.0.0.1:8000 ERGO_API_KEY=$(ssh <host 0> cat /dev/shm/ergo/state/api-key) \
  scripts/ergo.sh generate --prompt "Hello" --max-tokens 64
scripts/ergo.sh stop --run-id serve-1
```

The API key is created by the server on host 0 at its first start (`/dev/shm/ergo/state/api-key`, random; later
runs reuse it); clients send it as a bearer token (`ERGO_API_KEY`, or `ERGO_API_KEY_FILE` pointing at a copy).

Gates and benchmarks use the same launcher: `scripts/ergo.sh launch --mode gate:ladder --gate-json
@configs/ladder_<name>.json ...`, then `scripts/ergo.sh collect --run-id <id> --rung <tag>`.

## How correctness is checked

The engine's outputs are compared with a **CPU oracle**: an independent fp32 PyTorch implementation of Ergo (adapted
from the SGLang reference, cross-checked against an fp64 NumPy version) that runs on the hosts' CPUs and RAM and
applies the same 4-bit/8-bit rounding as the engine. For the full model it is split across several hosts and its
results are cached by key. Every check is a **pre-registered gate**: the pass bar is written into
[docs/GATES.md](docs/GATES.md) before the data is seen and never moved afterwards, each gate has a control that must
fail, and a result is PASS, FAIL or INVALID (INVALID never counts as a pass). Decision rules (ship or not) end in GO or
NO-GO. Failed runs are kept in [docs/RESULTS.md](docs/RESULTS.md), not re-labelled. Labels in the docs: **[M]**
measured, **[E]** estimate, **[U]** untested.

## Repository map

```
ergo_tpu/            the engine: config.py (runtime config, presets), cli.py
  kernels/           MXFP4 format and Pallas grouped-matmul kernels, attention, gathers
  model/  cache/     forward pass and layers; KV cache (ring and global) and draft KV
  loader/            safetensors index, per-host ranged reads from the bucket, layout conversion, checks
  runtime/           engine, compiled programs, mesh, multi-host setup, sampler, gates
  spec/              DSpark draft and verification
  serving/           OpenAI-compatible server, chat template, tokenizer, browser page
  launcher/          host list, code staging, launch, preflight, result collection
  reference/         CPU oracle
configs/             gate and benchmark ladders (ladder_*.json), DSpark presets (spec_*.json), expert placement
prompts/corpus/      public text the test prompts are built from (prompts/README.md)
scripts/             ergo.sh (controller wrapper); tpu/ (gate, bench, oracle and serve scripts run on the pod); perf/
tests/               CPU test suite (144 test files) + fixtures
docs/                DESIGN, GATES (correctness contract), SPEC-DECODE, ORACLE-SHARDING, RESULTS; reference/, analysis/
results/             selected result files behind docs/RESULTS.md
```

Tests run on CPU only (`tests/conftest.py` fakes 32 devices). They need a Linux machine with plenty of RAM (the suite
was run with `pytest -n 16` under a 140 GB memory cap): `pip install -e ".[test]" pytest-xdist && pytest -q -n 16 tests/`.
Tests that need the tokenizer files are skipped when they are absent.

## Limitations and status

- **Long-run serving stability is unmeasured.** The first L5-4 soak (a long serving run) FAILed its sanity check: 5 of
  129 greedy outputs that hit the length cap had looped. A follow-up mechanism test (CPU oracle on those outputs,
  768/768 rows, 0 bad) showed the loops are model behaviour, not an engine defect. The re-registered soak (v3 / v3-Q)
  was not run for either config.
- **Arm Q** (`prefill_interleave` + `call_len_table`: prompts are processed in pieces between decode steps, so running
  streams do not stall) passed its A/B (LC3 v3: GO) but is **not the default**, because of the missing soak above.
- Serving needs `compile_census_skip: ["kv_copy"]`: the compile check rejects relayout copies of the local KV ring at
  16 lanes ("KV1"); every fix tried was NO-GO.
- One chat runs at ~102 tok/s with DSpark at 2k context (measured); the estimated ceiling on this slice is about
  109-116 tok/s on device at 2k context (about 120-127 over HTTP on short prompts) [E]. At 32k context speed is about
  0.77x of 2k (78.4 vs 101.8 tok/s). Speculative decoding runs at most 2 lanes; speculative
  sampling is certified at K5 (G-S5) and serves one lane (`configs/spec_kctx_sampling.json`). Its first live serve
  exposed a host-side bug, fixed here: an idle server failed closed 900 s after its last request (the dispatch
  watchdog clock was left running; regression test `tests/spec/test_watchdog_idle.py`). After the fix a 30-minute pod
  check passed: 40 sampled chats (10 cut off by the client), a 17-minute idle gap, 300 of 308 steps speculative, no
  live compiles. That is not the pre-registered long soak above.
- The 256-token tail prefill bucket is not certified and stays off; the rounds-per-call run (rpc) is INVALID.
- Tested on one slice and one software stack (jax 0.11.2, libtpu 0.0.48.1).
- References to unpublished files: code comments, docs, config `_doc` / `_note` fields and result files cite
  `notes/*.md` (marked "(unpublished)" in configs and scripts), `PLAN <id>` / `PLAN.md` (the development plan), `R1`
  (the measurement log), `LESSONS <n>` / `notes/LESSONS.md` (the lessons log), `BRIEF`, `DR#n`, `INC-n`, `u2` /
  `u5` / `u6` / `M1b` and playbook ids. These point to the unpublished development log or to the separate TPU porting playbook release; curated outcomes are in
  [docs/RESULTS.md](docs/RESULTS.md). Some result artifacts named in the docs (per-position rank arrays, run logs) are
  not published. Short commit hashes cited in docs, results, scripts and tests (for example the "committed before"
  provenance of a gate rule) refer to the unpublished development history and cannot be resolved in this repository.
- The historical runs used prompt sets built from an internal text corpus; the published configs carry prompts rebuilt
  from `prompts/corpus/` with the same lengths and structure, so the prompt hashes in `results/` differ.

## License

Apache-2.0, see [LICENSE](LICENSE). Adapted third-party code and the model metadata used as test fixtures are listed
in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); those fixtures stay under the Amazon Ergo Open-Weights License
([copy](licenses/AMAZON-ERGO-OPEN-WEIGHTS-LICENSE.md)).

## Acknowledgements

Thanks to Google's TPU Research Cloud for the TPU access that made this work possible.
