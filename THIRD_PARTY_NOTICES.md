# Third-party notices

Copied or adapted code keeps its original license header; every such file has one row here (DESIGN §10).
"Prior GLM engine" below is the author's earlier, unpublished GLM TPU engine (Apache-2.0); comments in the code call it
"prior GLM engine".
"gmm_fp4" below is the author's MXFP4 grouped-matmul Pallas kernel for TPU v4, derived from the open-source
tpu-inference project (https://github.com/vllm-project/tpu-inference, Apache-2.0, Copyright Google LLC) and built on
its megablox `gmm` helpers (`tpu_inference.kernels.megablox.gmm`); it was written in a fork of that project, and the
Google LLC license header of tpu-inference is kept on every copied file.

| path in this repo | origin | license | notes |
|---|---|---|---|
| `ergo_tpu/kernels/mxfp4/format.py` | gmm_fp4 (`fp4_bf16` packing, `_fp4_bf16_bits`, scale-byte decode); reference copy in `tests/fixtures/third_party/gmm_fp4.py` | Apache-2.0 (Google LLC header kept) | axis "k" only, vectorized numpy + on-device jnp repack, field-wise dequant added |
| `ergo_tpu/kernels/mxfp4/kernel.py` | gmm_fp4 `_tile_dot` (as above) + prior GLM engine (grouped-matmul kernel: traced owned-slot grid, aliased zeros, `write_empty_slot`; `tpu_v4_info` lowering helper) | Apache-2.0 (Google LLC header kept) | grouped MXFP4 kernel, relu2 epilogue |
| `ergo_tpu/kernels/mxfp4/panels.py` | prior GLM engine (panels module: `build_expert_panels`, pack/unpack) | Apache-2.0 | generalized to `pm` rows + per-route ownership; slots planner new |
| `ergo_tpu/reference/naive.py` (`_sg_*` functions, mode="sglang") | SGLang PR #54467 @ d87fc00d, `python/sglang/test/ergo_naive_reference.py`; copy in `tests/fixtures/third_party/sglang/ergo_naive_reference.py` | Apache-2.0 (attribution header in file) | adapted: lazy per-expert MXFP4 dequant, RoPE table up to the needed position, taps; arithmetic unchanged, tested bitwise against the original |
| `tests/fixtures/third_party/gmm_fp4.py` | gmm_fp4 (the author's TPU Pallas MXFP4 grouped matmul, derived from tpu-inference, https://github.com/vllm-project/tpu-inference; imports its megablox `gmm` helpers) | Apache-2.0 (Google LLC header kept) | reference copy read by `tests/reference/test_mxfp.py` (functions extracted with `ast`); modified: docstring edits only (source-project file layout, internal plan/phase names and model name generalized); code unchanged (marked in the file) |
| `tests/fixtures/third_party/sglang/ergo_naive_reference.py` | SGLang PR #54467 @ d87fc00d | Apache-2.0 | unmodified reference copy read by `tests/reference/test_naive.py` |
| `tests/reference/test_mxfp.py` (`torch_mxfp8_qdq`) | vLLM PR #71117, `vllm/model_executor/layers/quantization/utils/mxfp8_utils.py` `_mxfp8_e4m3_quantize_torch` (scale formula, 6 lines) | Apache-2.0 | formula re-stated as the test oracle |
| `ergo_tpu/runtime/sampler.py` (strict-thinking mask) | vLLM PR #71117 strict-thinking logic (behaviour only: special ids masked while reasoning, ctrl2 masked while empty, closed = last prompt id != start id) | Apache-2.0 | re-implemented, no code copied |
| `ergo_tpu/launcher/*`, `ergo_tpu/runtime/{distributed,engine,compile}.py` | prior GLM engine (design: git-archive staging, ssh fan-out, explicit coordinator init, rank from hostname `-w-N`, compile admission) | Apache-2.0 | design reused, code written new |

Also consulted (reference only, no code copied apart from gmm_fp4 above): tpu-inference
(https://github.com/vllm-project/tpu-inference, Apache-2.0).
No weights or tokenizer files of `Amazon-FMR/Ergo` / `Amazon-FMR/Ergo-dspark` are redistributed here; fetch them from
the Hugging Face model repos under their own license. A few small metadata files from those repos are included verbatim
as test fixtures (no tensor data):

| file | from | content |
|---|---|---|
| `tests/fixtures/dspark/config.json`, `tests/fixtures/dspark/SHA256SUMS` | `Amazon-FMR/Ergo-dspark` | model config and checksum list (verbatim) |
| `tests/fixtures/dspark/model.safetensors.header` | `Amazon-FMR/Ergo-dspark` | first 6,672 bytes of `model.safetensors`: length prefix + JSON header (names, dtypes, shapes, offsets) |
| `tests/fixtures/ergo_index.json` | `Amazon-FMR/Ergo` | `model.safetensors.index.json` (tensor name -> shard map, total size) |

These files remain under the license of the model repos, the Amazon Ergo Open-Weights License
(https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md), not under this repository's Apache-2.0 license. A
verbatim copy of that license (the same text in both model repos) is included as
[`licenses/AMAZON-ERGO-OPEN-WEIGHTS-LICENSE.md`](licenses/AMAZON-ERGO-OPEN-WEIGHTS-LICENSE.md), as its condition 1
requires.
