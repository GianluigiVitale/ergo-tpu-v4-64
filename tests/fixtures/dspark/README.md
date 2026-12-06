# Real Ergo-dspark metadata (fixtures, no weights)

Fetched 2026-12-03 from the public repo `Amazon-FMR/Ergo-dspark` at revision
`dd6ea892381880c614a3b6167efb37ebd6dc781f` (HF `resolve/<rev>/...`):

- `config.json` (1,569 B): verbatim; its sha256 matches the `SHA256SUMS` line.
- `SHA256SUMS` (162 B): verbatim (covers `model.safetensors` and `config.json`).
- `model.safetensors.header` (6,672 B): the first 8 + 6,664 bytes of `model.safetensors` (u64 header length + JSON
  header), fetched with two HTTP Range reads; no tensor data. 62 BF16 tensors, sorted-name order, contiguous.

Used by `tests/spec/test_draft_ckpt.py` (the synthetic draft writer must reproduce this header's names, dtypes,
shapes and data offsets for the real geometry), `tests/spec/test_spec_config.py` (`DraftModelConfig.from_hf`),
`tests/spec/test_draft_load.py` and `tests/spec/test_spec_multilane.py`.
