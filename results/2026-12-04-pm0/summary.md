# 2026-12-04 pm0 — run pm0-20261204-222653

Labels: [M] read from the per-rank receipts / gate JSONs of the pod run; not merged into R1 (operator)

| field | value |
|---|---|
| mode / gate | gate:ladder / ladder |
| verdict | **PASS** |
| commit | 147b71c66863 |
| contract sha | f53889c26aea |
| prompt sha | n/a |
| load s [M] | min 69.895 s (rank 4) / max 70.321 s (rank 2), n=8 |
| load GB/s per host [M] | min 1.400 (rank 2) / max 1.404 (rank 1), n=8 |
| load verify | standard |
| compile_startup s [M] | min 135.610 s (rank 0) / max 159.087 s (rank 2), n=8 |
| compile cache | hits 40 / misses 40 |
| HBM min free [M] | min 11.873 GB (rank 0) / max 12.159 GB (rank 2), n=8 |
| HBM min largest free block [M] | min 11.375 GB (rank 0) / max 11.720 GB (rank 2), n=8 |
| receipts | 8/8 |

## Steps (rank 0)

- ici_bench: PASS
- prefill_bench: PASS

## Cross-rank diffs

- none (env_fingerprint, commit, contract sha and run id agree)

Optional files not found: 8
