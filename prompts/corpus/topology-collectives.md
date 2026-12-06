# M1 — measured ICI collective latency on a TPU v4-64 slice (2026-12-02, jax 0.11.2, libtpu 0.0.48.1)

MEASURED (a collective microbenchmark, scripts not published; fori_loop of 50 dependent collectives inside one jit(shard_map); fp32 payload per chip).
Device order: lexsort by coords (x,y,z) of topology 2x4x4; mesh e8f4 = reshape(8,4) => expert = x*4+y, feature = z
(feature axis spans 4 hosts along z; expert axis spans 2 hosts). No wraparound.

| mesh | axis | op | 4 KiB | 64 KiB | 1 MiB |
|---|---|---|---|---|---|
| e8f4 | expert (8) | psum | 45.0 us | 47.1 | 71.0 |
| e8f4 | expert (8) | all_gather | 40.8 | 48.2 | 271.9 |
| e8f4 | feature (4) | psum | 38.6 | 31.5 | 76.0 |
| e8f4 | feature (4) | all_gather | 33.5 | 31.6 | 137.4 |
| e8f4 | both (32) | psum | 63.0 | 79.5 | 83.7 |
| e8f4 | both (32) | all_gather | 88.0 | 124.7 | 853.1 |
| e32 | expert (32) | psum | 86.8 | 66.2 | 89.8 |
| e32 | expert (32) | all_gather | 86.0 | 128.4 | 853.0 |

Takeaways
- Small-payload collectives cost ~30-45 us on one axis, ~65-85 us over all 32 chips — ~3x the 13 us assumed in the design notes.
  Decode at small batch is **collective-latency-bound**: each collective per layer costs ~64 x 35 us ≈ 2.2 ms/token.
- One 32-way psum (63 us) is cheaper than expert-psum + feature-psum in sequence (~84 us): fuse axes when the math allows.
- Large all_gathers over 32 chips are very expensive (853 us/MiB); never gather big tensors in decode.
- `jax.process_index()` != worker number (w0 reported index 3). Use explicit `process_id=worker` for distributed init,
  but derive anything device-related from `jax.devices()`/coords, and pick "rank 0" duties by worker number.
- Coordinator auto-detect failed (RegisterTask DEADLINE_EXCEEDED); explicit `coordinator_address=YOUR_W0_INTERNAL_IP:8476,
  num_processes=8, process_id=<worker>` works.
- Env that works: TMPDIR/TPU_LOG_DIR under /dev/shm/ergo, `/dev/shm/ergo/venv/bin/python -u`; w7 (0 B root disk) ran fine.

## M1b — mesh-mapping comparison (second run of the benchmark; psum only, us)
| mapping | hosts per feature group / expert group | expert 4K | expert 64K | feature 4K | feature 64K | all-32 4K |
|---|---|---|---|---|---|---|
| feat=z, exp=(x,y) [prior GLM engine] | 4 / 2 | 38.4 | 35.7 | 15.2 | 20.2 | 52.6 |
| **feat=intra-host (x, y%2), exp=(y//2, z)** | **1 / 8** | **23.0** | 37.9 | **13.1** | 18.8 | 55.5 |
| feat=y, exp=(x,z) | 2 / 4 | 33.2 | 33.4 | 13.1 | 21.8 | 53.7 |
DECISION: default mesh mapping = feature axis on the 4 chips of one host (2x2 in x and y%2), expert axis = (y//2, z) across
the 8 hosts. Each host then owns exactly one expert group (1/8 of experts, contiguous) => host-local weight reads.
Note: first-run numbers (table above) were ~2x higher for single-axis psums; treat the second run as warm. Later perf
runs used the warm numbers; the in-program xprof census (`results/2026-12-03-diag1/xprof_collectives-b1.json`) gives
~45-55 us wire time per decode all-reduce.
