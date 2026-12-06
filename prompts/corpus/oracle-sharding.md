# Sharded CPU oracle: operator runbook (audit 2026-12-03 #10)

`scripts/oracle_precompute.py` can split one deferred seal (`--todo`) or one B6 precompute (`--prompts`) over N
CPU hosts. Code: `ergo_tpu/reference/shard.py`. Tests: `tests/reference/test_oracle_shard.py`. Without the new flags
the script behaves as before.

## What is split and why it is bitwise the same

- The split is **by sequence (job)**, not by layer range. Each job in `StreamOracle.prefill_many` is an independent
  forward of one sequence. The layer-major pass only shares weight reads and dequantized experts, and those values are
  the same whatever jobs run alongside (existing bitwise tests). A shard runs the same computation (same M = len(ids),
  same code) as the single-host pass.
- The one thing that can change the bits is the CPU math library. BLAS blocking depends on M and on the thread count,
  and kernels dispatch on CPU flags (PB `incidents/numerics-parity/006`). Each shard records its `provenance`: torch,
  numpy and ml_dtypes versions, `torch_threads`, torch's CPU kernel level (`torch_cpu_capability`), the math-library
  env vars (OMP/MKL/ATEN_CPU_CAPABILITY/...; `env -i` clears them), CPU model, a CPU-flags hash, Python, the oracle
  code sha, `--job-threads` and `--store-f32`. **The merge refuses shards whose provenance differs.** Use the same
  `--torch-threads`, `--job-threads` and `--store-f32` on every host (`--dequant-cache-gb` may differ).
  A shard rerun under another provenance does not reuse its earlier logits; it recomputes them.
- Cache keys do not change. Shards write the same `<key>.npz` entries, in the same format, as an unsharded run.
- Tested on TINY: a 3-shard seal and a 2-shard seal with waves plus a gs mirror both give bitwise the same logits and
  the same L3+L4 verdict JSON as the unsharded seal. A 2-shard B6 precompute gives the same entry files (every array
  is byte-equal), the same keys and the same floors. **Measured at real size** (M up to 2100): the
  real-weight cross-check below PASSed (13/13 entries bitwise equal to the single-host seal; 2 shards, `--job-threads 8`).

## Hosts, RAM, overlap policy

- **Overlap:** a shard is an `oracle_precompute.py` process. Launcher preflight refuses any TPU launch while one runs
  on a host (no-weights runs may use `--allow-oracle`). So run shards only while no weight-loading run is
  planned, and finish or stop every shard before the next launch. The script itself refuses a host where an ergo worker
  runs or where the libtpu lockfile is held.
- **Priority:** the script sets nice 19 and oom_score_adj 1000 on itself, so the kernel kills the oracle first.
- **RAM:** the script refuses to start when MemAvailable < 120 GB or user.slice headroom < 60 GB. Its 2 s watchdog
  exits with code 75 when either value drops below those limits **during** the run. Peak use with the B6a speed flags
  (`--store-f32 --dequant-cache-gb 80 --job-threads 7`) is about 110 GB [E]. So a host needs about **240 GB
  MemAvailable and 170 GB headroom at start**. Check this right before starting (PB `ops-pod-infra/025`: co-tenants
  move RAM):
  `ssh wK 'grep MemAvailable /proc/meminfo; cat /sys/fs/cgroup/user.slice/memory.current'` (cap 387 GB).
- **Candidates:** pick the hosts with the most MemAvailable and user.slice headroom right before starting (other
  tenants' jobs may hold RAM); 2 shards use the 2 best hosts, 3 shards the 3 best, 4 shards the 4 best (the launch
  rank-0 host last).
- **torch:** install the **same** CPU torch build (2.15.0+cpu was used) in `/dev/shm/ergo/venv` on every shard
  host: `uv pip install --python /dev/shm/ergo/venv/bin/python
  --index-url https://download.pytorch.org/whl/cpu torch==2.15.0`. Do not touch jax. If the builds differ, the merge refuses the
  shards on provenance.
- **/dev/shm** is RAM and can be wiped (PB `ops-pod-infra/026`). Check `loginctl show-user $USER -p Linger`. Mirror
  each shard to the bucket with `--shard-upload`.
- Read each host's default thread count once:
  `/dev/shm/ergo/venv/bin/python -c 'import torch; print(torch.get_num_threads())'`
  Use the reference host's value (the host of the single-host seal) as `--torch-threads T` on every shard, so a
  later single-host rerun there reproduces the bits.

## Commands (L4 seal, n = 4)

Let `R` be the run id. Let `P=gs://YOUR_BUCKET/ergo-tpu/oracle-shards/$R`. Copy the todo once:
`gcloud storage cp <run_dir>/oracle_todo.json $P/oracle_todo.json`. On every shard host, fetch it to
`/dev/shm/ergo/runs/$R/oracle_todo.json`.

On host k (k = 0..3), in its own tmux session `ergo-oracle-s$k`, using the staged code `/dev/shm/ergo/src/current`:

```
env -i HOME=$HOME USER=$USER LOGNAME=$USER LANG=C.UTF-8 PATH=/usr/local/bin:/usr/bin:/bin JAX_PLATFORMS=cpu \
  PYTHONPATH=/dev/shm/ergo/src/current /dev/shm/ergo/venv/bin/python -u \
  /dev/shm/ergo/src/current/scripts/oracle_precompute.py --todo /dev/shm/ergo/runs/$R/oracle_todo.json \
  --cache-dir /dev/shm/ergo/oracle-cache --shard $k/4 --shard-upload $P/ --torch-threads T \
  --store-f32 --dequant-cache-gb 80 --job-threads 7 \
  --out /dev/shm/ergo/runs/$R/shard$k.json 2>&1 | tee /dev/shm/ergo/runs/$R/shard$k.log
```

- Exit 0: the shard is done. It writes `/dev/shm/ergo/oracle-shards/$R/shard-${k}of4/` and mirrors it to
  `$P/shard-${k}of4/`.
- Exit 1: look at `errors` in shard$k.json. A failed upload is repaired by running the same command again: the
  rerun re-pushes every finished file that is not yet in the mirror (nothing is recomputed).
- Exit 2: the host was refused (busy host or low RAM). Pick another host and run the same command there.
- Exit 75: the RAM watchdog fired. Run the same command again. The shard resumes: finished sequences are kept, and the
  layer checkpoint continues the current pass, also when the kill came in the head phase (jobs are named by their
  ids sha, so the smaller job set still matches the checkpoint). A kill before the first layer checkpoint starts
  the pass over.

Merge on the host that holds the gate result JSONs (`<run_dir>/gate-*.rank0.json`, or pass them with `--result`). The
merge reads no checkpoint and runs no oracle math. It takes seconds plus the download of the logits (f32 [T, 262144]
per sequence, about 1 MB per token) into `--shard-out`/merge/ (default `/dev/shm/ergo/oracle-shards/merge`, tmpfs =
RAM). The logits are memory-mapped from there, so the merge holds them once (several GB for a seal), not twice:

```
env -i ... (as above) /dev/shm/ergo/venv/bin/python -u /dev/shm/ergo/src/current/scripts/oracle_precompute.py \
  --todo <run_dir>/oracle_todo.json --merge-shards $P/shard-0of4,$P/shard-1of4,$P/shard-2of4,$P/shard-3of4 \
  --out <run_dir>/oracle_verdict.json
```

The merge refuses on any of these: another todo, another plan, other key params, different provenance, a file whose
sha256 differs from its manifest, the same sequence with different bits in two shards, a missing shard, or an
incomplete shard. `--partial` seals only the gates whose sequences are all present and lists the rest as `pending`;
it **exits 1** (ok false) even when those gates sealed: read `status` / `pending` in the verdict JSON. Do not pass
`--priority` / `--waves` to the merge (exit 64): it takes them from the shard manifests.

Cleanup (tmpfs is RAM, PB `ops-pod-infra/026`): once the verdict JSON is saved (and copied off the host), remove
`/dev/shm/ergo/oracle-shards/merge` on the merge host and `/dev/shm/ergo/oracle-shards/$R` on every shard host
(the gs mirror under `$P` stays). Layer checkpoints under `--ckpt-root` are removed by a successful shard.

## Fast path: first gate results early

- `--priority decode_parity` runs the L4 sequences first. Their heads and files come first.
- `--waves 2 --priority decode_parity` puts them in their own first layer-major pass. Unsharded, their verdict is
  written to `<out>.wave0.json` as soon as that pass ends. Sharded, `--merge-shards ... --partial` seals them once every
  shard's manifest lists them. Cost: one extra pass of weight reads and expert dequant per host [E]. Use it when the L4
  verdict is the one blocking the next launch, and mostly with 1-2 hosts. With 4 hosts every shard finishes at about the
  same time anyway.

## Expected time [E] and measured time [M]

The single-host seal was 13 sequences, 2 h 13 min, 111-128 s/layer (internal log). The per-layer cost is a fixed
part F (weight read + dequant of all experts, paid by every shard) plus the job math M (split by the plan). The split
of the 120 s/layer between F and M is not measured. Assume F of about 15-30 s [E] (B6a: 245 -> 83 s/layer from
parallel dequant + f32 store). Then a shard takes 64 x (F + M/n): n = 2 gives about 70-80 min, n = 4 about 45-55 min.
The plan balances an estimated cost (`shard.cost`: tokens + 3 x expected experts touched [E]). It never affects the
results. The `layer N done in X s` lines of each shard log measure F + M/n directly. Record `loadavg` from the shard
report next to them (PB `ops-pod-infra/028`).

Measured [M] (wall times were longer than the estimate above): 2 shards 2 h 07 (cp1b2), and 4997 s (~83 min) for
the 7-sequence shard of the 13-sequence cross-check; 4 shards 1 h 30 - 2 h 13 (cp2b2, lc3v3o, l5m), depending on the job set.

## B6 precompute (floors)

Run `--prompts ... --shard k/n --upload gs://YOUR_BUCKET/ergo-tpu/oracle-cache/` on each host. Without
`--upload` the script refuses, because the merge host could not see the entries. Each shard writes and uploads only its
own entries and skips the floors; a failed upload makes the shard exit 1 (rerun it). Each entry's meta records the
shard's provenance. **Merge with the same command plus `--merge-only`** (no `--shard`): it runs no oracle math and
refuses (exit 1, `refused`/`missing`) when any entry is missing (a shard still running, failed or not uploaded), and
when the entries' provenance is mixed (`provenance_mixed`; entries without a recorded provenance count as their own
class). Without `--merge-only` the plain command would quietly compute the missing entries on the merge host (about
110 GB, hours) and mix hosts. `--priority/--waves` apply to `--todo` only.

## Real-weight cross-check (done: PASS 13/13; once, CPU only, before the first sharded verdict counts)

The TINY tests cannot show that BLAS blocking at real M / H with `--job-threads 7` gives the same bits for another job
set or another host. Re-seal the l3b1 todo (`w6:/dev/shm/ergo/runs/seal-l3b1/oracle_todo.json`, 13 sequences; the
entries of its 2026-12-03 seal are in that seal's `--cache-dir`, by default `w6:/dev/shm/ergo/oracle-cache`: check
the `argv` in the seal's OUT JSON and that the 13 entries still exist, /dev/shm can be wiped) as 2 shards on w6 and w5 with **fresh**
cache dirs (reusing `/dev/shm/ergo/oracle-cache` would overwrite the reference entries) and an empty read remote (so
no entry is copied instead of computed), the same flags as that seal plus `--torch-threads <w6 default>`:

```
... oracle_precompute.py --todo /dev/shm/ergo/runs/seal-l3b1/oracle_todo.json --shard $k/2 \
  --cache-dir /dev/shm/ergo/oracle-cache-xcheck --cache-remote gs://YOUR_BUCKET/ergo-tpu/oracle-xcheck-empty/ \
  --shard-out /dev/shm/ergo/oracle-shards-xcheck --torch-threads T --store-f32 --dequant-cache-gb 80 --job-threads 7 \
  --out /dev/shm/ergo/runs/seal-l3b1/xcheck$k.json        # no --upload: the bucket's entries stay untouched
```

Copy w5's `oracle-cache-xcheck/*.npz` to w6 (via `gs://YOUR_BUCKET/ergo-tpu/oracle-xcheck/`), then on w6:
`python -c "from ergo_tpu.reference import shard as S; import json; print(json.dumps(S.entry_dirs_bitwise_equal(
'/dev/shm/ergo/oracle-cache-xcheck', '/dev/shm/ergo/oracle-cache'), indent=1))"`. Expected: 13 compared, `diffs`
empty for the w6 shard's entries. A w5 diff with a different `cpu_model`/flags is the provenance refusal working
(record it: then only same-CPU hosts can share a seal); a diff on w6 itself means the job set changes the bits and
sharding must not be used until understood. Merge the two shards too and compare the verdict with the sealed one.
