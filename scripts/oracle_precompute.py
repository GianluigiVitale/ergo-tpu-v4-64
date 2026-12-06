"""B6: host-CPU oracle precompute + noise floor F (PLAN §2 B6, B4; docs/GATES.md §1, §8). Never on a TPU.

Runs on a pod host's CPU (w6, our own tmux) under `env -i ... JAX_PLATFORMS=cpu` (no libtpu import -> no
/tmp/libtpu_lockfile, PB xla-025):

  python scripts/oracle_precompute.py --prompts scratch/gate_prompts_v2.json --modes engine,engine-pert,sglang \
      --mxfp8 on,off --pert-prompts 65,987 --cache-dir /dev/shm/ergo/oracle-cache \
      --upload gs://YOUR_BUCKET/ergo-tpu/oracle-cache/ --out OUT.json

What it does:
  * refuses unless JAX_PLATFORMS=cpu; refuses while an ergo worker runs or /tmp/libtpu_lockfile is held on this
    host; refuses when MemAvailable < --min-avail-gb (120) or the user.slice cgroup headroom < --min-headroom-gb (60);
  * nice 19 + oom_score_adj 1000 on itself (the oracle is the first thing the kernel kills, never a worker);
  * a 2 s RAM watchdog thread: below the same limits it exits 75 (resumable: rerun the same command);
  * plans the jobs: engine (MXFP8 on) on every prompt of --sets; engine-pert (±1 bf16 ulp on the layer-0 input),
    sglang and engine MXFP8-off only on --pert-prompts (by length); per-layer taps on the layer prompts (engine on/
    off and engine-pert);
  * skips jobs whose cache entry exists (local or remote); computes the rest in ONE layer-major pass
    (StreamOracle.prefill_many: each layer read once by 16 threads, each expert dequantized once for all jobs,
    hidden states checkpointed after every layer under /dev/shm/ergo/oracle-ckpt/<run_key>, resume from the last
    full layer);
  * writes each entry as soon as its head is done and uploads it at once (`--upload`, only under
    gs://YOUR_BUCKET/ergo-tpu/);
  * computes the floors: F = p90 |d target logprob (engine, engine-pert)| pooled over the pert prompts (MXFP8 on),
    F_sglang = p90 |d(engine, sglang)|, MXFP8 on/off delta = p90 |d(engine on, engine off)|, and the L2 re-based bars
    = 4 x max per layer kind of the engine-vs-engine-pert added_rel_err (layer prompt) -> OUT.json (`gates_md`).
    `--apply-floors OUT.json --gates-md docs/GATES.md` writes them into GATES.md §8 + the values block (run
    locally by the operator, then committed).

Deferred oracle (gate.oracle = "defer", PLAN B4/DP9): `--todo <run_dir>/oracle_todo.json [--result gate.json ...]
--out verdict.json` recomputes every recorded request in one layer-major pass (cache hits reused, new entries
written to --cache-dir) and re-seals the gate results with the same code as the gates (runtime.gates
complete_deferred): defer + check == inline verdict.

Sharded over CPU hosts (audit #10, docs/ORACLE-SHARDING.md; all flags default off = the single-host run above):
`--shard i/n` splits by SEQUENCE (reference/shard.py: a deterministic plan over all sequences; each job is the same
independent forward as unsharded, so results are bitwise the same on equal provenance: same venv, same CPU model and
flags, same `--torch-threads`). `--todo --shard i/n` writes the logits of its sequences to
<--shard-out>/<run_id>/shard-<i>of<n>/ (+ `--shard-upload gs://...`), resumable, no seal; `--todo --merge-shards
D0,...` checks the shards (todo sha, plan, key params, provenance, file sha256, coverage) and seals with the same
code (`--partial`: only the gates already complete). Precompute `--shard i/n` writes its cache entries (with
`--upload`) and skips the floors; the merge is the unsharded command (all cache hits). Fast path (`--todo`):
`--priority decode_parity` runs that gate's sequences first; `--waves 2` puts them in a first layer-major pass and
writes their early verdict to <out>.wave0.json (unsharded) or lets `--merge-shards --partial` seal them.

Exit codes: 0 ok, 1 not ok (see OUT), 2 refused (environment / host busy / RAM), 75 RAM watchdog fired mid-run
(rerun to resume), 64 usage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

UPLOAD_PREFIX = "gs://YOUR_BUCKET/ergo-tpu/"
DEFAULT_CKPT = "gs://YOUR_BUCKET/models/Ergo-mxfp4/"
DEFAULT_SETS = ("prefill_prompts", "layer_prompts", "decode_prompts")
LOCKFILE = "/tmp/libtpu_lockfile"
EXIT_OK, EXIT_FAIL, EXIT_REFUSED, EXIT_RAM, EXIT_USAGE = 0, 1, 2, 75, 64
PERT_SEED = 1234


def log(msg: str) -> None:
    print(f"[oracle_precompute {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ host hygiene
def apply_priority(nice: int = 19, oom_adj: int = 1000, proc_self: str = "/proc/self") -> dict:
    """nice `nice` (absolute) and oom_score_adj `oom_adj` on this process; off Linux both are recorded as skipped."""
    rep: dict[str, Any] = {}
    try:
        cur = os.nice(0)
        rep["nice"] = os.nice(max(0, int(nice) - cur))
    except (AttributeError, OSError) as e:
        rep["nice"] = f"skipped: {e!r}"
    try:
        Path(proc_self, "oom_score_adj").write_text(str(int(oom_adj)), encoding="utf-8")
        rep["oom_score_adj"] = int(Path(proc_self, "oom_score_adj").read_text(encoding="utf-8").strip())
    except (OSError, ValueError) as e:
        rep["oom_score_adj"] = f"skipped: {e!r}"
    return rep


def busy_reasons(proc_root: str = "/proc", lockfile: str = LOCKFILE, self_pid: int | None = None) -> list[str]:
    """Why this host is not free for the oracle: an ergo worker process (`ergo_tpu.runtime.worker` in a cmdline) or
    a process holding the libtpu lockfile (an fd linking to it). Unreadable processes are skipped (ours are
    readable; the ergo workers run as our user)."""
    me = os.getpid() if self_pid is None else self_pid
    out: list[str] = []
    root = Path(proc_root)
    if not root.is_dir():
        return out
    for d in root.iterdir():
        if not d.name.isdigit() or int(d.name) == me:
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if "ergo_tpu.runtime.worker" in cmd or "ergo_tpu/runtime/worker" in cmd:
            out.append(f"ergo worker pid {d.name}: {cmd.strip()[:120]}")
            continue
        try:
            fds = list((d / "fd").iterdir())
        except OSError:
            continue
        for fd in fds:
            try:
                target = os.readlink(fd)
            except OSError:
                try:
                    target = fd.read_text(encoding="utf-8").strip()     # test trees: a plain file holds the target
                except OSError:
                    continue
            if target == lockfile:
                out.append(f"pid {d.name} holds {lockfile}")
                break
    return out


def ram_reasons(min_avail_gb: float, min_headroom_gb: float, *, meminfo_path: str = "/proc/meminfo",
                cgroup_base: str = "/sys/fs/cgroup", strict: bool | None = None) -> list[str]:
    """MemAvailable and user.slice cgroup headroom limits (DR#8, PF-OPS helpers). strict (default: on Linux): an
    unreadable /proc/meminfo is itself a refusal."""
    from ergo_tpu.launcher.remote import preflight as pf
    strict = sys.platform.startswith("linux") if strict is None else strict
    out = []
    mi = pf.meminfo(meminfo_path)
    if mi is None:
        if strict:
            out.append(f"{meminfo_path} unreadable")
    elif mi["mem_available_gb"] < min_avail_gb:
        out.append(f"MemAvailable {mi['mem_available_gb']} GB < {min_avail_gb} GB")
    cg = pf.cgroup_mem(cgroup_base)
    if cg is not None and cg.get("headroom_gb") is not None and cg["headroom_gb"] < min_headroom_gb:
        out.append(f"user.slice headroom {cg['headroom_gb']} GB < {min_headroom_gb} GB")
    return out


class RamWatchdog(threading.Thread):
    """Every `period_s`: `check()`; on a violation logs it and calls `on_trip` (default: os._exit(75); the run
    resumes from its last layer checkpoint when restarted)."""

    def __init__(self, check: Callable[[], list[str]], period_s: float = 2.0,
                 on_trip: Callable[[list[str]], None] | None = None) -> None:
        super().__init__(daemon=True, name="ram-watchdog")
        self.check, self.period_s = check, period_s
        self.on_trip = on_trip or (lambda r: os._exit(EXIT_RAM))
        self.stop = threading.Event()
        self.tripped: list[str] | None = None

    def run(self) -> None:
        while not self.stop.wait(self.period_s):
            r = self.check()
            if r:
                self.tripped = r
                log(f"RAM WATCHDOG: {r} -> exit {EXIT_RAM} (rerun to resume)")
                self.on_trip(r)
                return


# ------------------------------------------------------------------------------------------------ planning
def load_prompts(path: str, sets) -> dict[str, list[list[int]]]:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: [[int(t) for t in p] for p in spec.get(k) or []] for k in sets}


def plan_jobs(prompts: dict[str, list[list[int]]], *, modes, mxfp8, pert_lens, drop_lens=(), seed: int = PERT_SEED):
    """-> [(Job, variant)]. engine (MXFP8 = first of --mxfp8, i.e. on) on every distinct prompt; engine-mx8off,
    engine-pert, sglang (and fp32 when asked) only on prompts whose length is in pert_lens; per-layer taps for the
    layer prompts in the engine variants."""
    from ergo_tpu.reference.stream import Job
    seen: dict[tuple, set] = {}
    for key, plist in prompts.items():
        for p in plist:
            if len(p) in drop_lens:
                continue
            seen.setdefault(tuple(p), set()).add(key)
    mx = [m == "on" for m in mxfp8]
    jobs = []
    for ids, keys in seen.items():
        n = len(ids)
        sha = hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()[:8]
        taps = "layer_prompts" in keys
        pert = n in pert_lens
        if "engine" in modes:
            jobs.append((Job(f"engine-{n}-{sha}", ids, "engine", mx[0], None, taps), "engine"))
            for m in mx[1:]:
                if pert:
                    v = "engine-mx8" + ("on" if m else "off")
                    jobs.append((Job(f"{v}-{n}-{sha}", ids, "engine", m, None, taps), v))
        if pert and "engine-pert" in modes:
            jobs.append((Job(f"engine-pert-{n}-{sha}", ids, "engine", mx[0], seed, taps), "engine-pert"))
        if pert and "sglang" in modes:
            jobs.append((Job(f"sglang-{n}-{sha}", ids, "sglang", False, None, False), "sglang"))
        if pert and "fp32" in modes:
            jobs.append((Job(f"fp32-{n}-{sha}", ids, "fp32", False, None, False), "fp32"))
    return jobs


def job_key(job, kp: dict):
    from ergo_tpu.reference.cache import OracleKey
    rest = {k: v for k, v in kp.items() if k not in ("mode", "mxfp8_act")}
    return OracleKey.make(ids=list(job.ids), mode=job.mode, mxfp8_act=job.mxfp8_act, perturb_seed=job.perturb_seed,
                          **rest)


def special_ids_for(cfg: dict) -> list[int]:
    """Every id the strict-thinking mask can touch (control ids incl. ctrl2, below vocab): stored per entry."""
    from ergo_tpu.config import CTRL
    return sorted({int(v) for v in CTRL.values() if int(v) < int(cfg["vocab_size"])})


# ------------------------------------------------------------------------------------------------ floors
def p90(x) -> float | None:
    x = np.asarray(x, np.float64)
    return float(np.percentile(x, 90)) if x.size else None


def compute_floors(cache, planned: list, kp: dict, cfg: dict) -> dict:
    """F, F_sglang, MXFP8 delta (p90 |d target logprob| pooled over the pert prompts) and the L2 re-based bars
    (4 x max engine-vs-engine-pert added_rel_err per layer kind on the layer prompt). Needs every entry."""
    from ergo_tpu.reference import naive
    from ergo_tpu.runtime.gates import layer_errors
    by: dict[tuple, dict] = {}
    for job, var in planned:
        by.setdefault(job.ids, {})[var] = job
    pools: dict[str, list] = {"F": [], "F_sglang": [], "mxfp8_delta": []}
    per_prompt: list[dict] = []
    missing: list[str] = []
    added: dict[str, list] = {"dense": [], "moe": []}
    per_layer: list[dict] = []

    def entry(job):
        e = cache.get(job_key(job, kp))
        if e is None:
            missing.append(job.name)
        return e

    for ids, vs in by.items():
        if "engine" not in vs or len(vs) == 1:
            continue
        base = entry(vs["engine"])
        if base is None:
            continue
        row: dict[str, Any] = {"len": len(ids)}
        for name, var in (("F", "engine-pert"), ("F_sglang", "sglang"), ("mxfp8_delta", "engine-mx8off")):
            if var not in vs:
                continue
            e = entry(vs[var])
            if e is None:
                continue
            d = np.abs(np.asarray(base["target_logprob"]) - np.asarray(e["target_logprob"]))
            pools[name].append(d)
            row[name] = p90(d)
            if name == "F" and vs["engine"].taps and vs[var].taps:
                for i in base.tap_layers():
                    a, b = base.taps([i])[i], e.taps([i])[i]
                    err = layer_errors(a["h_in"], a["h_out"], b["h_in"], b["h_out"])["added_rel_err"]
                    kind = "moe" if naive._is_moe(cfg, i) else "dense"
                    added[kind].append(err)
                    per_layer.append({"len": len(ids), "layer": i, "kind": kind, "added_rel_err": err})
        per_prompt.append(row)
    fl: dict[str, Any] = {k: p90(np.concatenate(v)) if v else None for k, v in pools.items()}
    fl["n_rows"] = {k: int(sum(len(x) for x in v)) for k, v in pools.items()}
    fl["l2_bars"] = {k: (4.0 * max(v) if v else None) for k, v in added.items()}
    fl["l2_max_added_rel_err"] = {k: (max(v) if v else None) for k, v in added.items()}
    fl["per_prompt"], fl["per_layer"], fl["missing_entries"] = per_prompt, per_layer, missing
    return fl


def entry_provenance_mixed(cache, planned: list, kp: dict, *, strict: bool = False) -> list[str]:
    """Sharded precompute (audit #10): the entries of one floor computation must come from hosts of equal provenance
    (shard.PROVENANCE_FREE fields aside). Entries without a recorded provenance (unsharded runs) are skipped, or with
    `strict` (--merge-only) form their own class "unrecorded" (so shard entries mixed with entries of unknown origin
    are refused). Entry handles are closed."""
    from ergo_tpu.reference import shard as SH
    seen: dict[str, tuple[str, dict]] = {}
    for job, _ in planned:
        e = cache.get(job_key(job, kp))
        try:
            p = None if e is None else (e.meta.get("provenance") if isinstance(e.meta, dict) else None)
        finally:
            if e is not None and hasattr(e, "close"):
                e.close()
        if not p:
            if strict and e is not None:
                seen.setdefault("unrecorded", (job.name, {"provenance": "unrecorded"}))
            continue
        sig = json.dumps({k: v for k, v in p.items() if k not in SH.PROVENANCE_FREE}, sort_keys=True, default=str)
        seen.setdefault(sig, (job.name, p))
    if len(seen) <= 1:
        return []
    (n0, p0), *rest = seen.values()
    return [f"{n}: {SH.provenance_diff(p0, p)} (vs {n0})" for n, p in rest]


def _fmt(x) -> str:
    return "—" if x is None else f"{x:.4g}"


def _set_row(text: str, pat: str, value: str, run: str, what: str) -> str:
    """Replace the last two cells (value, run) of the §8 table row matching `pat` (cells may hold escaped pipes)."""
    def sub(m):
        head = m.group(0).rsplit("|", 3)[0]
        return f"{head}| {value} | {run} |"
    out, n = re.subn(pat, sub, text, count=1, flags=re.M)
    if n != 1:
        raise ValueError(f"GATES.md §8 row for {what} not found")
    return out


def apply_floors(text: str, floors: dict, run: str) -> str:
    """GATES.md: the §8 table rows (value + run) and, per the change rule, F in the values block. The "L2 re-based
    bars" row is report-only since GATES v2 (audit A6: L2 gates own_rel_err, whose engine-vs-engine-pert error is 0
    by construction): it is NOT copied into added_bar_* (that would loosen gating bars after the data, DR#1)."""
    out = text
    for pat, k in ((r"^\| F = p90 .*\|[ \t]*$", "F"), (r"^\| F_sglang = .*\|[ \t]*$", "F_sglang"),
                   (r"^\| MXFP8 on/off delta .*\|[ \t]*$", "mxfp8_delta")):
        out = _set_row(out, pat, f"{_fmt(floors.get(k))} [M]", run, k)
    bars = floors.get("l2_bars") or {}
    out = _set_row(out, r"^\| L2 re-based bars .*\|[ \t]*$",
                   f"dense {_fmt(bars.get('dense'))}, moe {_fmt(bars.get('moe'))} [M]", run, "L2 bars")
    m = re.search(r"```json contract-values\s*\n(.*?)\n```", out, re.S)
    if m is None:
        raise ValueError("GATES.md has no contract-values block")
    block = m.group(1)
    if floors.get("F") is not None:
        block = re.sub(r'"F": [^,\n]+', f'"F": {float(floors["F"]):.6g}', block, count=1)
    json.loads(block)
    return out[: m.start(1)] + block + out[m.end(1):]


# ------------------------------------------------------------------------------------------------ main pass
def open_checkpoint(spec: str):
    from ergo_tpu.loader.source import IndexedTensorSource, open_byte_source
    bs = open_byte_source(spec)
    cfg = json.loads(bytes(bs.read("config.json", 0, bs.size("config.json"))).decode("utf-8"))
    return bs, IndexedTensorSource(bs), cfg


def run_precompute(a, *, cache=None, source=None, byte_source=None, cfg=None, on_layer=None) -> dict:
    from ergo_tpu.reference import cache as C
    from ergo_tpu.reference.stream import StreamOracle
    if byte_source is None:
        byte_source, source, cfg = open_checkpoint(a.ckpt)
    cache = cache or C.OracleCache(a.cache_dir, a.upload or None,
                                   drop_local_after_upload=getattr(a, "drop_local_after_upload", False))
    kp = C.key_params(source=byte_source, mode="engine", mxfp8_act=True, shared_layout=a.shared_layout,
                      round_route_bf16=a.round_route_bf16)
    prompts = load_prompts(a.prompts, a.sets)
    planned = plan_jobs(prompts, modes=a.modes, mxfp8=a.mxfp8, pert_lens=set(a.pert_prompts),
                        drop_lens=set(a.drop_lens))
    from ergo_tpu.reference import shard as SH
    shard = SH.parse_shard(getattr(a, "shard", None))
    mine = planned
    if shard is not None:       # audit #10: this shard's jobs of a plan over ALL planned jobs (cache state ignored)
        owner = SH.assign([len(j.ids) for j, _ in planned], shard[1])
        mine = [jv for jv, k in zip(planned, owner) if k == shard[0]]
    todo = [(j, v) for j, v in mine if not cache.has(job_key(j, kp))]
    rep: dict[str, Any] = {"planned": [{"job": j.name, "variant": v, "len": len(j.ids), "taps": j.taps,
                                        "key": job_key(j, kp).digest} for j, v in planned],
                           "computed": [], "skipped_existing": len(mine) - len(todo), "key_params": kp}
    shard_meta: dict[str, Any] = {}
    if shard is not None:
        rep["shard"] = {"i": shard[0], "n": shard[1], "jobs": [j.name for j, _ in mine],
                        "provenance": shard_provenance(a, kp)}
        shard_meta = {"shard": f"{shard[0]}/{shard[1]}", "provenance": rep["shard"]["provenance"]}
    log(f"{len(planned)} jobs planned, "
        + (f"{len(mine)} in this shard, " if shard is not None else "")
        + f"{len(todo)} to compute ({rep['skipped_existing']} already cached)")
    if getattr(a, "merge_only", False):
        return merge_only_floors(a, cache, planned, kp, cfg, rep)
    special = special_ids_for(cfg)
    oracle = StreamOracle(source, cfg, mode="engine", shared_expert_layout=a.shared_layout,
                          round_route_weights_bf16=a.round_route_bf16)
    t0 = time.perf_counter()
    if todo:
        def on_job(job, res):
            key = job_key(job, kp)
            path = cache.put(key, C.build_entry(key, job.ids, res["logits"], k=a.topk, special_ids=special,
                                                router_margin=res["router_margin"], taps=res["taps"],
                                                extra_meta=dict({"job": job.name}, **shard_meta)))
            rep["computed"].append({"job": job.name, "file": path.name, "bytes": path.stat().st_size})
            log(f"entry {job.name} -> {path.name} ({path.stat().st_size / 1e6:.1f} MB)")

        ck = Path(a.ckpt_root) / (oracle.run_key() + (f"-shard-{shard[0]}of{shard[1]}" if shard else ""))
        oracle.prefill_many([j for j, _ in todo], ckpt_dir=ck, threads=a.threads, on_job=on_job,
                            on_layer=on_layer, dequant_cache_gb=a.dequant_cache_gb, log=log,
                            store_f32=a.store_f32, job_threads=a.job_threads)
        st = getattr(oracle, "last_stats", {})
        rep["stream"] = {k: st.get(k) for k in ("resumed_from", "bytes_read", "read_s", "dequantized")}
        rep["stream"]["read_mb_s"] = round(st["bytes_read"] / 1e6 / st["read_s"], 1) if st.get("read_s") else None
        rep["ckpt_dir"] = str(ck)
    rep["wall_s"] = round(time.perf_counter() - t0, 1)
    rep["uploads"] = cache.uploads
    rep["cache_errors"] = cache.errors
    if shard is not None:       # floors need every entry: the merge is the unsharded rerun (all cache hits)
        missing = [j.name for j, _ in mine if not cache.has(job_key(j, kp))]
        rep["shard"]["missing"] = missing
        rep["floors"] = rep["gates_md"] = None
        rep["ok"] = not cache.errors and not missing and all(u["ok"] for u in cache.uploads)
        if rep["ok"] and rep.get("ckpt_dir") and not a.keep_ckpt:
            shutil.rmtree(rep["ckpt_dir"], ignore_errors=True)
            rep["ckpt_removed"] = True
        return rep
    rep["floors"] = fl = compute_floors(cache, planned, kp, cfg)
    rep["gates_md"] = {"F": fl["F"], "F_sglang": fl["F_sglang"], "mxfp8_delta": fl["mxfp8_delta"],
                       "l2_bars": fl["l2_bars"]}
    rep["ok"] = not cache.errors and not fl["missing_entries"] and all(u["ok"] for u in cache.uploads)
    if rep["ok"] and rep.get("ckpt_dir") and not a.keep_ckpt:
        shutil.rmtree(rep["ckpt_dir"], ignore_errors=True)       # /dev/shm is RAM: drop the layer checkpoints
        rep["ckpt_removed"] = True
    return rep


def shard_provenance(a, kp: dict) -> dict:
    """reference/shard.provenance of this run (+ the oracle flags that may change the bits: job_threads, store_f32;
    dequant_cache_gb informational)."""
    from ergo_tpu.reference import shard as SH
    return SH.provenance(code_sha=kp.get("code_sha"),
                         extra={"argv": getattr(a, "argv_", None), "job_threads": int(getattr(a, "job_threads", 1)),
                                "store_f32": bool(getattr(a, "store_f32", False)),
                                "dequant_cache_gb": float(getattr(a, "dequant_cache_gb", 0.0))})


def merge_only_floors(a, cache, planned: list, kp: dict, cfg: dict, rep: dict) -> dict:
    """B6 merge after a sharded precompute (--merge-only; review 2026-12-03): no oracle math on this host. Refuses
    (ok False, nothing computed) when any planned entry is missing (a shard still running, failed or not uploaded),
    and when the entries' provenance is mixed (strict: entries without a recorded provenance count as their own
    class). Otherwise the floors exactly as the unsharded command computes them."""
    t0 = time.perf_counter()
    missing = [j.name for j, _ in planned if not cache.has(job_key(j, kp))]
    rep.update(merge_only=True, floors=None, gates_md=None)
    if missing:
        rep.update(ok=False, missing=missing,
                   refused=[f"--merge-only: {len(missing)} of {len(planned)} entries missing (shard still running, "
                            f"failed or not uploaded; rerun that shard): {missing[:8]}"])
    else:
        rep["floors"] = fl = compute_floors(cache, planned, kp, cfg)
        rep["gates_md"] = {"F": fl["F"], "F_sglang": fl["F_sglang"], "mxfp8_delta": fl["mxfp8_delta"],
                           "l2_bars": fl["l2_bars"]}
        mixed = entry_provenance_mixed(cache, planned, kp, strict=True)
        if mixed:
            rep["provenance_mixed"] = mixed
        rep["ok"] = not cache.errors and not fl["missing_entries"] and not mixed
    rep["wall_s"] = round(time.perf_counter() - t0, 1)
    rep["uploads"] = cache.uploads
    rep["cache_errors"] = cache.errors
    return rep


# ------------------------------------------------------------------------------------------------ deferred check
def check_cache_remote(a, todo: dict) -> str | None:
    """requests-gates #2 (audit A3 row 6b): the --todo pass reads the cache the gates hit (--upload, else
    --cache-remote, else the run's gate.oracle_cache gs:// prefix recorded in the todo), so the B6a entries are not
    recomputed (multi-hour CPU). Entries the check computes are uploaded only with an explicit --upload."""
    remote = a.upload or getattr(a, "cache_remote", "") or ""
    loc = str((todo.get("gate_spec") or {}).get("oracle_cache") or "")
    if not remote and loc.startswith("gs://"):
        remote = loc
    return remote or None


def todo_sequences(todo: dict) -> tuple[list[tuple], list[set]]:
    """The distinct sequences of an oracle_todo.json in todo order (prefill ids, or prompt + gen[:-1]) and, per
    sequence, the gates that need it."""
    seqs: list[tuple] = []
    gates: list[set] = []
    for it in todo["items"]:
        ids = it["ids"] if it["kind"] == "prefill_rows" else list(it["prompt"]) + list(it["gen"][:-1])
        t = tuple(int(i) for i in ids)
        if not t:
            continue
        if t not in seqs:
            seqs.append(t)
            gates.append({it["gate"]})
        else:
            gates[seqs.index(t)].add(it["gate"])
    return seqs, gates


def _check_oracle(source, cfg, kp):
    from ergo_tpu.reference.stream import StreamOracle
    return StreamOracle(source, cfg, mode="engine", mxfp8_act=kp["mxfp8_act"], shared_expert_layout=kp["shared_layout"],
                        round_route_weights_bf16=kp["round_route_bf16"])


def _check_pass(a, oracle, kp, cache, need: list[tuple], ck: Path, on_logits, *, names: str = "index") -> None:
    """One layer-major pass over `need` (the deferred checker's jobs); each result goes to `on_logits(ids, logits)`
    and (cache set) into the cache, uploaded only with an explicit --upload. names: "index" (the unsharded
    checker's chk-<i>-<len>, unchanged) or "sha" (chk-<ids_sha[:20]>-<len>: stable when `need` shrinks on a rerun,
    so a resumed shard keeps its layer checkpoint; review 2026-12-03)."""
    from ergo_tpu.reference import cache as C
    from ergo_tpu.reference import shard as SH
    from ergo_tpu.reference.stream import Job
    special = special_ids_for(oracle.cfg)
    if names == "sha":
        jobs = [Job(f"chk-{SH.ids_sha(s)[:20]}-{len(s)}", s, "engine", kp["mxfp8_act"]) for s in need]
    else:
        jobs = [Job(f"chk-{i}-{len(s)}", s, "engine", kp["mxfp8_act"]) for i, s in enumerate(need)]

    def on_job(job, res):
        on_logits(tuple(job.ids), res["logits"])
        if cache is not None:
            key = C.OracleKey.make(ids=list(job.ids), **kp)
            cache.put(key, C.build_entry(key, job.ids, res["logits"], k=a.topk, special_ids=special,
                                         router_margin=res["router_margin"], extra_meta={"job": job.name}),
                      upload=bool(a.upload))
    oracle.prefill_many(jobs, ckpt_dir=ck, threads=a.threads,
                        on_job=on_job, dequant_cache_gb=a.dequant_cache_gb, log=log,
                        store_f32=a.store_f32, job_threads=a.job_threads)
    if not getattr(a, "keep_ckpt", False):
        shutil.rmtree(ck, ignore_errors=True)    # review:1 MED 1: /dev/shm is RAM; the check is complete here


def seal_gates(a, todo: dict, table: dict, gates: list[str] | None = None) -> dict:
    """Re-seal the gate results from the oracle logits `table` {ids tuple: f32 [T, V]} (runtime.gates
    complete_deferred). gates: only these (a partial seal: their items only), default all."""
    from ergo_tpu.runtime import gates as G
    if gates is not None:
        todo = dict(todo, items=[it for it in todo["items"] if it["gate"] in set(gates)])
    results = {}
    run_dir = Path(a.todo).parent
    for gate in sorted({it["gate"] for it in todo["items"]}):
        given = [r for r in (a.result or []) if Path(r).name.startswith(f"gate-{gate}.")]
        path = Path(given[0]) if given else run_dir / f"gate-{gate}.rank0.json"
        results[gate] = json.loads(path.read_text(encoding="utf-8"))
    ctx = G.todo_ctx(todo)
    provider = G.InlineOracle(ctx, oracle=G._FixedLogits(table))
    provider.source = "checker"
    sealed = G.complete_deferred(todo, results, provider, ctx)
    return {"ok": all(r["status"] == "PASS" for r in sealed.values()),
            "status": {g: r["status"] for g, r in sealed.items()}, "results": sealed}


def covered_gates(todo: dict, table: dict) -> list[str]:
    """Gates whose every sequence has oracle logits in `table`."""
    seqs, sg = todo_sequences(todo)
    allg = sorted({it["gate"] for it in todo["items"]})
    return [g for g in allg if all(s in table for s, gs in zip(seqs, sg) if g in gs)]


def run_check(a, *, source=None, byte_source=None, cfg=None, cache=None, **inject) -> dict:
    """--todo: recompute every request of oracle_todo.json (one layer-major pass) and re-seal the gate results.
    --shard i/n: compute only this shard's sequences into a shard directory (no seal); --merge-shards: seal from the
    shard directories (no checkpoint, no oracle math)."""
    from ergo_tpu.reference import cache as C
    from ergo_tpu.reference import shard as SH
    todo = json.loads(Path(a.todo).read_text(encoding="utf-8"))
    if getattr(a, "merge_shards", None):
        return run_merge(a, todo, **inject)
    if byte_source is None:
        byte_source, source, cfg = open_checkpoint(a.ckpt)
    kp_want = todo.get("key_params") or {}
    kp = C.key_params(source=byte_source, mode="engine", mxfp8_act=bool(todo.get("mxfp8_act", True)),
                      shared_layout=todo.get("shared_layout", "in_out"),
                      round_route_bf16=bool(todo.get("round_route_weights_bf16", False)))
    diff = sorted(k for k in kp if kp_want.get(k) != kp[k])
    if diff:
        return {"ok": False, "refused": f"oracle key params differ from the run's: {diff}", "want": kp_want,
                "have": kp}
    seqs, seq_gates = todo_sequences(todo)
    remote = check_cache_remote(a, todo)
    if cache is None and a.cache_dir:
        cache = C.OracleCache(a.cache_dir, remote,
                              drop_local_after_upload=getattr(a, "drop_local_after_upload", False))
    shard = SH.parse_shard(getattr(a, "shard", None))
    if shard is not None:
        return run_check_shard(a, todo, seqs, seq_gates, shard, kp, cache, source, cfg, **inject)
    priority = list(getattr(a, "priority", None) or [])
    waves = int(getattr(a, "waves", 1) or 1)
    if priority:            # fast path: the priority gates' sequences first (their heads, then their files)
        order = SH.priority_order(seq_gates, priority)
        seqs, seq_gates = [seqs[i] for i in order], [seq_gates[i] for i in order]
    wave_of = SH.priority_waves(seq_gates, priority, waves)
    table: dict[tuple, np.ndarray] = {}
    need: list[tuple] = []
    for s in seqs:
        e = cache.get(C.OracleKey.make(ids=list(s), **kp)) if cache is not None else None
        if e is not None and "logits" in e:
            table[s] = e["logits"]
        else:
            need.append(s)
    log(f"deferred check: {len(seqs)} sequences, {len(seqs) - len(need)} from the cache, {len(need)} to compute")
    rep_waves = []
    if need:
        oracle = _check_oracle(source, cfg, kp)

        def on_logits(ids, lg):
            table[ids] = lg
        for w in sorted(set(wave_of)):
            part = [s for s, ww in zip(seqs, wave_of) if ww == w and s in need]
            if not part:
                continue
            ck = Path(a.ckpt_root) / ("check-" + oracle.run_key() + (f"-w{w}" if waves > 1 else ""))
            t0 = time.perf_counter()
            _check_pass(a, oracle, kp, cache, part, ck, on_logits)
            rep_waves.append({"wave": w, "n": len(part), "s": round(time.perf_counter() - t0, 1)})
            if waves > 1 and w == 0 and a.out:      # fast path: early verdict of the gates wave 0 completed
                done = covered_gates(todo, table)
                if done:
                    early = seal_gates(a, todo, table, done)
                    early.update(partial=True, pending=sorted({it["gate"] for it in todo["items"]} - set(done)))
                    p = Path(a.out).with_suffix(".wave0.json")
                    p.write_text(json.dumps(early, indent=1, default=str), encoding="utf-8")
                    log(f"wave 0 verdict ({done}): {early['status']} -> {p}")
    out = seal_gates(a, todo, table)
    if rep_waves and (waves > 1 or priority):
        out["waves"] = rep_waves
    return out


def _loadavg():
    """PB ops-pod-infra/028: every timing number of a shared host carries its load."""
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except (AttributeError, OSError):
        return None


def run_check_shard(a, todo, seqs, seq_gates, shard, kp, cache, source, cfg, *, shard_upload=None) -> dict:
    """--todo --shard i/n: this shard's sequences (make_plan over ALL sequences) -> <shard-out>/<run>/shard-<i>of<n>/
    (logits + manifest, resumable); cache hits with full logits are copied, the rest computed wave by wave."""
    from ergo_tpu.reference import cache as C
    from ergo_tpu.reference import shard as SH
    i, n = shard
    la0 = _loadavg()
    priority = list(getattr(a, "priority", None) or [])
    waves = int(getattr(a, "waves", 1) or 1)
    plan = SH.make_plan(seqs, seq_gates, n, waves=waves, priority=priority)
    tsha = SH.todo_sha(todo)
    name = f"shard-{i}of{n}"
    out_dir = Path(a.shard_out) / str(todo.get("run_id") or tsha[:16]) / name
    header = {"todo_sha": tsha, "run_id": todo.get("run_id"), "shard": i, "n_shards": n, "waves": waves,
              "priority": priority, "plan": plan, "key_params": kp, "provenance": shard_provenance(a, kp)}
    remote = (a.shard_upload.rstrip("/") + "/" + name + "/") if getattr(a, "shard_upload", "") else None
    w = SH.ShardWriter(out_dir, header, remote=remote, upload=shard_upload or C.gcs_upload)
    mine = [k for k in SH.priority_order(seq_gates, priority) if plan[k]["shard"] == i]
    resumed = [plan[k]["ids_sha"] for k in mine if w.done(plan[k]["ids_sha"])]
    log(f"shard {i}/{n}: {len(mine)} of {len(seqs)} sequences ({len(resumed)} already in {out_dir})")
    oracle = None
    rep_waves = []
    for wv in sorted({plan[k]["wave"] for k in mine}):
        need = []
        for k in mine:
            if plan[k]["wave"] != wv or w.done(plan[k]["ids_sha"]):
                continue
            s = seqs[k]
            e = cache.get(C.OracleKey.make(ids=list(s), **kp)) if cache is not None else None
            if e is not None and "logits" in e:
                w.put(s, e["logits"], wave=wv, source="cache")
            else:
                need.append(s)
            if e is not None:
                e.close()
        if need:
            oracle = oracle or _check_oracle(source, cfg, kp)
            ck = Path(a.ckpt_root) / f"check-{oracle.run_key()}-{name}-w{wv}"
            t0 = time.perf_counter()
            _check_pass(a, oracle, kp, cache, need, ck,
                        lambda ids, lg, wv=wv: w.put(ids, lg, wave=wv, source="computed"), names="sha")
            rep_waves.append({"wave": wv, "n": len(need), "s": round(time.perf_counter() - t0, 1)})
            log(f"shard {i}/{n} wave {wv}: {len(need)} sequences in {rep_waves[-1]['s']} s -> {out_dir}")
    w.finish()
    missing = [plan[k]["ids_sha"] for k in mine if not w.done(plan[k]["ids_sha"])]
    errors = list(w.errors) + list(getattr(cache, "errors", None) or [])
    return {"ok": not missing and not errors, "shard": {"i": i, "n": n, "dir": str(out_dir), "remote": remote,
                                                         "sequences": len(mine), "resumed": len(resumed),
                                                         "waves": rep_waves, "missing": missing,
                                                         "push_failures": sum(not x["ok"] for x in w.push_log)},
            "errors": errors, "provenance": header["provenance"], "loadavg": {"start": la0, "end": _loadavg()},
            "merge_hint": f"--todo {a.todo} --merge-shards <the {n} shard dirs, comma-separated> --out VERDICT.json"}


def run_merge(a, todo: dict, *, shard_download=None) -> dict:
    """--todo --merge-shards D0,D1,...: check the shard directories (or gs:// prefixes) and seal from their logits
    with the unsharded checker's code. --partial: seal the gates whose sequences are all present, the rest pending."""
    from ergo_tpu.reference import cache as C
    from ergo_tpu.reference import shard as SH
    root = Path(a.shard_out) / "merge"
    try:
        dirs = [SH.fetch_shard(s, root, download=shard_download or C.gcs_download) for s in a.merge_shards]
    except (OSError, ValueError) as e:
        return {"ok": False, "refused": [f"fetching shards: {e!r}"]}
    heads = [json.loads((d / SH.MANIFEST).read_text(encoding="utf-8")) for d in dirs if (d / SH.MANIFEST).exists()]
    if not heads:
        return {"ok": False, "refused": [f"no shard manifest in {a.merge_shards}"]}
    seqs, seq_gates = todo_sequences(todo)
    h0 = heads[0]
    plan = SH.make_plan(seqs, seq_gates, int(h0.get("n_shards") or 1), waves=int(h0.get("waves") or 1),
                        priority=list(h0.get("priority") or []))
    partial = bool(getattr(a, "partial", False))
    got = SH.load_shards(dirs, todo_digest=SH.todo_sha(todo), key_params=todo.get("key_params") or {}, plan=plan,
                         partial=partial)
    rep: dict[str, Any] = {"merged_from": got["shards"], "provenance": got["provenance"]}
    if got["problems"]:
        return dict(rep, ok=False, refused=got["problems"])
    table = {s: got["table"][SH.ids_sha(s)] for s in seqs if SH.ids_sha(s) in got["table"]}
    allg = sorted({it["gate"] for it in todo["items"]})
    done = covered_gates(todo, table)
    log(f"merge: {len(got['shards'])} shards, {len(table)}/{len(seqs)} sequences, gates sealed {done}")
    if not done:
        return dict(rep, ok=False, partial=True, pending=allg, status={}, results={})
    out = seal_gates(a, todo, table, None if done == allg else done)
    out.update(rep)
    pending = [g for g in allg if g not in done]
    if pending:
        out.update(ok=False, partial=True, pending=pending)
    return out


# ------------------------------------------------------------------------------------------------ CLI
def _csv(s: str) -> list[str]:
    return [x for x in (s or "").split(",") if x]


def _ints(s: str) -> list[int]:
    return [int(x) for x in _csv(s)]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="B6 oracle precompute + noise floor (host CPU only)")
    ap.add_argument("--prompts", help="B3 prompt JSON (scratch/gate_prompts_v2.json)")
    ap.add_argument("--sets", type=_csv, default=list(DEFAULT_SETS))
    ap.add_argument("--modes", type=_csv, default=["engine", "engine-pert", "sglang"])
    ap.add_argument("--mxfp8", type=_csv, default=["on", "off"])
    ap.add_argument("--pert-prompts", type=_ints, default=[65, 987])
    ap.add_argument("--drop-lens", type=_ints, default=[],
                    help="fallback (GCS < 300 MB/s): prompt lengths to leave out, e.g. 2100")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--cache-dir", default="/dev/shm/ergo/oracle-cache")
    ap.add_argument("--upload", default="", help=f"gs:// prefix under {UPLOAD_PREFIX} ('' = local only)")
    ap.add_argument("--ckpt-root", default="/dev/shm/ergo/oracle-ckpt")
    ap.add_argument("--keep-ckpt", action="store_true", help="keep the layer checkpoints after a successful run")
    ap.add_argument("--drop-local-after-upload", action="store_true",
                    help="delete each local cache entry (RAM-backed) once its upload succeeded (review:1 MED 1)")
    ap.add_argument("--shared-layout", default="in_out", choices=["in_out", "out_in"])
    ap.add_argument("--round-route-bf16", action="store_true", help="must equal the gate run's runtime setting")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--dequant-cache-gb", type=float, default=48.0)
    ap.add_argument("--store-f32", action="store_true", help="cache prefetched experts as f32 (needs ~70 GB/layer)")
    ap.add_argument("--job-threads", type=int, default=1, help="run the jobs of a layer in parallel threads")
    ap.add_argument("--min-avail-gb", type=float, default=120.0)
    ap.add_argument("--min-headroom-gb", type=float, default=60.0)
    ap.add_argument("--nice", type=int, default=19)
    ap.add_argument("--oom-score-adj", type=int, default=1000)
    ap.add_argument("--proc-root", default="/proc")
    ap.add_argument("--proc-self", default="/proc/self")
    ap.add_argument("--meminfo", default="/proc/meminfo")
    ap.add_argument("--cgroup", default="/sys/fs/cgroup")
    ap.add_argument("--todo", help="deferred check: <run_dir>/oracle_todo.json")
    ap.add_argument("--cache-remote", default="",
                    help="--todo: gs:// cache prefix to READ (default: the run's gate.oracle_cache, from the todo)")
    ap.add_argument("--result", action="append", help="gate result JSON (default <todo dir>/gate-<gate>.rank0.json)")
    # audit #10: sharding over CPU hosts + fast path (all default off = the single-host behaviour)
    ap.add_argument("--shard", default="", help="i/n (0-based): compute only shard i of n (by sequence / job; "
                    "docs/ORACLE-SHARDING.md). --todo: logits to --shard-out, no seal; precompute: cache entries, "
                    "no floors (merge = the unsharded rerun, all cache hits)")
    ap.add_argument("--shard-out", default="/dev/shm/ergo/oracle-shards",
                    help="--todo --shard: root of the shard directories (<root>/<run_id>/shard-<i>of<n>/)")
    ap.add_argument("--shard-upload", default="",
                    help=f"--todo --shard: also mirror the shard directory under this gs:// prefix (under "
                         f"{UPLOAD_PREFIX})")
    ap.add_argument("--merge-shards", type=_csv, default=[],
                    help="--todo: seal from these shard directories / gs:// shard prefixes (comma-separated)")
    ap.add_argument("--partial", action="store_true",
                    help="--merge-shards: seal the gates whose sequences are all present; the rest stay pending")
    ap.add_argument("--allow-local-shard", action="store_true",
                    help="precompute --shard without --upload (the entries stay on this host; tests / one host)")
    ap.add_argument("--priority", type=_csv, default=[],
                    help="--todo fast path: gate names (e.g. decode_parity) whose sequences run first")
    ap.add_argument("--waves", type=int, default=1, choices=[1, 2],
                    help="--todo: 2 = the --priority gates' sequences in a first layer-major pass (their verdict "
                         "lands in <out>.wave0.json, or merge --partial), the rest in a second")
    ap.add_argument("--merge-only", action="store_true",
                    help="precompute: the B6 merge after --shard runs: refuse (no oracle math) when any entry is "
                         "missing or the entries' provenance is mixed; else the floors")
    ap.add_argument("--torch-threads", type=int, default=0,
                    help="pin torch intra-op threads (0 = torch default). Shards merge only with equal values")
    ap.add_argument("--apply-floors", help="OUT.json of a precompute run: write its floors into --gates-md")
    ap.add_argument("--gates-md", default=str(ROOT / "docs" / "GATES.md"))
    ap.add_argument("--run", default="", help="run label for GATES.md §8 (default: the OUT file stem)")
    ap.add_argument("--out", help="result JSON")
    return ap


def usage_errors(a) -> list[str]:
    """Flag combinations that make no sense (exit 64): sharding / fast-path flags outside their mode."""
    from ergo_tpu.reference import shard as SH
    out = []
    try:
        SH.parse_shard(a.shard)
    except ValueError as e:
        out.append(str(e))
    if a.merge_shards and not a.todo:
        out.append("--merge-shards needs --todo")
    if a.merge_shards and a.shard:
        out.append("--merge-shards and --shard are exclusive (merge after every shard finished)")
    if a.partial and not a.merge_shards:
        out.append("--partial only applies to --merge-shards")
    if (a.priority or a.waves != 1) and not a.todo:
        out.append("--priority / --waves apply to --todo (the deferred seal) only")
    if a.waves == 2 and not a.priority:
        out.append("--waves 2 needs --priority (the gates of the first wave)")
    if (a.shard_upload or a.merge_shards) and not a.todo:
        out.append("--shard-upload / --merge-shards apply to --todo only")
    if a.merge_shards and (a.priority or a.waves != 1):
        out.append("--priority / --waves are read from the shard manifests at --merge-shards (do not pass them)")
    if a.merge_only and (a.todo or a.shard):
        out.append("--merge-only is the B6 precompute merge (--prompts, without --shard)")
    return out


def preflight(a) -> list[str]:
    reasons = []
    if os.environ.get("JAX_PLATFORMS") != "cpu":
        reasons.append(f"JAX_PLATFORMS={os.environ.get('JAX_PLATFORMS')!r}: run under env -i ... JAX_PLATFORMS=cpu")
    if a.upload and not a.upload.startswith(UPLOAD_PREFIX):
        reasons.append(f"--upload {a.upload!r} is outside {UPLOAD_PREFIX}")
    if getattr(a, "shard_upload", "") and not a.shard_upload.startswith(UPLOAD_PREFIX):
        reasons.append(f"--shard-upload {a.shard_upload!r} is outside {UPLOAD_PREFIX}")
    for s in getattr(a, "merge_shards", None) or []:
        if s.startswith("gs://") and not s.startswith(UPLOAD_PREFIX):
            reasons.append(f"--merge-shards {s!r} is outside {UPLOAD_PREFIX}")
    if getattr(a, "shard", "") and not a.todo and not a.upload and not getattr(a, "allow_local_shard", False):
        reasons.append("precompute --shard without --upload: the merge host cannot see this shard's entries "
                       "(pass --upload gs://... or --allow-local-shard)")
    reasons += busy_reasons(a.proc_root)
    reasons += ram_reasons(a.min_avail_gb, a.min_headroom_gb, meminfo_path=a.meminfo, cgroup_base=a.cgroup)
    return reasons


def main(argv=None, **inject) -> int:
    a = build_parser().parse_args(argv)
    if a.apply_floors:
        rep = json.loads(Path(a.apply_floors).read_text(encoding="utf-8"))
        gm = Path(a.gates_md)
        text = apply_floors(gm.read_text(encoding="utf-8"), rep["floors"], a.run or Path(a.apply_floors).stem)
        gm.write_text(text, encoding="utf-8", newline="\n")
        log(f"floors written into {gm}")
        return EXIT_OK
    if not a.out or not (a.prompts or a.todo):
        print("need --out and --prompts (precompute) or --todo (deferred check)", file=sys.stderr)
        return EXIT_USAGE
    usage = usage_errors(a)
    if usage:
        print("; ".join(usage), file=sys.stderr)
        return EXIT_USAGE
    a.argv_ = list(argv) if argv is not None else sys.argv[1:]
    reasons = preflight(a)
    if reasons:
        log(f"REFUSED: {reasons}")
        Path(a.out).write_text(json.dumps({"ok": False, "refused": reasons}, indent=1), encoding="utf-8")
        return EXIT_REFUSED
    prio = apply_priority(a.nice, a.oom_score_adj, a.proc_self)
    log(f"priority {prio}")
    if a.torch_threads > 0:
        import torch
        torch.set_num_threads(int(a.torch_threads))
        prio["torch_threads"] = torch.get_num_threads()
    dog = RamWatchdog(lambda: ram_reasons(a.min_avail_gb, a.min_headroom_gb, meminfo_path=a.meminfo,
                                          cgroup_base=a.cgroup), on_trip=inject.pop("on_trip", None))
    dog.start()
    try:
        rep = run_check(a, **inject) if a.todo else run_precompute(a, **inject)
    finally:
        dog.stop.set()
    rep["priority"] = prio
    rep["argv"] = list(argv) if argv is not None else sys.argv[1:]
    Path(a.out).write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    summary = {k: rep.get(k) for k in ("ok", "status", "gates_md", "wall_s", "skipped_existing", "refused",
                                          "shard", "pending")}
    log(f"done: {json.dumps(summary, default=str)}")
    return EXIT_OK if rep.get("ok") else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
