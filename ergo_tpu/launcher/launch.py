"""preflight, start (tmux ergo-<run_id>), stop (recorded PIDs only), status, logs --tail (group F, DESIGN §8).
Never touches foreign processes; refuses to start if `fuser /dev/accel*` is non-empty, if the holder check itself
cannot run (`sudo -n fuser` fails: fail closed), or, when the optional pause file is configured (env
ERGO_PAUSE_FILE, off by default; for slices shared with other tenants' jobs), if it is missing on a worker
listed in ERGO_PAUSE_WORKERS (comma list, default all 8). Every host's preflight report is written to <run_dir>/preflight.rank<N>.json
(the worker copies it into its receipt). The tokenizer is NOT part of the git archive (fixtures/tokenizer is
gitignored): `stage.stage_tokenizer` ships it to rank 0 only, under <root>/tokenizer/<digest12> (`current` link).

Per host the launch plan is (rank = worker number = position in the host list):
  1. write run.json        `mkdir -p <run_dir> && cat > <run_dir>/run.json`            (stdin: run.json)
  2. preflight             `<venv>/bin/python - --op preflight ...`                     (stdin: remote/preflight.py)
  3. start                 refuse if /dev/accel* busy or the session exists; then
                           `tmux new-session -d -s ergo-<run_id> 'cd <src> || exit 9; trap true HUP TERM INT;
                            env -i HOME="$HOME" PATH="$PATH" ... K=V ... python -u -m ergo_tpu.runtime.worker
                            --run <run_dir>/run.json >> <run_dir>/rank<N>.log 2>&1; rc=$?;
                            env -i ... python -u -m ergo_tpu.runtime.worker --run ... --upload-only >> ... 2>&1;
                            exit $rc'`
PYTHONPATH is pinned to the staged `<root>/src/<sha12>` (not `current`), so re-staging during a run changes nothing
(LESSONS 3.6). The worker starts from an EMPTY environment (`env -i`) plus HOME / PATH / USER / LOGNAME / LANG and the
variables of `worker_env` (review fix: a new tmux session inherits the tmux SERVER's global environment, captured when
that user's server first started, and single-host TPU variables such as TPU_CHIPS_PER_PROCESS_BOUNDS /
TPU_VISIBLE_DEVICES from co-tenant or microbench sessions leaked into the full-slice launch: LESSONS 3.12). XLA_FLAGS /
LIBTPU_INIT_ARGS come only from the run's RuntimeConfig. The shell wrapper (not `exec`) uploads the run dir after the
worker exits however it ended (exit code, SIGTERM, SIGKILL, JAX coordination-service quick exit); the worker itself
then skips its in-process upload (`ERGO_ARTIFACTS_UPLOAD=wrapper`). The wrapper traps HUP/TERM/INT with a no-op
handler (reset to default in the python children), so `tmux kill-session` does not stop the upload.

Compile cache (PLAN §2 CC0, DR#24): `{root}/jax-cache-<key12>`, key = sha256(jax, jaxlib, libtpu versions reported by
preflight, XLA_FLAGS, LIBTPU_INIT_ARGS, mesh) [+ commit for sweeps, `cache_key_commit=True`]; the code sha is NOT in
the key (JAX's own per-entry key covers the HLO incl. Mosaic payloads; attempt 2 hit across a commit change [M]). The
key is resolved after preflight (versions), then per host `--op cache-prepare` (stdin: CACHE_PREP_SRC) renames the
legacy unkeyed `{root}/jax-cache` to the key dir when the run matches the attempts-1..3 profile (idempotent: never
over an existing key dir), touches the key dir, keeps the `CACHE_KEEP` newest key dirs (R0) and reports presence /
files / bytes / boot_id into the rank's preflight report (-> receipt). run.json is rewritten with the resolved dir.
`dump_hlo=True` disables the cache for that launch (a hit produces no dump: DR#11, PB 006).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import time
from pathlib import Path

from ergo_tpu.launcher.hosts import Host, remote_command, run_all

ROOT = "/dev/shm/ergo"
DEFAULT_COORDINATOR = os.environ.get("ERGO_COORDINATOR") or "YOUR_W0_INTERNAL_IP:8476"   # rank 0 internal IP
DEFAULT_SOURCE = "gs://YOUR_BUCKET/models/Ergo-mxfp4/"
DEFAULT_DRAFT_SOURCE = "gs://YOUR_BUCKET/models/Ergo-dspark/"   # SPEC-DECODE §1 staging (S1)
SPEC_LOCAL_RING_SLACK = 128               # §7: the local ring slack a spec run gets unless runtime sets it
ARTIFACTS_PREFIX = "gs://YOUR_BUCKET/ergo-tpu/runs/"     # run artifacts are copied here
PAUSE_FILE = os.environ.get("ERGO_PAUSE_FILE") or None   # optional pause file (e.g. ~/pause/STOP) that must
#                                          exist on PAUSE_WORKERS before a start; None = no check (default)
PAUSE_WORKERS = tuple(int(w) for w in (os.environ.get("ERGO_PAUSE_WORKERS") or "0,1,2,3,4,5,6,7").split(",")
                           if w.strip())   # workers that must have the pause file (env ERGO_PAUSE_WORKERS)
MAX_CLOCK_SKEW_S = 2.0                    # DESIGN §8 (the ssh round trip is excluded: see preflight())
SHM_CACHE_NEED_GB = 94.0 + 64.0           # estimate: per-host packed cache (DESIGN 7.2) + the ShmCache free reserve
# variables passed through from the tmux shell into the otherwise empty worker environment (everything else, all
# TPU_* / CLOUD_TPU_* / MEGASCALE_* / XLA_* / JAX_* included, is dropped by `env -i`)
PASS_ENV = ("HOME", "PATH", "USER", "LOGNAME")
LEADER_STOP_GRACE_S = 60.0                # `ergo stop`: rank 0 shuts down first (DESIGN §8), then the followers
FOLLOWER_EXIT_WAIT_S = 30.0               # followers get this long to exit on rank 0's shutdown before SIGTERM
LEGACY_CACHE = "jax-cache"                # the unkeyed dir of attempts 1-3 (migrated by renaming, never copied)
CACHE_KEEP = 2                            # newest key dirs kept per host (R0); the current key is always kept
PIN_SUFFIX = ".PINNED"                    # `{root}/jax-cache-<key>.PINNED`: never pruned (the migrated legacy cache)
DEFAULT_MESH = (8, 4)                     # RuntimeConfig.mesh_shape default (asserted in the tests)
# attempts 1-3 (r20261202-*): jax/jaxlib 0.11.2, no XLA_FLAGS / LIBTPU_INIT_ARGS, mesh (8, 4) [M]; libtpu is not
# compared (version string format [U]: a stale entry is a JAX-key miss, never a wrong hit)
LEGACY_CACHE_PROFILE = {"jax": "0.11.2", "jaxlib": "0.11.2", "xla_flags": "", "libtpu_init_args": "",
                        "mesh": [8, 4]}
CACHE_ROOT_PREFIX = "/dev/shm/ergo"       # cache-prepare never touches anything outside (R0 hygiene)
_PENDING = "<pending: key resolved after preflight>"


class LaunchError(RuntimeError):
    pass


def new_run_id(prefix: str = "r") -> str:
    return time.strftime(f"{prefix}%Y%m%d-%H%M%S", time.gmtime())


def make_run(*, commit: str, run_id: str | None = None, num_processes: int = 8, source: str = DEFAULT_SOURCE,
             config: str | dict | None = None, tokenizer_dir: str | None = None, runtime: dict | None = None,
             mode: str = "serve", coordinator: str = DEFAULT_COORDINATOR, server: dict | None = None,
             bench: dict | None = None, layers: int | None = None, root: str = ROOT, verify: str = "standard",
             shm_cache: str | None = None, shm_cache_need_gb: float | None = None,
             pause_file: str | None = PAUSE_FILE, pause_workers=PAUSE_WORKERS,
             control: dict | None = None, artifacts_upload: str | None = None,
             cache_versions: dict | None = None, cache_key_commit: bool = False, dump_hlo: bool = False,
             spec: dict | None = None, draft_source: str | None = None) -> dict:
    """The run.json shipped to every host (all hosts get the identical file). `artifacts_upload`: GCS prefix every
    rank copies its run dir to at exit (default `ARTIFACTS_PREFIX`; must stay under it: bucket guard).
    Compile cache: `cache_versions` ({jax, jaxlib, libtpu}) resolves the key now (else `start` resolves it from the
    preflight reports); `cache_key_commit` adds the commit to the key (sweeps); `dump_hlo` turns the cache off."""
    run_id = run_id or new_run_id()
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", run_id):
        raise LaunchError(f"bad run id {run_id!r}")
    src = f"{root}/src/{commit[:12]}"
    rt = dict(runtime or {})
    for k, v in list(rt.items()):
        if isinstance(v, tuple):
            rt[k] = list(v)
    spec = dict(spec or {})
    if spec.get("enabled"):              # §7: one ring layout for the run, slack 128 unless set explicitly
        rt.setdefault("local_ring_slack", SPEC_LOCAL_RING_SLACK)
        from ergo_tpu.config import apply_spec_bundle_pin     # JAX-free; SPEC_BUNDLE_PIN
        rt = apply_spec_bundle_pin(rt, spec)
    run = {
        "run_id": run_id, "commit": commit, "mode": mode, "num_processes": num_processes,
        "coordinator": coordinator,
        "model": {"source": source, "config": config, "tokenizer_dir": tokenizer_dir or f"{root}/tokenizer/current",
                  "verify": verify, "shm_cache": shm_cache, "layers": layers,
                  "draft_source": (draft_source or DEFAULT_DRAFT_SOURCE) if spec.get("enabled") else None,
                  "shm_cache_need_gb": (shm_cache_need_gb if shm_cache_need_gb is not None
                                        else (SHM_CACHE_NEED_GB if shm_cache else 0.0))},
        "preflight": {"pause_file": pause_file, "pause_workers": list(pause_workers),
                      "max_clock_skew_s": MAX_CLOCK_SKEW_S},
        "control": dict(control or {}),
        "runtime": rt,
        "spec": spec,
        "server": server or {"host": "127.0.0.1", "port": 8000, "api_key_file": f"{root}/state/api-key"},
        "paths": {"root": root, "src": src, "run_dir": f"{root}/runs/{run_id}",
                  "compile_cache": "" if dump_hlo else None, "venv": f"{root}/venv"},
        "compile_cache": {"key": None, "inputs": None, "key_commit": bool(cache_key_commit), "dump_hlo": bool(dump_hlo),
                          "migrate_legacy": False},
        "bench": bench or {},
        "artifacts": {"upload": artifacts_upload or ARTIFACTS_PREFIX},
    }
    if cache_versions is not None and not dump_hlo:
        resolve_compile_cache(run, cache_versions)
    return run


# ------------------------------------------------------------------------------------------------ CC0 compile cache
def cache_versions_from_reports(reports: dict) -> dict:
    """{jax, jaxlib, libtpu} from the preflight reports (preflight already fails when hosts disagree)."""
    seen = set()
    for rep in reports.values():
        v = (rep or {}).get("venv") or {}
        if v.get("jax"):
            seen.add((v.get("jax"), v.get("jaxlib"), v.get("libtpu") or v.get("libtpu-nightly")))
    if len(seen) != 1:
        raise LaunchError("compile cache key needs one jax/jaxlib/libtpu version set from preflight, got "
                          f"{sorted(seen, key=str)}")
    jax_v, jaxlib_v, libtpu_v = seen.pop()
    return {"jax": jax_v, "jaxlib": jaxlib_v, "libtpu": libtpu_v}


def cache_key_inputs(run: dict, versions: dict) -> dict:
    rt = run.get("runtime") or {}
    d = {"jax": versions.get("jax"), "jaxlib": versions.get("jaxlib"), "libtpu": versions.get("libtpu"),
         "xla_flags": " ".join(rt.get("xla_flags") or ()),
         "libtpu_init_args": " ".join(rt.get("libtpu_init_args") or ()),
         "mesh": [int(x) for x in (rt.get("mesh_shape") or DEFAULT_MESH)]}
    if (run.get("compile_cache") or {}).get("key_commit"):
        d["commit"] = run["commit"]
    return d


def compile_cache_key(inputs: dict) -> str:
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]


def legacy_profile_match(inputs: dict) -> bool:
    """True iff this run's key inputs are the ones the unkeyed `{root}/jax-cache` was built with (attempts 1-3)."""
    return "commit" not in inputs and all(inputs.get(k) == v for k, v in LEGACY_CACHE_PROFILE.items())


def resolve_compile_cache(run: dict, versions: dict) -> dict:
    """Set `paths.compile_cache` = `{root}/jax-cache-<key12>` and record the key inputs in run.json."""
    cc = run.setdefault("compile_cache", {})
    if cc.get("dump_hlo"):
        run["paths"]["compile_cache"] = ""
        return run
    inputs = cache_key_inputs(run, versions)
    key = compile_cache_key(inputs)
    cc.update(key=key, inputs=inputs, migrate_legacy=legacy_profile_match(inputs))
    run["paths"]["compile_cache"] = f"{run['paths']['root']}/{LEGACY_CACHE}-{key}"
    return run


CACHE_PREP_SRC = r'''
import argparse, json, os, re, shutil, sys
ap = argparse.ArgumentParser()
ap.add_argument("--op", default="cache-prepare")
ap.add_argument("--root", required=True)
ap.add_argument("--key", required=True)
ap.add_argument("--migrate", type=int, default=0)
ap.add_argument("--keep", type=int, default=2)
ap.add_argument("--no-prune", type=int, default=0)
a = ap.parse_args()
if not re.fullmatch(r"[0-9a-f]{12}", a.key) or a.keep < 1:
    print("ERGO_JSON " + json.dumps({"ok": False, "error": "bad key/keep"})); sys.exit(2)
root = a.root.rstrip("/")
kd = os.path.join(root, "jax-cache-" + a.key)
legacy = os.path.join(root, "jax-cache")
rep = {"ok": True, "key_dir": kd, "migrated": None, "pruned": []}
os.makedirs(root, exist_ok=True)
if os.path.isdir(legacy) and not os.path.islink(legacy):
    if not a.migrate:
        rep["migrated"] = "skipped: run differs from the legacy profile (legacy kept)"
    elif os.path.exists(kd):
        rep["migrated"] = "skipped: key dir exists (legacy kept)"
    else:
        os.rename(legacy, kd)
        rep["migrated"] = "renamed " + legacy + " -> " + kd
        with open(kd + ".PINNED", "w") as fh:          # review:1 MED 3: the attempts 1-3 cache is never pruned
            fh.write("migrated from " + legacy + chr(10))
rep["existed"] = os.path.isdir(kd)
os.makedirs(kd, exist_ok=True)
os.utime(kd, None)
pat = re.compile(r"jax-cache-[0-9a-f]{12}")
others = [d for d in os.listdir(root) if pat.fullmatch(d) and d != os.path.basename(kd)
          and os.path.isdir(os.path.join(root, d)) and not os.path.islink(os.path.join(root, d))]
others.sort(key=lambda d: os.path.getmtime(os.path.join(root, d)), reverse=True)
pinned = [d for d in others if os.path.isfile(os.path.join(root, d + ".PINNED"))]
others = [d for d in others if d not in pinned]
def live_sessions():
    import subprocess
    try:
        p = subprocess.run(["tmux", "ls", "-F", "#S"], capture_output=True, text=True, timeout=10)
    except Exception:
        return []
    return [x for x in p.stdout.split() if x.startswith("ergo-")] if p.returncode == 0 else []
# review:1 MED 3: no pruning without the accel-busy preflight (skip_preflight) or while one of our runs may use a key
live = live_sessions()
rep["pinned"] = pinned
if a.no_prune or live:
    rep["prune_skipped"] = "skip_preflight" if a.no_prune else "live ergo-* tmux session(s): " + ",".join(live)
else:
    for d in others[a.keep - 1:]:
        shutil.rmtree(os.path.join(root, d), ignore_errors=True)
        rep["pruned"].append(d)
files = size = 0
for dp, _, fs in os.walk(kd):
    for f in fs:
        try:
            size += os.path.getsize(os.path.join(dp, f)); files += 1
        except OSError:
            pass
try:
    with open("/proc/sys/kernel/random/boot_id") as fh:
        boot = fh.read().strip()
except OSError:
    boot = None
rep.update(files=files, bytes=size, boot_id=boot, legacy_present=os.path.isdir(legacy),
           kept=[os.path.basename(kd)] + pinned + [d for d in others if d not in rep["pruned"]])
print("ERGO_JSON " + json.dumps(rep))
'''


def cache_prepare_command(run: dict, *, keep: int = CACHE_KEEP, prune: bool = True) -> str:
    root = run["paths"]["root"]
    if not (root == CACHE_ROOT_PREFIX or root.startswith(CACHE_ROOT_PREFIX + "/")):
        raise LaunchError(f"cache-prepare refuses a root outside {CACHE_ROOT_PREFIX}: {root!r}")
    cc = run.get("compile_cache") or {}
    if not cc.get("key"):
        raise LaunchError("compile cache key not resolved")
    return (f"python3 - --op cache-prepare --root {_q(root)} --key {_q(cc['key'])} "
            f"--migrate {1 if cc.get('migrate_legacy') else 0} --keep {int(keep)} --no-prune {0 if prune else 1}")


def prepare_compile_cache(hosts, run, *, runner=None, keep: int = CACHE_KEEP, prune: bool = True) -> dict:
    """Run cache-prepare on every host; {rank: report}. Fails closed (no report or not ok -> LaunchError).
    prune=False (skip_preflight: no accel-busy guard ran) keeps every key dir (review:1 MED 3)."""
    res = run_all(hosts, lambda h: cache_prepare_command(run, keep=keep, prune=prune),
                  input_for=lambda h: CACHE_PREP_SRC.encode("utf-8"), runner=runner, timeout=300)
    reps, bad = {}, {}
    for r in res:
        rep = parse_json_report(r.stdout)
        reps[r.host.rank] = rep
        if not r.ok or not rep or not rep.get("ok"):
            bad[r.host.rank] = rep or f"rc={r.returncode} {r.stderr.strip()[-200:]}"
    if bad:
        raise LaunchError(f"compile cache prepare failed: {bad}")
    return reps


def worker_env(run: dict, rank: int) -> dict[str, str]:
    p = run["paths"]
    root = p["root"]
    env = {
        "JAX_PLATFORMS": "tpu",
        "TMPDIR": f"{root}/tmp",
        "JAX_COMPILATION_CACHE_DIR": _PENDING if p.get("compile_cache") is None else p["compile_cache"],
        "TPU_LOG_DIR": f"{root}/tpu_logs",
        "PYTHONPATH": p["src"],
        "PYTHONUNBUFFERED": "1",
        "ERGO_RUN_ID": run["run_id"],
        "ERGO_PROCESS_ID": str(rank),
        "ERGO_NUM_PROCESSES": str(run["num_processes"]),
        "ERGO_COORDINATOR": run["coordinator"],
        "ERGO_COMMIT": run["commit"],
        "ERGO_ARTIFACTS_UPLOAD": "wrapper",      # the tmux wrapper uploads the run dir after the worker exits
        "LANG": "C.UTF-8",
    }
    rt = run.get("runtime") or {}
    if rt.get("xla_flags"):
        env["XLA_FLAGS"] = " ".join(rt["xla_flags"])
    if rt.get("libtpu_init_args"):
        env["LIBTPU_INIT_ARGS"] = " ".join(rt["libtpu_init_args"])
    return env


def _q(s: str) -> str:
    return shlex.quote(s)


def write_run_command(run: dict, *, fresh: bool = False) -> str:
    """`fresh`: the first write of a launch refuses (exit 5) when <run_dir>/run.json already exists, so a reused run
    id never mixes two runs' receipts/logs in one dir. The rewrite with the resolved compile cache is not fresh."""
    d = run["paths"]["run_dir"]
    guard = (f"if test -e {_q(d)}/run.json; then echo 'REFUSE: run dir {d} already has a run.json (reused run id)'; "
             f"exit 5; fi; ") if fresh else ""
    return f"set -eu; umask 077; {guard}mkdir -p {_q(d)} {_q(run['paths']['root'])}/tmp " \
           f"{_q(run['paths']['root'])}/tpu_logs; " \
           f"cat > {_q(d)}/run.json.tmp && mv {_q(d)}/run.json.tmp {_q(d)}/run.json && echo RUN_WRITTEN"


def _pause_check(run: dict, rank: int) -> str | None:
    pf = run.get("preflight") or {}
    f = pf.get("pause_file")
    return f if f and rank in (pf.get("pause_workers") or ()) else None


def _remote_path(path: str) -> str:
    """Shell word for a remote path; a leading ~/ becomes "$HOME"/... (expanded by the remote shell)."""
    if path.startswith("~/"):
        return '"$HOME"/' + _q(path[2:])
    return _q(path)


def preflight_command(run: dict, rank: int, *, need_shm_gb: float = 0.0, check_coordinator: bool = False) -> str:
    p = run["paths"]
    args = ["--op", "preflight", "--venv", p["venv"], "--src", p["src"], "--rev", run["commit"],
            "--expect-worker", str(rank), "--coordinator", run["coordinator"]]
    if need_shm_gb:
        args += ["--need-shm-gb", str(need_shm_gb)]
    planned = (run.get("model") or {}).get("shm_planned_gb")   # shm still to be written (default: need)
    if planned is not None:
        args += ["--planned-shm-gb", str(planned)]
    shm_cache = (run.get("model") or {}).get("shm_cache")
    if shm_cache:
        args += ["--shm-cache-dir", shm_cache]    # bytes already cached are not planned writes (review:1 LOW 7)
    env = worker_env(run, rank)                   # PF-OPS: the worker's own dirs must be under our root
    args += ["--tmpdir", env["TMPDIR"], "--tpu-log-dir", env["TPU_LOG_DIR"]]   # checked against /dev/shm/ergo
    tdir = (run.get("model") or {}).get("tokenizer_dir")
    if rank == 0 and tdir:                        # only rank 0 loads the tokenizer
        args += ["--need-file", f"{tdir}/tokenizer.json"]
    stop = _pause_check(run, rank)
    if stop:
        args += ["--pause-file", stop]            # expanded on the host (os.path.expanduser)
    if check_coordinator:
        args.append("--check-coordinator")
    if (run.get("preflight") or {}).get("allow_oracle"):
        args.append("--allow-oracle")
    return "python3 - " + " ".join(_q(a) for a in args)


def start_command(run: dict, rank: int) -> str:
    p = run["paths"]
    if p.get("compile_cache") is None:
        raise LaunchError("compile cache dir not resolved (start() resolves it from the preflight versions)")
    rid = run["run_id"]
    sess = f"ergo-{rid}"
    log = f"{p['run_dir']}/rank{rank}.log"
    env = worker_env(run, rank)
    keep = " ".join(f'{k}="${{{k}:-}}"' for k in PASS_ENV)
    kv = " ".join(f"{k}={_q(v)}" for k, v in env.items())
    py = f"env -i {keep} {kv} {_q(p['venv'])}/bin/python -u -m ergo_tpu.runtime.worker --run {_q(p['run_dir'])}/run.json"
    inner = (f"cd {_q(p['src'])} || exit 9; trap true HUP TERM INT; "
             f"{py} >> {_q(log)} 2>&1; rc=$?; "
             f"{py} --upload-only >> {_q(log)} 2>&1; exit $rc")
    stop = _pause_check(run, rank)
    stop_check = (f"test -e {_remote_path(stop)} || {{ echo 'REFUSE: other-tenant TPU jobs not paused "
                  f"({stop} missing)'; exit 7; }}; ") if stop else ""
    return (
        "set -eu; "
        "ls /dev/accel* >/dev/null 2>&1 || { echo 'REFUSE: no /dev/accel* devices'; exit 4; }; "
        "sudo -n fuser -V >/dev/null 2>&1 || { echo 'REFUSE: sudo -n fuser unavailable: cannot check /dev/accel* "
        "holders'; exit 6; }; "
        "if sudo -n fuser /dev/accel* 2>/dev/null | grep -q '[0-9]'; then "
        "echo 'REFUSE: /dev/accel* busy'; exit 4; fi; "
        + stop_check +
        f"if tmux has-session -t {_q(sess)} 2>/dev/null; then echo 'REFUSE: session {sess} exists'; exit 3; fi; "
        f"test -f {_q(p['src'])}/REV && test \"$(cat {_q(p['src'])}/REV)\" = {_q(run['commit'])} "
        f"|| {{ echo 'REFUSE: staged source mismatch'; exit 5; }}; "
        f"tmux new-session -d -s {_q(sess)} {_q(inner)}; echo STARTED {rank}"
    )


def status_command(run_id: str) -> str:
    return f"python3 - --op status --run-id {_q(run_id)}"


def stop_command(run_id: str, *, grace_s: float | None = None, wait_exit_s: float | None = None) -> str:
    cmd = f"python3 - --op stop --run-id {_q(run_id)}"
    if grace_s is not None:
        cmd += f" --grace-s {float(grace_s):g}"
    if wait_exit_s is not None:
        cmd += f" --wait-exit-s {float(wait_exit_s):g}"
    return cmd


def logs_command(run_id: str, rank: int, tail: int = 50, root: str = ROOT) -> str:
    return f"tail -n {int(tail)} {_q(f'{root}/runs/{run_id}/rank{rank}.log')}"


def preflight_source() -> bytes:
    return (Path(__file__).parent / "remote" / "preflight.py").read_bytes()


def parse_json_report(stdout: str) -> dict | None:
    for line in reversed(stdout.splitlines()):
        if line.startswith("ERGO_JSON "):
            return json.loads(line[len("ERGO_JSON "):])
    return None


def plan(hosts: list[Host], run: dict) -> list[dict]:
    """The full per-host plan (stage, preflight, env, start command) as data; used by --dry-run and tests."""
    shown = run
    if run["paths"].get("compile_cache") is None:          # dry run before preflight: show the pending key
        shown = json.loads(json.dumps(run))
        shown["paths"]["compile_cache"] = f"{run['paths']['root']}/{LEGACY_CACHE}-{_PENDING}"
    cc = run.get("compile_cache") or {}
    out = []
    for h in hosts:
        if cc.get("dump_hlo"):
            prep = "(compile cache off: --dump-hlo)"
        elif cc.get("key"):
            prep = shlex.join(remote_command(h, cache_prepare_command(run)))
        else:
            prep = f"python3 - --op cache-prepare --root {run['paths']['root']} --key {_PENDING} (after preflight)"
        out.append({
            "rank": h.rank, "host": h.target,
            "stage": "ergo stage (git archive | ssh ... stage command), see launcher/stage.py",
            "write_run": remote_command(h, write_run_command(run, fresh=True)),
            "preflight": remote_command(h, preflight_command(run, h.rank)),
            "cache_prepare": prep,
            "env": worker_env(shown, h.rank),
            "start": remote_command(h, start_command(shown, h.rank)),
        })
    return out


def preflight(hosts, run, *, runner=None, need_shm_gb: float = 0.0, now=time.time) -> dict:
    t0 = now()
    res = run_all(hosts, lambda h: preflight_command(run, h.rank, need_shm_gb=need_shm_gb),
                  input_for=lambda h: preflight_source(), runner=runner, timeout=180)
    t1 = now()
    max_skew = float((run.get("preflight") or {}).get("max_clock_skew_s", MAX_CLOCK_SKEW_S))
    reports = {}
    problems = {}
    for r in res:
        rep = parse_json_report(r.stdout)
        if rep is None:
            rep = {"ok": False, "problems": [f"no report (rc={r.returncode}): {r.stderr.strip()[-300:]}"]}
        if isinstance(rep.get("time"), (int, float)):
            # host clock vs the controller: the report was made inside [t0, t1]
            lo, hi = rep["time"] - t1, rep["time"] - t0
            skew = 0.0 if lo <= 0 <= hi else (lo if lo > 0 else hi)
            rep["clock_skew_s"] = round(skew, 3)
            if abs(skew) > max_skew:
                rep["ok"] = False
                rep.setdefault("problems", []).append(f"clock skew {skew:+.1f} s vs the controller > {max_skew} s")
        reports[r.host.rank] = rep
        if not rep.get("ok"):
            problems[r.host.rank] = rep.get("problems")
    versions = {json.dumps({k: (rep.get("venv") or {}).get(k) for k in ("python", "jax", "jaxlib", "libtpu")})
                for rep in reports.values() if rep.get("venv")}
    if len(versions) > 1:
        problems["all"] = [f"hosts disagree on versions: {sorted(versions)}"]
    return {"ok": not problems, "problems": problems, "reports": reports}


def start(hosts, run, *, dry_run: bool = False, runner=None, out=print, skip_preflight: bool = False) -> dict:
    """Write run.json, preflight (all must pass, incl. empty /dev/accel*), then start the tmux session per host."""
    if len(hosts) != run["num_processes"]:
        raise LaunchError(f"{len(hosts)} hosts but num_processes={run['num_processes']}")
    if dry_run:
        for step in plan(hosts, run):
            out(f"== rank {step['rank']} ({step['host']})")
            out(f"  stage     : {step['stage']}")
            out(f"  write_run : {shlex.join(step['write_run'])}  < run.json")
            out(f"  preflight : {shlex.join(step['preflight'])}  < ergo_tpu/launcher/remote/preflight.py")
            out(f"  cache     : {step['cache_prepare']}")
            out(f"  env       : {' '.join(f'{k}={v}' for k, v in step['env'].items())}")
            out(f"  start     : {shlex.join(step['start'])}")
        out("run.json:\n" + json.dumps(run, indent=1))
        return {"dry_run": True, "plan": plan(hosts, run)}
    blob = json.dumps(run, indent=1).encode("utf-8")
    res = run_all(hosts, lambda h: write_run_command(run, fresh=True), input_for=lambda h: blob, runner=runner,
                  timeout=60)
    bad = [r.host.rank for r in res if not r.ok or "RUN_WRITTEN" not in r.stdout]
    if bad:
        why = "; ".join(sorted({ln for r in res for ln in (r.stdout or "").splitlines() if ln.startswith("REFUSE")}))
        raise LaunchError(f"writing run.json failed on ranks {bad}" + (f": {why}" if why else ""))
    pf = None
    if not skip_preflight:
        need = float((run.get("model") or {}).get("shm_cache_need_gb") or 0.0)
        pf = preflight(hosts, run, runner=runner, need_shm_gb=need)
        if not pf["ok"]:
            write_preflight_reports(hosts, run, pf, runner=runner, out=out)
            raise LaunchError(f"preflight failed: {pf['problems']}")
    cc = run.setdefault("compile_cache", {})
    if not cc.get("dump_hlo"):
        if pf is not None:
            versions = cache_versions_from_reports(pf["reports"])
            if cc.get("key") and cc.get("inputs") and any(cc["inputs"].get(k) != v for k, v in versions.items()):
                raise LaunchError(f"cache_versions {cc['inputs']} disagree with preflight {versions}")
            resolve_compile_cache(run, versions)
        elif not cc.get("key"):
            raise LaunchError("skip_preflight needs make_run(cache_versions=...) to key the compile cache")
        reps = prepare_compile_cache(hosts, run, runner=runner, prune=not skip_preflight)
        for rank, rep in reps.items():
            out(f"[rank {rank}] compile cache {rep.get('key_dir')}: existed={rep.get('existed')} "
                f"files={rep.get('files')} migrated={rep.get('migrated')} pruned={rep.get('pruned')}")
            if pf is not None:
                pf["reports"].setdefault(rank, {})["compile_cache"] = rep
    if pf is not None:
        write_preflight_reports(hosts, run, pf, runner=runner, out=out)
    blob = json.dumps(run, indent=1).encode("utf-8")              # run.json with the resolved cache dir
    res = run_all(hosts, lambda h: write_run_command(run), input_for=lambda h: blob, runner=runner, timeout=60)
    bad = [r.host.rank for r in res if not r.ok or "RUN_WRITTEN" not in r.stdout]
    if bad:
        raise LaunchError(f"rewriting run.json (resolved compile cache) failed on ranks {bad}")
    res = run_all(hosts, lambda h: start_command(run, h.rank), runner=runner, timeout=60)
    for r in res:
        out(f"[rank {r.host.rank}] rc={r.returncode} {r.stdout.strip()[-200:]} {r.stderr.strip()[-200:]}")
    bad = [r.host.rank for r in res if not r.ok]
    if bad:
        raise LaunchError(f"start failed on ranks {bad} (others may be running: `ergo stop --run-id "
                          f"{run['run_id']}`)")
    return {"run_id": run["run_id"], "started": [r.host.rank for r in res],
            "compile_cache": run["paths"]["compile_cache"],
            "preflight": None if pf is None else {"ok": pf["ok"], "problems": pf["problems"]}}


def write_preflight_reports(hosts, run, pf: dict, *, runner=None, out=print) -> None:
    """<run_dir>/preflight.rank<N>.json on every host (the worker puts it into its run receipt). Best effort."""
    d = run["paths"]["run_dir"]

    def cmd(h):
        f = f"{d}/preflight.rank{h.rank}.json"
        return f"set -eu; umask 077; mkdir -p {_q(d)}; cat > {_q(f)}.tmp && mv {_q(f)}.tmp {_q(f)} && echo PF_WRITTEN"

    blobs = {h.rank: json.dumps({"preflight": pf["reports"].get(h.rank), "all_ok": pf["ok"],
                                 "problems": pf["problems"]}, indent=1, default=str).encode("utf-8") for h in hosts}
    res = run_all(hosts, cmd, input_for=lambda h: blobs[h.rank], runner=runner, timeout=60)
    bad = [r.host.rank for r in res if not r.ok]
    if bad:
        out(f"warning: could not write preflight reports on ranks {bad}")


def stop(hosts, run_id: str, *, runner=None, leader_grace_s: float = LEADER_STOP_GRACE_S,
         follower_wait_s: float = FOLLOWER_EXIT_WAIT_S) -> dict:
    """DESIGN §8 order (review fix: all 8 hosts used to be signalled at once, so every follower died mid-collective
    and rank 0 hung in its decode until SIGKILL, with no final receipt anywhere): rank 0 first (SIGTERM -> its
    handler stops the engine, which publishes `shutdown` to the followers; SIGKILL after `leader_grace_s`), then the
    followers in parallel, each first waiting up to `follower_wait_s` for its worker to exit on that shutdown before
    SIGTERM (+20 s grace, SIGKILL)."""
    lead = [h for h in hosts if h.rank == 0]
    rest = [h for h in hosts if h.rank != 0]
    res = []
    if lead:
        res += run_all(lead, lambda h: stop_command(run_id, grace_s=leader_grace_s),
                       input_for=lambda h: preflight_source(), runner=runner, timeout=leader_grace_s + 120)
    if rest:
        res += run_all(rest, lambda h: stop_command(run_id, wait_exit_s=follower_wait_s if lead else None),
                       input_for=lambda h: preflight_source(), runner=runner, timeout=follower_wait_s + 120)
    return {r.host.rank: parse_json_report(r.stdout) or {"rc": r.returncode, "stderr": r.stderr[-300:]} for r in res}


def status(hosts, run_id: str, *, runner=None) -> dict:
    res = run_all(hosts, lambda h: status_command(run_id), input_for=lambda h: preflight_source(), runner=runner,
                  timeout=60)
    return {r.host.rank: parse_json_report(r.stdout) or {"rc": r.returncode, "stderr": r.stderr[-300:]} for r in res}


def logs(hosts, run_id: str, *, rank: int, tail: int = 50, runner=None) -> str:
    h = [x for x in hosts if x.rank == rank]
    if not h:
        raise LaunchError(f"no host with rank {rank}")
    r = run_all(h, lambda _: logs_command(run_id, rank, tail), runner=runner, timeout=60)[0]
    return r.stdout if r.ok else f"(rc={r.returncode}) {r.stderr}"


def bootstrap_venv_commands(*, venv: str = f"{ROOT}/venv", python: str = "3.12.15", jax_version: str = "0.11.2",
                            bucket_prefix: str = "gs://YOUR_BUCKET/ergo/env") -> dict[str, list[str]]:
    """Shell steps (u5 §8): build on w0 with uv's CPython, tar to GCS, restore on all hosts. Rendered, not run."""
    build = [
        f"set -eu; mkdir -p {ROOT}/tmp; export TMPDIR={ROOT}/tmp UV_CACHE_DIR={ROOT}/tmp/uv-cache",
        f"~/.local/bin/uv venv --python {python} {venv}",
        f"~/.local/bin/uv pip install -p {venv}/bin/python 'jax[tpu]=={jax_version}' numpy ml_dtypes safetensors "
        "tokenizers jinja2 fastapi uvicorn pydantic google-cloud-storage zstandard",
        f"H=$({venv}/bin/python -m pip freeze | sha256sum | cut -c1-12); "
        f"tar -C {ROOT} -cf - venv | zstd -T8 -q -o {ROOT}/tmp/venv-$H.tar.zst; "
        f"gcloud storage cp {ROOT}/tmp/venv-$H.tar.zst {bucket_prefix}/venv-$H.tar.zst; echo VENV_HASH=$H",
    ]
    restore = [
        f"set -eu; mkdir -p {ROOT}/tmp; test -d {venv} && echo 'venv exists' && exit 0; "
        f"gcloud storage cp {bucket_prefix}/venv-$H.tar.zst {ROOT}/tmp/ && "
        f"zstd -dc {ROOT}/tmp/venv-$H.tar.zst | tar -C {ROOT} -xf - && rm -f {ROOT}/tmp/venv-$H.tar.zst",
    ]
    return {"build_on_rank0": build, "restore_on_all": restore}
