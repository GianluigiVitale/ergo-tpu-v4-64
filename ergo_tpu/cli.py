"""Command line interface (group F, DESIGN §8): launch, stage, stop, status, logs, collect, shm-clean, bootstrap-venv,
generate, serve, bench.

Imports no JAX at module level (the controller runs on the operator machine). `serve` and `bench --run` start the
per-host worker in-process (on a pod host, or locally on CPU for development); `generate` and `bench --url` are HTTP
clients of the OpenAI-compatible server (operators tunnel with `ssh -L 8000:127.0.0.1:8000 your-tpu-w0`).

    python -m ergo_tpu launch --dry-run                      # full per-host plan for your-tpu-w0..7
    python -m ergo_tpu launch --mesh 8x4 --mode serve        # stage HEAD, preflight, start
    python -m ergo_tpu launch --mode serve --preset serve-buckets   # decode buckets (1,5,8,16) (audit #1)
    python -m ergo_tpu status --run-id <id> ; python -m ergo_tpu logs --run-id <id> --rank 0 --tail 50
    python -m ergo_tpu generate --prompt "Hello" --max-tokens 64
    python -m ergo_tpu bench --url http://127.0.0.1:8000 --concurrency 16 --requests 32
    python -m ergo_tpu launch --mode gate:load_check --layers 8 --verify full --load-json '{"threads":64}' --dry-run
    python -m ergo_tpu collect --run-id <id> --rung L3            # -> results/<date>-L3/ (+ summary.md)
    python -m ergo_tpu shm-clean [--execute]                      # R0: old src/ + runs/ dirs (dry run by default)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


NO_WEIGHTS_MODES = frozenset({"gate:ici_bench", "gate:replica_gate", "gate:owner_row_psum"})   # audit A4: may overlap B6

def _hosts(args):
    from ergo_tpu.launcher.hosts import parse_hosts
    return parse_hosts(args.hosts)


def parse_spec_json(s: str | None) -> dict | None:
    """`--spec-json` (JSON or @file) -> run.json `spec` (SpecConfig fields, SPEC-DECODE §7); unknown keys or bad values
    exit here, on the operator machine (config.py imports no JAX)."""
    if not s:
        return None
    from ergo_tpu.config import SpecConfig
    d = _json_arg(s)
    try:
        SpecConfig.from_json(d)
    except (TypeError, ValueError) as e:
        raise SystemExit(f"--spec-json: {e}")
    return d


def _runtime_overrides(args) -> dict:
    rt: dict = {}
    if getattr(args, "runtime_json", None):
        s = args.runtime_json
        rt.update(json.loads(Path(s).read_text(encoding="utf-8") if os.path.exists(s) else s))
    if getattr(args, "mesh", None):
        a, b = args.mesh.lower().split("x")
        rt["mesh_shape"] = [int(a), int(b)]
    return rt


# Production expert placement: rs1 GO on 2026-12-04 (rsB-20261203-215727: b16 52.43 -> 50.80 ms, b1 unchanged,
# every pre-registered speed clause PASS; decode_parity + prefill_parity sealed PASS by the sharded CPU oracle;
# notes/expert-balance-handover.md go rule, notes/r1-tpu-results.md). Written into run.json `runtime` by `launch`
# when --runtime-json does not name expert_placement; `"expert_placement": null` selects the identity layout.
# The file is for the production mesh (8, 4) only, so a --mesh / mesh_shape override or load_check keeps identity.
PRODUCTION_PLACEMENT = "configs/placement/rs1.json"
_PLACEMENT_EXEMPT_MODES = ("gate:load_check",)


def _preset_runtime(args) -> dict:
    """--runtime-json / --mesh overrides merged with `--preset` (config.RUNTIME_PRESETS; audit #1 serve-buckets).
    Refused for a mode the preset is not for (gate launches keep the correctness startup set, DR#6).
    Adds PRODUCTION_PLACEMENT when expert_placement is not given (see above)."""
    from ergo_tpu.config import apply_runtime_preset
    try:
        rt = apply_runtime_preset(_runtime_overrides(args), getattr(args, "preset", None), args.mode)
    except ValueError as e:
        raise SystemExit(f"--preset: {e}") from e
    mesh = rt.get("mesh_shape")
    if ("expert_placement" not in rt and args.mode not in _PLACEMENT_EXEMPT_MODES
            and (mesh is None or list(mesh) == [8, 4])):
        rt["expert_placement"] = PRODUCTION_PLACEMENT
    return rt


# run.json `model.load` knobs accepted by `--load-json` (PLAN LD0). Mirror of ergo_tpu.loader.load.LOAD_KNOBS (the
# CLI imports no JAX code; of the loader only the JAX-free loader.knobs, for the cross-knob rules;
# tests/launcher/test_cli_load.py keeps the two equal).
LOAD_KNOBS = {"threads": int, "max_inflight_gb": float, "max_inflight_bytes": int, "prefetch_groups": int,
              "reads_only": bool, "read_procs": int, "local_checks": bool, "check_window": int, "host_threads": int}
VERIFY_LEVELS = ("none", "standard", "full")
SHM_ROOT = "/dev/shm/ergo/"          # R0: our only writable host prefix (the shm cache must live under it)
SHM_CACHE_PAYLOAD_GB = 94.0          # per-host packed cache estimate (DESIGN 7.2); need = payload + reserve


def _json_arg(s: str) -> dict:
    """JSON object from a string or `@file`."""
    v = json.loads(Path(s[1:]).read_text(encoding="utf-8") if s.startswith("@") else s)
    if not isinstance(v, dict):
        raise SystemExit(f"expected a JSON object, got {type(v).__name__}: {s[:80]}")
    return v


def parse_load_knobs(s: str | None) -> dict:
    """`--load-json` -> run.json `model.load`; unknown keys / non-positive numbers / non-bool flags exit 2 here,
    on the operator machine, not after the slice started."""
    if not s:
        return {}
    knobs = _json_arg(s)
    bad = sorted(set(knobs) - set(LOAD_KNOBS))
    if bad:
        raise SystemExit(f"--load-json: unknown key(s) {bad}; known: {sorted(LOAD_KNOBS)}")
    if "max_inflight_gb" in knobs and "max_inflight_bytes" in knobs:
        raise SystemExit("--load-json: give max_inflight_gb or max_inflight_bytes, not both")
    for k, v in knobs.items():
        if LOAD_KNOBS[k] is bool:
            if not isinstance(v, bool):
                raise SystemExit(f"--load-json: {k} must be true/false, got {v!r}")
        elif isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
            raise SystemExit(f"--load-json: {k} must be a positive number, got {v!r}")
    from ergo_tpu.loader.knobs import knob_problems      # JAX-free: the cross-knob rules of load_weights
    bad = knob_problems(knobs)
    if bad:
        raise SystemExit(f"--load-json: {'; '.join(bad)}")
    return knobs


def apply_load_args(run: dict, args) -> dict:
    """LD0 launch flags -> run.json `model` (verify / shm_cache are make_run arguments; the rest is set here)."""
    m = run["model"]
    knobs = parse_load_knobs(getattr(args, "load_json", None))
    if getattr(args, "load_json", None) is None and run.get("mode") != "gate:load_check":
        from ergo_tpu.loader.knobs import PRODUCTION_LOAD     # LD2-confirmed production load (knobs.py)
        knobs = dict(PRODUCTION_LOAD)
    if knobs.get("reads_only") and run.get("mode") != "gate:load_check":
        raise SystemExit("--load-json reads_only loads no weights: only with --mode gate:load_check")
    if knobs:
        m["load"] = knobs
    if getattr(args, "golden_manifest", None):
        m["golden_manifest"] = args.golden_manifest
    wc = {k: v for k, v in (("mode", getattr(args, "weight_checksum", None)),
                            ("golden_dir", getattr(args, "weight_golden_dir", None))) if v}
    if wc:      # serve-checksum (loader/weight_checksum.py); absent -> off (the default in every mode)
        m["weight_checksum"] = wc
    if getattr(args, "shm_cache_reserve_gb", None) is not None:
        if not m.get("shm_cache"):
            raise SystemExit("--shm-cache-reserve-gb needs --shm-cache")
        m["shm_cache_reserve_gb"] = float(args.shm_cache_reserve_gb)
    return run


CONTRACT_FILE = "docs/GATES.md"


def pin_gate_tree(run: dict, sha: str, mode: str, *, dry_run: bool = False, repo=None, out=print) -> dict:
    """B1 launcher side: run.json `contract_sha` = git blob sha of docs/GATES.md in the archived tree (the worker's
    gates.contract_info() then refuses a different file), and for --mode gate:<name> the gate module and the contract
    must be in that tree (an untracked file is not archived, even with --allow-dirty). Dry-run only warns."""
    from ergo_tpu.launcher import stage
    problems = []
    csha = stage.tree_blob_sha(sha, CONTRACT_FILE, repo=repo)
    if csha:
        run["contract_sha"] = csha
    if mode.startswith("gate:"):
        name = mode.split(":", 1)[1]
        if not stage.tree_blob_sha(sha, f"scripts/tpu/{name}.py", repo=repo):
            problems.append(f"scripts/tpu/{name}.py is not in the staged tree {sha[:12]} (untracked or uncommitted?)")
        if not csha:
            problems.append(f"{CONTRACT_FILE} is not in the staged tree {sha[:12]}: every gate would be INVALID")
    for p in problems:
        if not dry_run:
            raise SystemExit(f"launch refused: {p}")
        out(f"(dry-run) WARNING: {p}")
    return run


def _check_shm_cache(path: str | None) -> None:
    if path is None:
        return
    if not path.startswith(SHM_ROOT) or ".." in path.split("/"):
        raise SystemExit(f"--shm-cache {path!r} must be a dir under {SHM_ROOT} (R0: our dirs only)")


def cmd_launch(args) -> int:
    from ergo_tpu.launcher import launch, stage
    hosts = _hosts(args)
    if args.run:
        if args.preset:
            raise SystemExit("--preset applies to a new run.json, not to --run (edit its runtime instead)")
        run = json.loads(Path(args.run).read_text(encoding="utf-8"))
        sha = run["commit"]
    else:
        dirty_ok = args.allow_dirty or args.dry_run
        resolved = True
        try:
            sha, _ = stage.resolve_commit(args.commit, allow_dirty=dirty_ok)
        except stage.StageError as e:
            if not args.dry_run:
                raise
            print(f"(dry-run) {e}; using the commit string as-is")
            sha, resolved = args.commit, False
        if not args.no_stage and resolved:
            sha = stage.stage(hosts, args.commit, allow_dirty=dirty_ok, dry_run=args.dry_run)
        tdir = args.tokenizer_dir
        if tdir is None and not args.no_stage:
            # the tokenizer is not in the git archive (gitignored): ship it to rank 0 and pin its digest dir
            tdir = stage.stage_tokenizer(hosts, Path(args.tokenizer_src), dry_run=args.dry_run)
        bench = json.loads(args.bench_json) if args.bench_json else None
        _check_shm_cache(args.shm_cache)
        need = (None if args.shm_cache is None or args.shm_cache_reserve_gb is None
                else SHM_CACHE_PAYLOAD_GB + float(args.shm_cache_reserve_gb))
        run = launch.make_run(commit=sha, run_id=args.run_id, num_processes=len(hosts), source=args.source,
                              config=args.config, tokenizer_dir=tdir,
                              runtime=_preset_runtime(args), mode=args.mode, coordinator=args.coordinator,
                              layers=args.layers, bench=bench, verify=args.verify, shm_cache=args.shm_cache,
                              shm_cache_need_gb=need, spec=parse_spec_json(args.spec_json),
                              draft_source=args.draft_source)
        apply_load_args(run, args)
        if args.preset:
            run["runtime_preset"] = args.preset      # the worker re-checks the preset against its mode
        if resolved:
            pin_gate_tree(run, sha, args.mode, dry_run=args.dry_run)
        if args.gate_json:
            g = args.gate_json
            run["gate"] = json.loads(Path(g[1:]).read_text(encoding="utf-8") if g.startswith("@") else g)
            if args.mode == "gate:ladder":     # fail locally, not after an 8-host launch (diag1-20261203-095532)
                import importlib.util
                spec = importlib.util.spec_from_file_location(
                    "_ladder", Path(__file__).resolve().parent.parent / "scripts" / "tpu" / "ladder.py")
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                try:
                    mod.check_spec(run["gate"])
                except ValueError as e:
                    raise SystemExit(f"--gate-json: {e}")
        if args.mode == "gate:load_check":     # every sweep entry, before the launch (audit #6 review), JAX-free
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "_load_check", Path(__file__).resolve().parent.parent / "scripts" / "tpu" / "load_check.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            try:
                mod.check_sweep(run)
            except ValueError as e:
                raise SystemExit(f"--gate-json: {e}")
    if args.allow_oracle_overlap:              # audit A4: narrow, never --skip-preflight
        if run.get("mode") not in NO_WEIGHTS_MODES:
            raise SystemExit(f"--allow-oracle-overlap is only for no-weights modes {sorted(NO_WEIGHTS_MODES)}, "
                             f"not {run.get('mode')!r}")
        run.setdefault("preflight", {})["allow_oracle"] = True
    res = launch.start(hosts, run, dry_run=args.dry_run, skip_preflight=args.skip_preflight)
    if not args.dry_run:
        print(json.dumps(res))
    return 0


def cmd_stage(args) -> int:
    from ergo_tpu.launcher import stage
    sha = stage.stage(_hosts(args), args.commit, allow_dirty=args.allow_dirty, dry_run=args.dry_run)
    print(sha)
    return 0


def cmd_stop(args) -> int:
    from ergo_tpu.launcher import launch
    print(json.dumps(launch.stop(_hosts(args), args.run_id), indent=1))
    return 0


def cmd_status(args) -> int:
    from ergo_tpu.launcher import launch
    print(json.dumps(launch.status(_hosts(args), args.run_id), indent=1))
    return 0


def cmd_logs(args) -> int:
    from ergo_tpu.launcher import launch
    sys.stdout.write(launch.logs(_hosts(args), args.run_id, rank=args.rank, tail=args.tail))
    return 0


def cmd_collect(args) -> int:
    from ergo_tpu.launcher import collect
    res = collect.collect(args.run_id, args.rung, out_root=Path(args.out_root), date=args.date,
                          prefix=args.prefix, xprof=not args.no_xprof, load_reports=args.load_reports)
    print(f"collected {res['copied']} files ({len(res['missing'])} missing) -> {res['dest']}; "
          f"verdict={res['summary'].get('verdict')}; diffs={len(res['summary'].get('diffs') or [])}")
    return 0 if res["copied"] else 1


def cmd_shm_clean(args) -> int:
    from ergo_tpu.launcher import collect
    res = collect.shm_clean(_hosts(args), keep_runs=args.keep_runs, keep_src=args.keep_src, keep=args.keep,
                            execute=args.execute)
    for line in res["lines"]:
        print(line)
    return 0 if res["ok"] else 1


def cmd_bootstrap_venv(args) -> int:
    from ergo_tpu.launcher import launch
    steps = launch.bootstrap_venv_commands()
    print("# rendered only (run on the pod after review); build on rank 0, then restore on all hosts")
    for k, v in steps.items():
        print(f"## {k}")
        for line in v:
            print(line)
    return 0


# ------------------------------------------------------------------------------------------------ HTTP client
def _api_key(args) -> str | None:
    if getattr(args, "api_key", None):
        return args.api_key
    f = getattr(args, "api_key_file", None) or os.environ.get("ERGO_API_KEY_FILE")
    if f and os.path.exists(f):
        return Path(f).read_text(encoding="utf-8").strip()
    return os.environ.get("ERGO_API_KEY")


def http_post(url: str, payload: dict, *, api_key: str | None, timeout: float = 600.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST",
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": f"Bearer {api_key}"} if api_key else {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def build_generate_payload(args) -> tuple[str, dict]:
    base = args.url.rstrip("/")
    common = {"model": args.model, "max_tokens": args.max_tokens, "temperature": args.temperature,
              "top_p": args.top_p}
    if args.seed is not None:
        common["seed"] = args.seed
    if args.raw:
        return f"{base}/v1/completions", {**common, "prompt": args.prompt}
    messages = json.loads(args.messages) if args.messages else []
    if args.system:
        messages.insert(0, {"role": "system", "content": args.system})
    if args.prompt is not None:
        messages.append({"role": "user", "content": args.prompt})
    payload = {**common, "messages": messages}
    if args.no_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return f"{base}/v1/chat/completions", payload


def cmd_generate(args) -> int:
    url, payload = build_generate_payload(args)
    t0 = time.perf_counter()
    out = http_post(url, payload, api_key=_api_key(args))
    dt = time.perf_counter() - t0
    if args.json:
        print(json.dumps(out, indent=1))
        return 0
    ch = (out.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    if msg.get("reasoning_content"):
        print("[reasoning]\n" + msg["reasoning_content"] + "\n[/reasoning]")
    print(msg.get("content") if msg else ch.get("text", ""))
    if msg.get("tool_calls"):
        print("[tool_calls] " + json.dumps(msg["tool_calls"]))
    u = out.get("usage") or {}
    print(f"[finish={ch.get('finish_reason')} prompt={u.get('prompt_tokens')} completion={u.get('completion_tokens')} "
          f"wall={dt:.2f}s (M, client side)]", file=sys.stderr)
    return 0


def cmd_bench(args) -> int:
    if args.run:
        from ergo_tpu.runtime import worker
        return worker.main(["--run", args.run, "--mode", "bench"] + (["--profile", args.profile] if args.profile else []))
    from concurrent.futures import ThreadPoolExecutor
    key = _api_key(args)
    words = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau "
             "upsilon phi chi psi omega").split()
    prompt = " ".join(words[i % len(words)] for i in range(args.prompt_words))
    url = args.url.rstrip("/") + "/v1/completions"

    def one(i):
        t0 = time.perf_counter()
        r = http_post(url, {"model": args.model, "prompt": f"{i}: {prompt}", "max_tokens": args.max_tokens,
                            "temperature": args.temperature, "seed": i}, api_key=key)
        return time.perf_counter() - t0, (r.get("usage") or {}).get("completion_tokens", 0)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(args.concurrency) as ex:
        res = list(ex.map(one, range(args.requests)))
    wall = time.perf_counter() - t0
    toks = sum(n for _, n in res)
    rep = {"label": "M (client side, includes HTTP)", "requests": args.requests, "concurrency": args.concurrency,
           "max_tokens": args.max_tokens, "wall_s": round(wall, 3), "completion_tokens": toks,
           "tok_per_s_total": round(toks / wall, 3) if wall else None,
           "latency_s_mean": round(sum(t for t, _ in res) / max(len(res), 1), 3)}
    print(json.dumps(rep, indent=1))
    return 0


def cmd_serve(args) -> int:
    from ergo_tpu.runtime import worker
    return worker.main(["--run", args.run] + (["--mode", args.mode] if args.mode else [])
                       + (["--preset", args.preset] if getattr(args, "preset", None) else []))


# ------------------------------------------------------------------------------------------------ parser
def build_parser() -> argparse.ArgumentParser:
    from ergo_tpu.config import RUNTIME_PRESETS     # pure Python (no JAX)
    from ergo_tpu.launcher.hosts import DEFAULT_HOSTS
    from ergo_tpu.launcher.launch import DEFAULT_COORDINATOR, DEFAULT_SOURCE
    ap = argparse.ArgumentParser(prog="ergo-tpu", description="Amazon Ergo on TPU v4-64 (JAX + Pallas)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def hosts_arg(p):
        p.add_argument("--hosts", default=os.environ.get("ERGO_HOSTS", DEFAULT_HOSTS),
                       help="ssh:alias0,...  |  ssh:your-tpu-w{0..7}  |  gcloud:<tpu>:<zone>")

    p = sub.add_parser("launch", help="stage + preflight + start the workers")
    hosts_arg(p)
    p.add_argument("--run", default=None, help="use an existing run.json")
    p.add_argument("--run-id", default=None)
    p.add_argument("--commit", default="HEAD")
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("--no-stage", action="store_true")
    p.add_argument("--source", default=DEFAULT_SOURCE)
    p.add_argument("--config", default=None, help="HF config.json path on the hosts (default: <source>/config.json)")
    p.add_argument("--tokenizer-dir", default=None,
                   help="tokenizer dir ON RANK 0 (default: stage --tokenizer-src there, <root>/tokenizer/<digest12>)")
    p.add_argument("--tokenizer-src", default=str(REPO_ROOT / "fixtures" / "tokenizer"),
                   help="local tokenizer files shipped to rank 0 when --tokenizer-dir is not given")
    p.add_argument("--runtime-json", default=None, help="RuntimeConfig overrides (JSON string or file)")
    p.add_argument("--spec-json", default=None,
                   help='run.json `spec` = SpecConfig (JSON or @file), e.g. {"enabled":true,"k":4} (SPEC-DECODE 7); '
                        'enabling spec loads the DSpark draft and sets runtime local_ring_slack 128 unless given (the former '
                        'glue-bundle pin config.SPEC_BUNDLE_PIN is lifted: spec launches get the runtime defaults)')
    p.add_argument("--draft-source", default=None,
                   help="DSpark draft checkpoint dir (default gs://YOUR_BUCKET/models/Ergo-dspark/)")
    p.add_argument("--preset", default=None, choices=sorted(RUNTIME_PRESETS),
                   help="named runtime override set for serve / bench, e.g. serve-buckets = decode_lane_buckets "
                        "(1,5,8,16) (audit #1); refused in gate modes")
    p.add_argument("--mesh", default=None, help="e.g. 8x4, 4x8, 32x1")
    p.add_argument("--layers", type=int, default=None, help="num_layers_override (bring-up)")
    p.add_argument("--mode", default="serve", help="serve | bench | gate:<name>")
    p.add_argument("--bench-json", default=None)
    p.add_argument("--gate-json", default=None,
                   help="run.json `gate` spec for --mode gate:<name> (JSON string or @file), e.g. prefill_prompts")
    p.add_argument("--coordinator", default=os.environ.get("ERGO_COORDINATOR", DEFAULT_COORDINATOR))
    p.add_argument("--verify", default="standard", choices=VERIFY_LEVELS,
                   help="load checks: none | standard | full (DR#2: full on the first load of each layout)")
    p.add_argument("--shm-cache", default=None, help=f"per-host packed-weight cache dir under {SHM_ROOT} (LD3)")
    p.add_argument("--shm-cache-reserve-gb", type=float, default=None,
                   help="free /dev/shm the cache must leave (default: the loader's 64 GB)")
    p.add_argument("--golden-manifest", default=None,
                   help="path ON THE HOSTS of the golden load manifest; `{rank}` is replaced by the rank")
    p.add_argument("--weight-checksum", default=None, choices=("off", "auto", "require", "write"),
                   help="post-load on-device weight checksum vs the per-rank golden (default: off in every mode; "
                        "auto once the TPU GO rule passes); write = baseline a missing golden (never overwrites)")
    p.add_argument("--weight-golden-dir", default=None,
                   help="golden dir ON THE HOSTS (default <paths.root>/weight_golden)")
    p.add_argument("--load-json", default=None,
                   help='run.json model.load knobs (JSON or @file): {"threads":64,"max_inflight_gb":16,'
                        '"prefetch_groups":2,"reads_only":false}; audit #6 (all off by default): read_procs N '
                        '(reader processes), local_checks, check_window (1-4), host_threads N')
    p.add_argument("--skip-preflight", action="store_true")
    p.add_argument("--allow-oracle-overlap", action="store_true",
                   help="let a no-weights gate (ici_bench, replica_gate) run while the B6 oracle runs (audit A4)")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_launch)

    p = sub.add_parser("stage", help="git archive -> /dev/shm/ergo/src/<sha12> on all hosts")
    hosts_arg(p)
    p.add_argument("--commit", default="HEAD")
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_stage)

    for name, fn, hlp in (("stop", cmd_stop, "stop our recorded worker PIDs"),
                          ("status", cmd_status, "pid alive, last log line, accel holders")):
        p = sub.add_parser(name, help=hlp)
        hosts_arg(p)
        p.add_argument("--run-id", required=True)
        p.set_defaults(fn=fn)

    p = sub.add_parser("logs", help="tail one rank's log (never the whole file)")
    hosts_arg(p)
    p.add_argument("--run-id", required=True)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--tail", type=int, default=50)
    p.set_defaults(fn=cmd_logs)

    p = sub.add_parser("collect", help="copy a run's receipts + gate JSONs from GCS to results/<date>-<rung>/")
    p.add_argument("--run-id", required=True)
    p.add_argument("--rung", required=True, help="results dir tag, e.g. L3 or LD1-sweep")
    p.add_argument("--out-root", default=str(REPO_ROOT / "results"))
    p.add_argument("--date", default=None, help="YYYY-MM-DD (default: today, UTC)")
    p.add_argument("--prefix", default=None, help="artifacts prefix (default: the launcher's ARTIFACTS_PREFIX)")
    p.add_argument("--no-xprof", action="store_true", help="skip the per-rank xprof manifests")
    p.add_argument("--load-reports", action="store_true",
                   help="gate:load_check: also copy load_report.rank<r>.<i>.json of every rank and config")
    p.set_defaults(fn=cmd_collect)

    p = sub.add_parser("shm-clean", help="R0: remove our old src/ + runs/ dirs under /dev/shm/ergo (dry run default)")
    hosts_arg(p)
    p.add_argument("--keep-runs", type=int, default=2, help="newest run dirs kept per host")
    p.add_argument("--keep-src", type=int, default=2, help="newest staged src dirs kept per host")
    p.add_argument("--keep", action="append", default=[], help="run id or src sha12 never removed (repeatable)")
    p.add_argument("--execute", action="store_true", help="really delete (default: print the plan only)")
    p.set_defaults(fn=cmd_shm_clean)

    p = sub.add_parser("bootstrap-venv", help="print the venv build/restore steps")
    p.set_defaults(fn=cmd_bootstrap_venv)

    def client_args(p):
        p.add_argument("--url", default=os.environ.get("ERGO_URL", "http://127.0.0.1:8000"))
        p.add_argument("--api-key", default=None)
        p.add_argument("--api-key-file", default=None)
        p.add_argument("--model", default="amazon-ergo")
        p.add_argument("--max-tokens", type=int, default=256)
        p.add_argument("--temperature", type=float, default=0.0)
        p.add_argument("--top-p", type=float, default=1.0)
        p.add_argument("--seed", type=int, default=None)

    p = sub.add_parser("generate", help="one request to the OpenAI-compatible server")
    client_args(p)
    p.add_argument("--prompt", default=None)
    p.add_argument("--system", default=None)
    p.add_argument("--messages", default=None, help="JSON list of chat messages")
    p.add_argument("--raw", action="store_true", help="/v1/completions with the raw prompt")
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_generate)

    p = sub.add_parser("serve", help="run the worker in-process (pod host or local CPU dev)")
    p.add_argument("--run", required=True)
    p.add_argument("--mode", default=None)
    p.add_argument("--preset", default=None, choices=sorted(RUNTIME_PRESETS),
                   help="runtime preset merged into the run.json runtime (single process; launch --preset for a pod)")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("bench", help="HTTP load test (--url) or in-process engine bench (--run)")
    client_args(p)
    p.add_argument("--run", default=None)
    p.add_argument("--profile", default=None)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--requests", type=int, default=4)
    p.add_argument("--prompt-words", type=int, default=64)
    p.set_defaults(fn=cmd_bench)
    return ap


def main(argv: list[str] | None = None) -> int:
    """Parse `argv` and dispatch to `ergo_tpu.launcher` / HTTP client commands; returns the exit code."""
    args = build_parser().parse_args(argv)
    return int(args.fn(args) or 0)
