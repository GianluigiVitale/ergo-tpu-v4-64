"""L2 layer parity (DESIGN §9.2 L2, PLAN B2, docs/GATES.md §4): B's per-layer residual taps (layers 0, 1, 3 by
default; partial load `--layers 4`) vs the stream oracle (mode "engine", fp32 on dequantized MXFP4). Gated on the
error each layer ADDS (GATES v2, audit A6: own_rel_err = the oracle layer run on the ENGINE's input tap, <= dense / MoE
bar; `gate.l2_metric: "rc"` = the identity-corrected added_rel_err_rc); the v1 added_rel_err, residual / branch rel
err, growth, layer kind, router top-8 + margins (route_taps) and the shared-expert RMS vote are report-only. Orientation: the runtime layout passes and every
other loaded layout is >= 10x worse (layouts default: both when <= 8 layers, else the runtime one).
run.json `gate`: layers, layouts, layer_prompts | layer_prompt_len, tap_validity, oracle_cache, l2_metric.

Needs the model: `ergo launch --mode gate:layer_parity` (every rank runs the device programs; rank 0 runs the oracle and
publishes the verdict; result JSON in the run dir). Owner: group F.

Replay (CPU, no model): re-judge a saved result under the current contract, e.g. the L2 run r20261202-231137:
    python scripts/tpu/layer_parity.py --replay results/.../gate-layer_parity.rank0.json [--runtime-layout in_out]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = True


def run_gate(ctx: dict) -> dict:
    from ergo_tpu.runtime import gates
    return gates.layer_parity(ctx)


def startup_programs(cfg, spec: dict) -> list[list]:
    """Production programs this gate runs with `spec` (AOT-compiled by the worker before READY; PLAN B5)."""
    from ergo_tpu.runtime import gates
    return gates.gate_programs(cfg, spec, "layer_parity")


def replay(saved: dict, *, runtime_layout: str = "in_out", num_dense: int = 1, global_every: int = 4,
           contract_path: str | None = None, metric: str | None = None) -> dict:
    """The B2 verdict (gates.layer_verdict) recomputed from a saved layer_parity result. metric: the saved result's
    `gate_metric` (GATES v2: own_rel_err / added_rel_err_rc), else the v1 `added_rel_err` -> then `legacy` is True:
    a v1 file cannot be judged under v2 (own_rel_err needs the taps), the replay only shows the v1 numbers against
    the bars. Layer kinds from the Ergo layout: layers < num_dense dense, the rest MoE; (i + 1) % global_every == 0
    global-NoPE."""
    from ergo_tpu.runtime import gates
    vals = gates.contract_info(path=contract_path)["values"]
    per = {lay: {int(i): r for i, r in layers.items()} for lay, layers in (saved.get("layouts") or {}).items()}
    if not per:
        raise ValueError("saved result has no 'layouts'")
    metric = metric or saved.get("gate_metric") or "added_rel_err"
    missing = [(lay, i) for lay, layers in per.items() for i, r in layers.items() if r.get(metric) is None]
    if missing:
        raise ValueError(f"saved result lacks {metric} for {missing}")
    model = type("M", (), {"is_moe": staticmethod(lambda i: i >= num_dense),
                           "is_local": staticmethod(lambda i: (i + 1) % global_every != 0)})
    kinds = {i: gates.layer_kind(model, i) for layers in per.values() for i in layers}
    v = gates.layer_verdict(per, runtime_layout, kinds, vals, metric=metric)
    v["legacy"] = metric == "added_rel_err"
    v["per_layout_ok"] = {lay: all(x["ok"] for x in layers.values()) for lay, layers in v["layouts"].items()}
    return v


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    ap = argparse.ArgumentParser(
        description="layer_parity: replay a saved result (the gate itself needs `ergo launch`)")
    ap.add_argument("--replay", type=Path, help="saved gate-layer_parity.rank0.json")
    ap.add_argument("--runtime-layout", default="in_out")
    ap.add_argument("--num-dense", type=int, default=1)
    ap.add_argument("--global-every", type=int, default=4)
    a = ap.parse_args(argv)
    if a.replay is None:
        print("layer_parity needs the loaded model: run it with `ergo launch --mode gate:layer_parity` "
              "(see the module docstring for run.json 'gate' options)", file=sys.stderr)
        return 2
    v = replay(json.loads(a.replay.read_text(encoding="utf-8")), runtime_layout=a.runtime_layout,
               num_dense=a.num_dense, global_every=a.global_every)
    print(json.dumps({"ok": v["ok"], "metric": v["metric"], "legacy": v["legacy"], "per_layout_ok": v["per_layout_ok"],
                      "max_gate_err": v["max_gate_err"],
                      "orientation_ratio": v["orientation_ratio"], "fail_reasons": v["fail_reasons"]}, indent=1))
    return 0 if v["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
