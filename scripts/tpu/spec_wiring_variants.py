"""G-S0 wiring, variants phase (SPEC-DECODE §8, docs/GATES.md v2.2 §9): every §8 variant (block_causal x embed_cast x
query_rows; spec_gates.VARIANTS) of spec_decode[1], the non-startup ones compiled lazily in gate mode (a failed
admission is recorded per variant, never raised), acceptance per draft position for each; the G-S0 verdict is the
best variant. Then the one-block dump (taps -> draft context -> draft block, one gate-only program) to
<run_dir>/spec_wiring_dump.npz for the off-pod fp32 reference:
  python scripts/spec_wiring_ref.py --run <run_dir> --draft-dir <local copy of gs://.../Ergo-dspark/>
Admission-prone (new programs): put it LAST in a ladder (DONT-REPEAT #40). Gate keys as spec_wiring + variants
(names), dump (true), dump_prompt (index among the wiring prompts that fit one prefill chunk).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = True


def _base():
    import importlib.util
    p = Path(__file__).with_name("spec_wiring.py")
    s = importlib.util.spec_from_file_location("_spec_wiring_base", p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def preflight(run: dict) -> None:
    _base().preflight(run)


def run_gate(ctx: dict) -> dict:
    from ergo_tpu.runtime import spec_gates
    return spec_gates.spec_wiring(ctx, phase="variants", name=Path(__file__).stem)


def startup_programs(cfg, spec: dict) -> list[list]:
    return _base().startup_programs(cfg, spec)


def main(argv: list[str] | None = None) -> int:
    print("spec_wiring_variants needs the loaded model: run it with `ergo launch --mode gate:spec_wiring_variants "
          "--spec-json ...` or as the last step of gate:ladder", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
