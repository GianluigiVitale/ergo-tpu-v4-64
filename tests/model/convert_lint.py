"""StableHLO lint for bf16 rounding points (DESIGN §2.5 / CC5): a bf16 -> f32 convert must feed only reduce_precision.

XLA may fold an f32 -> bf16 -> f32 convert pair when xla_allow_excess_precision is on (default true), which would
silently drop a reference rounding point on TPU. Model code therefore upcasts bf16 rounding points with `up()` =
rnd(f32(x)), whose reduce_precision survives the fold. This lint finds every `convert bf16 -> f32` whose result has
any use other than `stablehlo.reduce_precision`."""
from __future__ import annotations

import re

_CONV = re.compile(r"^\s*(%[\w#.:]+) = stablehlo\.convert (%[\w#.:]+) : \(tensor<[^>]*xbf16>\) -> tensor<[^>]*xf32>")


def _functions(text: str) -> list[list[str]]:
    out, cur = [], []
    for line in text.splitlines():
        if line.lstrip().startswith("func.func"):
            if cur:
                out.append(cur)
            cur = []
        cur.append(line)
    if cur:
        out.append(cur)
    return out


def bare_bf16_upcasts(text: str) -> list[str]:
    """`convert bf16 -> f32` lines whose result has a use other than reduce_precision (SSA names are per function)."""
    bad = []
    for lines in _functions(text):
        for i, line in enumerate(lines):
            m = _CONV.match(line)
            if not m:
                continue
            use = re.compile(re.escape(m.group(1)) + r"(?![\w#.:])")
            redef = re.compile(r"^\s*" + re.escape(m.group(1)) + r"(?::\d+)? = ")
            for later in lines[i + 1:]:
                if redef.match(later):            # name reused in a sibling region: stop
                    break
                if not use.search(later) or "stablehlo.reduce_precision" in later:
                    continue
                bad.append(f"{line.strip()[:160]}  <- used by: {later.strip()[:160]}")
                break
    return bad
