"""Track P6 (notes/prefill-m0-handover.md): the `coll_P<n>` named scopes (layers.coll_scope) on the tagged prefill
collectives P1-P6 are metadata only. TINY4 production prefill / decode with the scopes ON vs OFF (layers.COLL_SCOPES):
  - the lowered StableHLO text without debug info (what tests/spec/test_spec_hlo_identity.py hashes) is identical;
  - the CPU-compiled HLO module text is identical once every `metadata={...}` and the module's debug tables
    (FileNames / FunctionNames / FileLocations / StackFrames) are removed (no fusion / layout / schedule change), and its op_name metadata carries coll_P4 / coll_P5 / coll_P6 only with the scopes ON;
  - the lowered text WITH debug info names every scope P1..P6 (so the trace op_name can carry the class).
A mutant (no scope) must make the debug-info text lose the scope names, so the ON/OFF comparison is not vacuous."""
from __future__ import annotations

import re

import jax
import numpy as np
import pytest

from ergo_tpu.model import layers
from tests.model.helpers import make_mesh
from tests.spec.hlo_golden import tiny4_config

_MD = re.compile(r",?\s*metadata=\{[^{}]*\}")
# the compiled module's debug tables (source files / functions / locations / stack frames that metadata points into)
_TABLES = re.compile(r"^(?:FileNames|FunctionNames|FileLocations|StackFrames)\n|^\d+ [\"{].*\n", re.M)


def _strip(hlo: str) -> str:
    return _TABLES.sub("", _MD.sub("", hlo))
_SCOPE = re.compile(r"coll_(P\d+)")


def _programs(cfg, mesh, scopes: bool):
    from ergo_tpu.runtime import programs as pg
    from ergo_tpu.runtime.gates import abstract_program_args
    old = layers.COLL_SCOPES
    layers.COLL_SCOPES = scopes
    try:
        jax.clear_caches()                     # no reuse of a trace made under the other setting
        progs = pg.build_programs(cfg, mesh, np.zeros(cfg.model.vocab_size, bool), admit=False)
        cp = cfg.runtime.prefill_chunks[0]
        w, st, inp = abstract_program_args(cfg, mesh, cp)
        b = cfg.runtime.decode_lane_buckets[0]
        low = {"prefill": progs.prefill[cp].lower(w, st, inp),
               "decode": progs.decode[b].lower(w, st, pg.abstract_decode_input(cfg, mesh, b))}
        return {k: {"text": v.as_text(), "debug": v.as_text(debug_info=True), "hlo": v.compile().as_text()}
                for k, v in low.items()}
    finally:
        layers.COLL_SCOPES = old
        jax.clear_caches()


@pytest.fixture(scope="module")
def on_off():
    cfg = tiny4_config()
    mesh = make_mesh(cfg)
    return _programs(cfg, mesh, True), _programs(cfg, mesh, False)


def test_coll_scopes_are_metadata_only(on_off):
    on, off = on_off
    for k in ("prefill", "decode"):
        assert on[k]["text"] == off[k]["text"], f"{k}: lowered text (no debug info) changed by the scopes"
        h_on, h_off = _strip(on[k]["hlo"]), _strip(off[k]["hlo"])
        assert "metadata=" not in h_on and "metadata=" not in h_off and "column=" not in h_on
        assert h_on.count(" = ") > 500, k                          # the strip keeps the program
        assert h_on == h_off, f"{k}: compiled HLO differs beyond metadata"
        assert not _SCOPE.search(off[k]["debug"]) and not _SCOPE.search(off[k]["hlo"])
    assert on["prefill"]["hlo"] != off["prefill"]["hlo"]          # the metadata itself did change


def test_coll_scopes_name_every_tagged_prefill_collective(on_off):
    on, _ = on_off
    assert set(_SCOPE.findall(on["prefill"]["debug"])) == {"P1", "P2", "P3", "P4", "P5", "P6"}
    assert {"P4", "P5", "P6"} <= set(_SCOPE.findall(on["prefill"]["hlo"]))     # survives into op_name metadata


def test_coll_scope_helper():
    import contextlib
    assert isinstance(layers.coll_scope(None), contextlib.nullcontext)
    old = layers.COLL_SCOPES
    try:
        layers.COLL_SCOPES = False
        assert isinstance(layers.coll_scope("P6"), contextlib.nullcontext)
    finally:
        layers.COLL_SCOPES = old
    assert not isinstance(layers.coll_scope("P6"), contextlib.nullcontext)
