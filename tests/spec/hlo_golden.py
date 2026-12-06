"""Production (spec disabled) program text for the HLO-identity gate (SPEC-DECODE §9 S2; DR#7, DR#22).

`production_hlo(cfg, mesh)` lowers the production prefill / decode programs of `runtime.programs.build_programs` from
abstract inputs (no device memory) and returns {name: StableHLO text} (lowered, no debug info: no source lines, so a
pure code move does not change it). `python -m tests.spec.hlo_golden --write` records the sha256 of every text for the
TINY4 config into `golden_production_hlo.json`; regenerate it ONLY in a commit whose purpose is to change the
production programs (S2b ring gather), never to make a spec commit pass.

`exact_sampler_sha256`: the same programs at sample_candidates_per_chip = 4 < V/C = 16 (EXACT_SAMPLER), where sample()
lowers its exact-path predicate (`_needs_exact`, argsort + gather) and the exact full-vocab nucleus under lax.cond.
TINY4 itself has k = V/C, so that static branch is absent from `sha256` (sampler-slots review). Recorded from the
code of 03503e0 (before runtime.sampler_one_sort); the flag-off code must keep lowering it byte-identically, so its
config pins the four glue-bundle flags OFF (GLUE_OFF) explicitly.

Glue-bundle GO (2026-12-04, glue3np-20261204-015533): runtime.{mxfp8_input_kernel, moe_row_gather, sampler_one_sort,
plan_slots_kernel} default ON. `sha256` / `extra_sha256` are the production defaults (re-recorded); `flags_off_sha256`
/ `flags_off_extra_sha256` = TINY4 with GLUE_OFF = the pre-flip `sha256` / `extra_sha256` (recorded at b4169f1:
explicit false lowers the old programs byte-identically); `exact_sampler_default_sha256` = the exact-path programs
at the production defaults. `--write` keeps an entry's recorded commit when its hashes are unchanged.

rope_roll GO (2026-12-04, rr1-20261204-074857 + rr2-20261204-080318): runtime.rope_roll default ON. `sha256` /
`extra_sha256` / `exact_sampler_default_sha256` are re-recorded at the new defaults (TINY4 has local layers: the
lane-table RoPE is in every program with attention); `rope_off_sha256` / `rope_off_extra_sha256` = TINY4 with ROPE_OFF
= the pre-flip `sha256` / `extra_sha256` (recorded at ce57c8c: explicit false lowers the bundle-default programs
byte-identically). The old-path configs (flags_off, exact_sampler) pin rope_roll False too (GLUE_OFF + ROPE_OFF), so
their b4169f1 / 03503e0 hashes are unchanged; GLUE_OFF stays the four bundle flags (= the former config.SPEC_BUNDLE_PIN).

Spec-launch pin after rr3-20261204-091250 PASSED (rope_roll in the spec path on the old-path base): the former
config.SPEC_ROPE_ROLL_PIN was removed, so a spec launch pins only GLUE_OFF and gets rope_roll at its default (ON).
Its production programs are therefore NOT the flags_off programs any more (flags_off = GLUE_OFF + ROPE_OFF stays
the pre-bundle-GO old path; ROPE_OFF stays the valid constant of the rope_off hashes): `spec_pin_sha256` /
`spec_pin_extra_sha256` = TINY4 with GLUE_OFF only (bundle off, rope_roll on) = spec_pin_config().
Pin LIFTED after hop + svo + svos PASSED (2026-12-04): a spec launch now compiles the defaults (`sha256`);
the spec_pin hashes stay as the historical constant of spec_pin_config().
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden_production_hlo.json"


def tiny4_config(**over):
    from tests.model.helpers import tiny_config, tiny_dict
    return tiny_config(tiny_dict(4), **over)


EXACT_SAMPLER = {"sample_candidates_per_chip": 4}
# the four glue-bundle flags (default ON since the 2026-12-04 GO) at their old-path value
GLUE_OFF = {"mxfp8_input_kernel": False, "moe_row_gather": False, "sampler_one_sort": False, "plan_slots_kernel": False}
# rope_roll (default ON since the 2026-12-04 rr1 + rr2 GO) at its old-path value
ROPE_OFF = {"rope_roll": False}


def flags_off_config(**over):
    """TINY4 with the glue-bundle flags and rope_roll OFF: the pre-bundle-GO production programs
    (`flags_off_sha256`)."""
    return tiny4_config(**dict(GLUE_OFF, **ROPE_OFF, **over))


def spec_pin_config(**over):
    """TINY4 with the glue-bundle flags OFF and rope_roll at its default (ON): the production programs a spec launch
    compiled under the former config.SPEC_BUNDLE_PIN (`spec_pin_sha256`; historical since the pin was lifted)."""
    return tiny4_config(**dict(GLUE_OFF, **over))


def rope_off_config(**over):
    """TINY4 with rope_roll OFF (bundle at its default ON): the pre-rope_roll-GO production programs
    (`rope_off_sha256`)."""
    return tiny4_config(**dict(ROPE_OFF, **over))


def exact_sampler_config(**over):
    """TINY4 with k < V/C, glue-bundle flags and rope_roll OFF: the flag-off programs lower sample()'s exact-path
    branch."""
    return tiny4_config(**dict(EXACT_SAMPLER, **GLUE_OFF, **ROPE_OFF, **over))


def exact_sampler_default_config(**over):
    """TINY4 with k < V/C at the production defaults (sampler_one_sort ON)."""
    return tiny4_config(**EXACT_SAMPLER, **over)


def production_hlo(cfg, mesh) -> dict[str, str]:
    from ergo_tpu.runtime import programs as pg
    from ergo_tpu.runtime.gates import abstract_program_args
    mask = np.zeros(cfg.model.vocab_size, bool)
    progs = pg.build_programs(cfg, mesh, mask, admit=False)
    out: dict[str, str] = {}
    for cp in cfg.runtime.prefill_chunks:
        w, st, inp = abstract_program_args(cfg, mesh, cp)
        out[f"prefill[{cp}]"] = progs.prefill[cp].lower(w, st, inp).as_text()
    w, st, _ = abstract_program_args(cfg, mesh, cfg.runtime.prefill_chunks[0])
    for b in cfg.runtime.decode_lane_buckets:
        out[f"decode[{b}]"] = progs.decode[b].lower(w, st, pg.abstract_decode_input(cfg, mesh, b)).as_text()
    return out


def extra_hlo(cfg, mesh) -> dict[str, str]:
    """The other two production programs with a body touched by the spec code: score[32] and check_replicas."""
    from ergo_tpu.runtime import programs as pg
    from ergo_tpu.runtime.gates import abstract_program_args
    progs = pg.build_programs(cfg, mesh, np.zeros(cfg.model.vocab_size, bool), admit=False)
    w, st, inp = abstract_program_args(cfg, mesh, 32)
    return {"score[32]": progs.score[32].lower(w, st, inp, pg._sds(mesh, (32,), np.int32)).as_text(),
            "check_replicas": progs.check_replicas.lower(w, st).as_text()}


def shas(texts: dict[str, str]) -> dict[str, str]:
    return {k: hashlib.sha256(v.encode()).hexdigest() for k, v in sorted(texts.items())}


def main(argv: list[str]) -> int:
    import jax
    from tests.model.helpers import make_mesh
    cfg = tiny4_config()
    mesh = make_mesh(cfg)
    got = shas(production_hlo(cfg, mesh))
    if "--write" in argv:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
        old = json.loads(GOLDEN.read_text(encoding="utf-8")) if GOLDEN.exists() else {}
        new = {"sha256": got, "extra_sha256": shas(extra_hlo(cfg, mesh)),
               "flags_off_sha256": shas(production_hlo(flags_off_config(), mesh)),
               "flags_off_extra_sha256": shas(extra_hlo(flags_off_config(), mesh)),
               "spec_pin_sha256": shas(production_hlo(spec_pin_config(), mesh)),
               "spec_pin_extra_sha256": shas(extra_hlo(spec_pin_config(), mesh)),
               "rope_off_sha256": shas(production_hlo(rope_off_config(), mesh)),
               "rope_off_extra_sha256": shas(extra_hlo(rope_off_config(), mesh)),
               "exact_sampler_sha256": shas(production_hlo(exact_sampler_config(), mesh)),
               "exact_sampler_default_sha256": shas(production_hlo(exact_sampler_default_config(), mesh))}
        at = {"sha256": "recorded_at_commit", "extra_sha256": "extra_recorded_at_commit",
              "flags_off_sha256": "flags_off_recorded_at_commit",
              "flags_off_extra_sha256": "flags_off_extra_recorded_at_commit",
              "spec_pin_sha256": "spec_pin_recorded_at_commit",
              "spec_pin_extra_sha256": "spec_pin_extra_recorded_at_commit",
              "rope_off_sha256": "rope_off_recorded_at_commit",
              "rope_off_extra_sha256": "rope_off_extra_recorded_at_commit",
              "exact_sampler_sha256": "exact_sampler_recorded_at_commit",
              "exact_sampler_default_sha256": "exact_sampler_default_recorded_at_commit"}
        if "flags_off_sha256" not in old and old.get("sha256") == new["flags_off_sha256"]:
            old["flags_off_sha256"] = old["sha256"]                  # first write after the GO: same text as before
            old["flags_off_recorded_at_commit"] = old.get("recorded_at_commit")
        if "flags_off_extra_sha256" not in old and old.get("extra_sha256") == new["flags_off_extra_sha256"]:
            old["flags_off_extra_sha256"] = old["extra_sha256"]
            old["flags_off_extra_recorded_at_commit"] = old.get("extra_recorded_at_commit")
        if "rope_off_sha256" not in old and old.get("sha256") == new["rope_off_sha256"]:
            old["rope_off_sha256"] = old["sha256"]                   # first write after the rope_roll GO
            old["rope_off_recorded_at_commit"] = old.get("recorded_at_commit")
        if "rope_off_extra_sha256" not in old and old.get("extra_sha256") == new["rope_off_extra_sha256"]:
            old["rope_off_extra_sha256"] = old["extra_sha256"]
            old["rope_off_extra_recorded_at_commit"] = old.get("extra_recorded_at_commit")
        out = {"config": "tests.model.helpers.tiny_config(tiny_dict(4))", "jax": jax.__version__,
               "flags_off_config": "tests.model.helpers.tiny_config(tiny_dict(4), **GLUE_OFF, **ROPE_OFF)",
               "spec_pin_config": "tests.model.helpers.tiny_config(tiny_dict(4), **GLUE_OFF)",
               "rope_off_config": "tests.model.helpers.tiny_config(tiny_dict(4), **ROPE_OFF)",
               "exact_sampler_config": "tests.model.helpers.tiny_config(tiny_dict(4), sample_candidates_per_chip=4, "
                                       "**GLUE_OFF, **ROPE_OFF)",
               "exact_sampler_default_config": "tests.model.helpers.tiny_config(tiny_dict(4), "
                                               "sample_candidates_per_chip=4)"}
        for k, v in new.items():
            out[k] = v
            out[at[k]] = old.get(at[k]) if old.get(k) == v and old.get(at[k]) else commit
        GOLDEN.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(got, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
