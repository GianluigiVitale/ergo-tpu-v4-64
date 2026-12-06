"""DESIGN §1 import rules: config, numerics, launcher, serving, runtime/engine_api (and the CLI) import no JAX."""
from __future__ import annotations

import subprocess
import sys

import pytest

NO_JAX = ["ergo_tpu.config", "ergo_tpu.numerics", "ergo_tpu.runtime.engine_api", "ergo_tpu.cli",
          "ergo_tpu.launcher.hosts", "ergo_tpu.launcher.stage", "ergo_tpu.launcher.launch",
          "ergo_tpu.launcher.remote.preflight", "ergo_tpu.runtime.observe", "ergo_tpu.runtime.hlo_checks",
          "ergo_tpu.serving.tokenizer", "ergo_tpu.serving.chat", "ergo_tpu.serving.parse",
          "ergo_tpu.serving.protocol", "ergo_tpu.serving.openai_server", "ergo_tpu.launcher.collect",
          "ergo_tpu.spec.draft_ref", "ergo_tpu.loader.read_procs", "ergo_tpu.loader.knobs"]


@pytest.mark.parametrize("mod", NO_JAX)
def test_module_imports_no_jax(mod):
    code = (f"import sys, importlib; importlib.import_module({mod!r}); "
            "bad = [m for m in ('jax', 'jaxlib') if m in sys.modules]; "
            "print(bad); sys.exit(1 if bad else 0)")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, (mod, p.stdout[-300:], p.stderr[-600:])


def test_nothing_but_worker_imports_serving(repo_root):
    import re
    offenders = []
    for p in (repo_root / "ergo_tpu").rglob("*.py"):
        rel = p.relative_to(repo_root).as_posix()
        if rel.startswith("ergo_tpu/serving/") or rel == "ergo_tpu/runtime/worker.py":
            continue
        if re.search(r"^\s*(from|import)\s+ergo_tpu\.serving", p.read_text(encoding="utf-8"), re.M):
            offenders.append(rel)
    assert not offenders, offenders
