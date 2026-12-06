"""Every module of the package imports (skeleton smoke test; DESIGN §1)."""
from __future__ import annotations

import importlib
import pkgutil

import ergo_tpu


def test_all_modules_import():
    names = [m.name for m in pkgutil.walk_packages(ergo_tpu.__path__, "ergo_tpu.")]
    assert len(names) > 50
    for n in names:
        if n.endswith("__main__"):
            continue
        importlib.import_module(n)
