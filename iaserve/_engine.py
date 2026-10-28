"""Locate and import dependency-light modules from the vendored engine without importing sglang.

``engine/kvflow/python/sglang/srt/speculative/sibling_*.py`` are written to depend on nothing
but ``torch`` (or nothing at all), so analysis code can share one implementation with the
scheduler process. Importing them through the ``sglang`` package would pull in CUDA-only
dependencies, so we load them by file path instead.

Set ``IASERVE_ENGINE_ROOT`` to point at a different checkout of the engine.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_ROOT = Path(os.environ.get("IASERVE_ENGINE_ROOT", REPO_ROOT / "engine" / "kvflow"))
SPECULATIVE_DIR = ENGINE_ROOT / "python" / "sglang" / "srt" / "speculative"


def load_engine_module(name: str) -> ModuleType:
    """Import ``speculative/<name>.py`` from the engine tree as ``iaserve._engine_<name>``."""
    modname = f"iaserve._engine_{name}"
    if modname in sys.modules:
        return sys.modules[modname]
    path = SPECULATIVE_DIR / f"{name}.py"
    if not path.exists():
        raise FileNotFoundError(
            f"engine module {path} not found; is the engine vendored under {ENGINE_ROOT}? "
            "(set IASERVE_ENGINE_ROOT to override)"
        )
    spec = importlib.util.spec_from_file_location(modname, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[modname] = module
    spec.loader.exec_module(module)
    return module
