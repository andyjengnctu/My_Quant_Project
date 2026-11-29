"""Content identity for disposable runtime caches, never scientific artifacts."""
from __future__ import annotations

from pathlib import Path
import sys

from core.file_integrity import canonical_json_sha256, compute_observed_file_sha256


def runtime_cache_implementation_sha256(project_root: Path | None = None) -> str:
    """Bind derived values to runtime sources and their numerical parsers.

    This preserves the score-projection cache's existing broad dependency
    policy. Callers re-observe the source inventory before publishing a view.
    No FIT, Replay or scientific result identity consumes this cache key.
    """
    import numpy as np
    import pandas as pd

    root = Path(__file__).resolve().parents[1] if project_root is None else Path(project_root)
    sources = {}
    for package in sorted({"core", "filters", "services", "strategies", "config"}):
        for path in sorted((root / package).rglob("*.py")):
            sources[path.relative_to(root).as_posix()] = compute_observed_file_sha256(path)
    return canonical_json_sha256({
        "sources": sources, "python": sys.version,
        "numpy": np.__version__, "pandas": pd.__version__,
    })
