"""One clear failure when the venv drifted from ``uv.lock``.

A broken heavy dependency (for example pyarrow built for NumPy 2 next to numpy 1.26) raises
``ImportError``, which ``pytest.importorskip`` does not treat as "missing". This module imports
each *installed* heavy dependency and reports every broken one in a single message. Absent
packages are fine (optional extras); only importable-but-broken ones fail.

Never repair the venv with ``uv run`` (it re-syncs to the lock and can remove packages).
"""

from __future__ import annotations

import importlib
import importlib.util

import pytest

SYNC_CMD = "UV_PROJECT_ENVIRONMENT=.venv uv sync --frozen --extra dev --extra test --extra data"
HEAVY = ("numpy", "scipy", "pyarrow", "duckdb", "torch", "cv2", "pycolmap", "vggt", "transformers")


def _broken() -> list[str]:
    bad: list[str] = []
    for name in HEAVY:
        if importlib.util.find_spec(name) is None:
            continue
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - any import-time failure means a broken env
            bad.append(
                f"{name}: {type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
            )
    return bad


def test_installed_heavy_dependencies_import() -> None:
    bad = _broken()
    if bad:
        pytest.fail(
            "env out of sync with uv.lock, run `"
            + SYNC_CMD
            + "` (not `uv run`):\n  "
            + "\n  ".join(bad),
            pytrace=False,
        )


def test_numpy_major_matches_lock() -> None:
    import numpy

    assert int(numpy.__version__.split(".")[0]) >= 2, (
        f"numpy {numpy.__version__} installed but pyproject requires numpy>=2: "
        f"env out of sync with uv.lock, run `{SYNC_CMD}`"
    )
