"""Session guard: tests must never write into the checkout's ``results/`` or ``docs/``.

Most of ``results/`` is git-ignored, so a test that overwrites a real result file leaves no
trace in ``git status``. The baseline is taken when this file is imported (before collection,
so import-time writes count too) and compared after the last test. Point every output path of
a script or CLI under test at ``tmp_path``.

Anything else writing to those directories while the suite runs trips the guard as well.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from countonce.run_marker import MARKER, marker_pid, pid_alive

_ROOT = Path(__file__).resolve().parents[1]
_GUARDED = ("results", "docs")
# Shared content-addressed caches (recon/detections) are written by any live job and carry no
# ``.running`` marker; they are not results, so the guard ignores them.
_IGNORED = ("results/cache",)


def _live_subtrees(root: Path) -> list[Path]:
    """Directories under ``root`` whose ``.running`` marker names a live pid."""
    return [
        m.parent
        for top in _GUARDED
        for m in (root / top).rglob(MARKER)
        if (pid := marker_pid(m.parent)) is not None and pid_alive(pid)
    ]


def _ignored(path: Path, root: Path) -> bool:
    rel = path.relative_to(root).as_posix()
    return any(rel == d or rel.startswith(d + "/") for d in _IGNORED)


def _snapshot(root: Path = _ROOT) -> dict[str, tuple[int, int]]:
    """``{repo-relative path: (mtime_ns, size)}`` for every file under the guarded dirs.

    Subtrees with a ``.running`` marker naming a live pid (a detached benchmark) are skipped.
    """
    snap: dict[str, tuple[int, int]] = {}
    live = _live_subtrees(root)
    for top in _GUARDED:
        for path in (root / top).rglob("*"):
            if (
                path.is_file()
                and not any(d in path.parents for d in live)
                and not _ignored(path, root)
            ):
                st = path.stat()
                snap[path.relative_to(root).as_posix()] = (st.st_mtime_ns, st.st_size)
    return snap


_BASELINE = _snapshot()


@pytest.fixture(scope="session", autouse=True)
def _guard_results_and_docs() -> Iterator[None]:
    yield
    now = _snapshot()
    leaks = [
        f"  {'appeared' if p not in _BASELINE else 'removed' if p not in now else 'changed'}: {p}"
        for p in sorted(_BASELINE.keys() | now.keys())
        if _BASELINE.get(p) != now.get(p)
    ]
    if leaks:
        pytest.fail(
            "files under results/ or docs/ changed during the test run. A test must write to "
            "tmp_path instead; if another process (e.g. a running benchmark) wrote them, "
            "leave them alone and rerun once it is idle:\n" + "\n".join(leaks),
            pytrace=False,
        )
