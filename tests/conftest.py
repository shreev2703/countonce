"""Session guard: tests must never write into the checkout's ``results/`` or ``docs/``.

Most of ``results/`` is git-ignored, so a test that overwrites a real result file leaves no
trace in ``git status``. The baseline is taken when this file is imported (before collection,
so import-time writes count too) and compared after the last test. Point every output path of
a script or CLI under test at ``tmp_path``.

Anything else writing to those directories while the suite runs trips the guard as well.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from countonce.run_marker import MARKER, marker_pid, pid_alive

_ROOT = Path(__file__).resolve().parents[1]
_GUARDED = ("results", "docs")
# Shared content-addressed caches (recon/detections) are written by any live job and carry no
# ``.running`` marker; they are not results, so the guard ignores them.
_IGNORED = ("results/cache",)


def _ignored(rel: str) -> bool:
    return any(rel == d or rel.startswith(d + "/") for d in _IGNORED)


def _snapshot(root: Path = _ROOT) -> dict[str, tuple[int, int]]:
    """``{repo-relative path: (mtime_ns, size)}`` for every file under the guarded dirs.

    One ``os.scandir`` walk that prunes the shared caches and every subtree whose ``.running``
    marker names a live pid (a detached benchmark owns everything below its marker): ``results/``
    holds 100+ GB, and the old rglob-then-filter walk took about 40 s per session.
    """
    snap: dict[str, tuple[int, int]] = {}
    base = str(root)
    stack = [str(root / top) for top in _GUARDED]
    while stack:
        d = stack.pop()
        rel_d = os.path.relpath(d, base).replace(os.sep, "/")
        if _ignored(rel_d):
            continue
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        if any(e.name == MARKER for e in entries):
            pid = marker_pid(Path(d))
            if pid is not None and pid_alive(pid):
                continue
        for e in entries:
            try:
                if e.is_dir(follow_symlinks=False):
                    stack.append(e.path)
                elif e.is_file(follow_symlinks=False):
                    st = e.stat(follow_symlinks=False)
                    snap[f"{rel_d}/{e.name}"] = (st.st_mtime_ns, st.st_size)
            except OSError:  # removed between listing and stat
                continue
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
