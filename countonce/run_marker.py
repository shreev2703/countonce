"""``.running`` marker for detached long runs.

A benchmark that writes into a guarded directory (``results/``) for hours drops a ``.running``
file holding its pid in that directory. ``tests/conftest.py`` skips subtrees whose marker names a
live process, so the suite stays green while a GPU run is in flight.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

MARKER = ".running"


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def marker_pid(directory: Path) -> int | None:
    """The pid in ``directory/.running``, or None when absent or unreadable."""
    try:
        return int((directory / MARKER).read_text().strip())
    except (OSError, ValueError):
        return None


@contextmanager
def running_marker(directory: Path) -> Iterator[None]:
    """Write ``{pid}`` to ``directory/.running`` for the duration of the block."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / MARKER
    path.write_text(f"{os.getpid()}\n")
    try:
        yield
    finally:
        path.unlink(missing_ok=True)
