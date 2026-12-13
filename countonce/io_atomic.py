"""Crash-safe file writes and single-writer guards for results files.

* :func:`atomic_write_text` / :func:`atomic_write_json` / :func:`atomic_write_csv`: write to a
  temporary file in the same directory, ``fsync`` it, ``os.replace`` it over the target, then
  ``fsync`` the directory. A reader sees the old file or the new one, never half of either,
  even if the process is killed mid-write (OOM, Ctrl-C, WSL shutdown).
* :func:`exclusive_writer`: an advisory ``fcntl.flock`` on ``<path>.lock`` held for the life of
  a long append-mode writer (a resumable sweep CSV). A second sweep pointed at the same CSV
  fails at once with :class:`WriterBusyError` instead of interleaving rows and re-running the
  same jobs. The kernel drops the lock when the holder dies, so it can never go stale.

POSIX only (Linux/WSL2/macOS), like every runner in this repo.
"""

from __future__ import annotations

import csv
import fcntl
import json
import os
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any


class WriterBusyError(RuntimeError):
    """Another live process holds the writer lock for this file."""


def _fsync_dir(directory: Path) -> None:
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass  # some filesystems (e.g. drvfs mounts) do not support directory fsync
    finally:
        os.close(fd)


def _target_mode(target: Path) -> int:
    """The target's permission bits, or 0o666 minus the umask for a new file. The umask is read
    from /proc (no process-wide ``os.umask`` flip, which races with other threads)."""
    try:
        return target.stat().st_mode & 0o777
    except FileNotFoundError:
        pass
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("Umask:"):
                return 0o666 & ~int(line.split()[1], 8)
    except OSError:
        pass
    return 0o644


@contextmanager
def atomic_open(
    path: str | Path, mode: str = "w", encoding: str | None = "utf-8", newline: str | None = None
) -> Iterator[IO[Any]]:
    """Yield a temp file next to ``path``; on clean exit it atomically replaces ``path``.

    On an exception the temp file is removed and ``path`` is left untouched. The new file gets
    the target's existing permission bits, or the usual 0o644 (umask applied) when it is new.
    """
    if mode not in ("w", "wb"):
        raise ValueError("atomic_open supports 'w' and 'wb' only")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    kw: dict[str, Any] = {} if "b" in mode else {"encoding": encoding, "newline": newline}
    try:
        with os.fdopen(fd, mode, **kw) as fh:  # owns fd from here, so it is closed on any error
            os.fchmod(fh.fileno(), _target_mode(target))
            yield fh
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    _fsync_dir(target.parent)


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> None:
    with atomic_open(path, "w", encoding=encoding) as fh:
        fh.write(text)


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    with atomic_open(path, "wb", encoding=None) as fh:
        fh.write(data)


def atomic_write_json(path: str | Path, obj: Any, *, indent: int | None = 2, **kw: Any) -> None:
    """``json.dumps(obj)`` plus a trailing newline, written atomically."""
    atomic_write_text(path, json.dumps(obj, indent=indent, **kw) + "\n")


def atomic_write_csv(
    path: str | Path,
    rows: Iterable[Mapping[str, Any]] | Iterable[Sequence[Any]],
    fieldnames: Sequence[str] | None = None,
) -> None:
    """Dict rows (with ``fieldnames``) or plain rows (header = first row), written atomically."""
    with atomic_open(path, "w", newline="") as fh:
        if fieldnames is not None:
            dw = csv.DictWriter(fh, fieldnames=list(fieldnames))
            dw.writeheader()
            dw.writerows(rows)  # type: ignore[arg-type]
        else:
            csv.writer(fh).writerows(rows)


@contextmanager
def exclusive_writer(path: str | Path) -> Iterator[Path]:
    """Hold an exclusive, non-blocking ``flock`` on ``<path>.lock`` for the block.

    Raises :class:`WriterBusyError` naming the holder's pid when another process has it.
    """
    target = Path(path)
    lock = target.with_name(target.name + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = os.pread(fd, 64, 0).decode(errors="replace").strip() or "unknown"
            raise WriterBusyError(
                f"{target} is being written by another process (pid {holder}); "
                "two sweeps must not share one output file"
            ) from None
        os.ftruncate(fd, 0)
        os.pwrite(fd, f"{os.getpid()}\n".encode(), 0)
        yield target
    finally:
        os.close(fd)  # closing the descriptor releases the flock
