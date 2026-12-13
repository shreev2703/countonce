"""One GPU job at a time: an ``fcntl.flock`` lock shared by every checkout and worktree.

The RTX 5070 Laptop GPU has 8 GB; two VGGT/CountGD/MapAnything jobs at once either OOM or
silently share the card and corrupt each other's timing columns. Long runs take this lock::

    python -m countonce.gpu_lock run --wait --after-tmux v5run -- \\
        .venv/bin/python -m bench.v4_loso run --config configs/ablate_v6_full.yaml --out ...
    python -m countonce.gpu_lock status

* The lock file lives outside the repo (``$COUNTONCE_LOCK_DIR``, default
  ``~/.cache/countonce/locks/gpu.lock``) so ``~/countonce`` and its worktrees share it.
* ``flock`` is released by the kernel when the holder exits or is killed, so there are no stale
  locks to clean up; the holder's pid, command and start time are written into the file only
  for ``status``.
* Jobs started before this lock existed do not hold it. ``--after-tmux NAME`` (repeatable)
  first waits until those tmux sessions are gone, polling ``tmux has-session`` (never
  ``pgrep -f``, which matches its own command line).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any


class GpuBusyError(RuntimeError):
    """The GPU lock is held by another live process."""


def lock_path() -> Path:
    root = os.environ.get("COUNTONCE_LOCK_DIR") or str(Path.home() / ".cache/countonce/locks")
    return Path(root) / "gpu.lock"


def holder(path: Path | None = None) -> dict[str, Any] | None:
    """The current holder's record, or None when the lock is free."""
    p = path or lock_path()
    if not p.exists():
        return None
    fd = os.open(p, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raw = os.pread(fd, 4096, 0).decode(errors="replace").strip()
            try:
                info: dict[str, Any] = json.loads(raw)
            except json.JSONDecodeError:
                info = {"raw": raw}
            return info
        fcntl.flock(fd, fcntl.LOCK_UN)
        return None
    finally:
        os.close(fd)


@contextmanager
def gpu_lock(
    label: str,
    *,
    wait: bool = False,
    timeout: float | None = None,
    poll_s: float = 5.0,
    path: Path | None = None,
) -> Iterator[Path]:
    """Hold the exclusive GPU lock for the block.

    ``wait=False`` raises :class:`GpuBusyError` at once if it is held; ``wait=True`` polls every
    ``poll_s`` seconds until it is free or ``timeout`` seconds have passed.
    """
    with _locked_fd(label, wait=wait, timeout=timeout, poll_s=poll_s, path=path):
        yield path or lock_path()


@contextmanager
def _locked_fd(
    label: str, *, wait: bool, timeout: float | None, poll_s: float = 5.0, path: Path | None = None
) -> Iterator[int]:
    """The locked file descriptor (shared by any child it is passed to: flock follows the open
    file description, so the lock lives until every holder has exited)."""
    p = path or lock_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o644)
    start = time.monotonic()
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not wait or (timeout is not None and time.monotonic() - start > timeout):
                    raise GpuBusyError(f"GPU lock held: {holder(p)}") from None
                time.sleep(poll_s)
        record = {"pid": os.getpid(), "label": label, "since": time.strftime("%FT%T%z")}
        os.ftruncate(fd, 0)
        os.pwrite(fd, (json.dumps(record) + "\n").encode(), 0)
        yield fd
    finally:
        os.close(fd)


def tmux_alive(session: str) -> bool:
    try:
        r = subprocess.run(
            ["tmux", "has-session", "-t", session], capture_output=True, check=False, timeout=10
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0


def wait_for_tmux(sessions: Sequence[str], poll_s: float = 60.0) -> None:
    for s in sessions:
        announced = False
        while tmux_alive(s):
            if not announced:
                print(f"[gpu_lock] waiting for tmux session {s!r} to exit", flush=True)
                announced = True
            time.sleep(poll_s)


def run(cmd: Sequence[str], label: str, wait: bool, timeout: float | None) -> int:
    """Run ``cmd`` while holding the lock and return its exit code (128 + signal if killed).

    The child inherits the locked descriptor, so the lock stays held while the job runs even if
    this wrapper is killed. The child runs in its own session, so a terminal Ctrl-C reaches it
    once, forwarded from here (SIGINT, SIGTERM and SIGHUP are forwarded).
    """
    with _locked_fd(label, wait=wait, timeout=timeout) as fd:
        print(f"[gpu_lock] acquired for: {label}", flush=True)
        proc = subprocess.Popen(list(cmd), pass_fds=(fd,), start_new_session=True)

        def forward(signum: int, _frame: object) -> None:
            proc.send_signal(signum)

        sigs = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
        old = {s: signal.signal(s, forward) for s in sigs}
        try:
            rc = proc.wait()
        finally:
            for s, h in old.items():
                signal.signal(s, h)
        return 128 - rc if rc < 0 else rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m countonce.gpu_lock", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a command while holding the GPU lock")
    r.add_argument("--wait", action="store_true", help="wait for the lock instead of failing")
    r.add_argument("--timeout", type=float, default=None, help="seconds to wait at most")
    r.add_argument("--label", default=None, help="shown by `status` (default: the command)")
    r.add_argument("--after-tmux", action="append", default=[], metavar="SESSION")
    r.add_argument("command", nargs=argparse.REMAINDER, help="-- then the command")
    sub.add_parser("status", help="print the holder, or 'free'")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        h = holder()
        print("free" if h is None else json.dumps(h))
        return 0
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        ap.error("run needs a command after --")
    wait_for_tmux(a.after_tmux)
    try:
        return run(cmd, a.label or shlex.join(cmd), a.wait, a.timeout)
    except GpuBusyError as e:
        print(f"[gpu_lock] {e}", file=sys.stderr)
        return 75  # EX_TEMPFAIL


if __name__ == "__main__":
    sys.exit(main())
