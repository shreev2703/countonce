"""One-command health check: ``make doctor`` (or ``.venv/bin/python scripts/doctor.py``).

Read-only and safe while a GPU job runs: it never initialises CUDA (GPU state comes from
``nvidia-smi``), installs nothing and writes nothing. Each check prints PASS / WARN / FAIL with
the fix; the exit code is 1 when any check FAILs.

Why these checks: an earlier ``uv run`` re-synced ``.venv`` to numpy 1.26 and broke pyarrow
(docs/GATES.md G3); a full ``uv sync`` would swap the cu128 torch build the RTX 5070 needs for a
PyPI wheel; two GPU jobs at once corrupt each other; and the repo must never track ``.claude/``,
``CLAUDE.md`` or the local ``jobs.db``.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV_PY = ROOT / ".venv" / "bin" / "python"
results: list[tuple[str, str, str]] = []


def record(status: str, name: str, detail: str) -> None:
    results.append((status, name, detail))


def check(name: str) -> Callable[[Callable[[], None]], Callable[[], None]]:
    def deco(fn: Callable[[], None]) -> Callable[[], None]:
        def wrapped() -> None:
            try:
                fn()
            except Exception as e:  # noqa: BLE001 - a crashing check is itself a finding
                record("FAIL", name, f"{type(e).__name__}: {e}")

        wrapped.__name__ = fn.__name__
        CHECKS.append(wrapped)
        return wrapped

    return deco


CHECKS: list[Callable[[], None]] = []


def sh(*cmd: str, timeout: float = 20) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)


def version(mod: str) -> str:
    return str(getattr(importlib.import_module(mod), "__version__", "?"))


@check("python")
def _python() -> None:
    here = Path(sys.executable).resolve()
    ok_venv = VENV_PY.exists() and here == VENV_PY.resolve()
    detail = f"{sys.version.split()[0]} at {sys.executable}"
    if not VENV_PY.exists():
        record("FAIL", "python", ".venv missing: python3 -m venv .venv && pip install -e '.[dev]'")
    elif not ok_venv:
        record("WARN", "python", f"{detail}; run with .venv/bin/python (make doctor does)")
    else:
        record("PASS", "python", detail)


@check("numpy 2 + pyarrow")
def _numpy_arrow() -> None:
    import numpy as np

    major = int(np.__version__.split(".")[0])
    try:
        import pyarrow as pa

        arr = pa.array(np.arange(3, dtype=np.int64))
        assert arr.to_numpy().tolist() == [0, 1, 2]
        arrow = f"pyarrow {pa.__version__} round-trips"
    except Exception as e:  # noqa: BLE001
        record("FAIL", "numpy 2 + pyarrow", f"pyarrow broken with numpy {np.__version__}: {e}")
        return
    if major < 2:
        record(
            "FAIL",
            "numpy 2 + pyarrow",
            f"numpy {np.__version__} (needs >=2); fix: .venv/bin/pip install 'numpy>=2' "
            "(never `uv run` / `uv sync` here: it re-resolves the env)",
        )
    else:
        record("PASS", "numpy 2 + pyarrow", f"numpy {np.__version__}, {arrow}")


@check("torch build")
def _torch() -> None:
    try:
        import torch
    except ImportError:
        record("WARN", "torch build", "torch not installed (CPU-only work still runs)")
        return
    cu = torch.version.cuda
    if cu is None:
        record("WARN", "torch build", f"torch {torch.__version__} is CPU-only")
    elif not cu.startswith("12.8") and not cu.startswith("13"):
        record("WARN", "torch build", f"torch {torch.__version__} CUDA {cu}; RTX 5070 wants cu128+")
    else:
        record("PASS", "torch build", f"torch {torch.__version__}, CUDA {cu} (not initialised)")


@check("core imports")
def _imports() -> None:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    code = "import countonce.pipeline, countonce.merge.v6, bench.sweep, countonce.gpu_lock"
    r = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120
    )
    if r.returncode:
        record("FAIL", "core imports", r.stderr.strip().splitlines()[-1])
    else:
        record("PASS", "core imports", "countonce.pipeline, merge.v6, bench.sweep, gpu_lock")


@check("ruff")
def _ruff() -> None:
    ruff = ROOT / ".venv" / "bin" / "ruff"
    if not ruff.exists():
        record("FAIL", "ruff", ".venv/bin/ruff missing: .venv/bin/pip install ruff")
        return
    r = sh(str(ruff), "check", ".", "--quiet", timeout=120)
    if r.returncode:
        n = len([ln for ln in r.stdout.splitlines() if ln.strip()])
        record("FAIL", "ruff", f"{n} lines of findings; run .venv/bin/ruff check .")
    else:
        record("PASS", "ruff", "ruff check . clean")


@check("git hygiene")
def _git() -> None:
    tracked = sh("git", "ls-files", ".claude", "CLAUDE.md", "jobs.db", "*.db").stdout.split()
    if tracked:
        record("FAIL", "git hygiene", f"tracked but must be local: {tracked}; git rm --cached")
        return
    branch = sh("git", "branch", "--show-current").stdout.strip()
    dirty = [ln for ln in sh("git", "status", "--porcelain").stdout.splitlines() if ln]
    mods = [ln for ln in dirty if not ln.startswith("??")]
    msg = f"branch {branch}; {len(mods)} modified, {len(dirty) - len(mods)} untracked"
    record("WARN" if mods else "PASS", "git hygiene", msg)


@check("GPU")
def _gpu() -> None:
    if not shutil.which("nvidia-smi"):
        record("WARN", "GPU", "nvidia-smi not found (CPU-only machine?)")
        return
    q = "--query-gpu=name,memory.used,memory.total,utilization.gpu"
    r = sh("nvidia-smi", q, "--format=csv,noheader,nounits")
    if r.returncode:
        record("WARN", "GPU", f"nvidia-smi failed: {r.stderr.strip()[:120]}")
        return
    name, used, total, util = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
    record("PASS", "GPU", f"{name}: {used}/{total} MiB, {util}% util")


@check("GPU lock + jobs")
def _lock() -> None:
    from countonce.gpu_lock import holder, lock_path, tmux_alive

    h = holder()
    sessions = []
    if shutil.which("tmux"):
        out = sh("tmux", "list-sessions", "-F", "#{session_name}").stdout.split()
        sessions = [s for s in out if tmux_alive(s)]
    legacy = [s for s in sessions if s in ("v5run", "g7run", "e4run", "g4v3")]
    lock = "free" if h is None else f"held by {json.dumps(h)}"
    detail = f"lock {lock_path()} {lock}; tmux: {', '.join(sessions) or 'none'}"
    if legacy and h is None:
        record(
            "WARN", "GPU lock + jobs", f"{detail}. {legacy} predate the lock: do not start GPU work"
        )
    else:
        record("PASS", "GPU lock + jobs", detail)


@check("disk")
def _disk() -> None:
    free_gb = shutil.disk_usage(ROOT).free / 1e9
    status = "FAIL" if free_gb < 20 else "WARN" if free_gb < 60 else "PASS"
    record(status, "disk", f"{free_gb:.0f} GB free (results/ grows ~30 GB per LOSO grid)")


@check("claims + citations")
def _claims() -> None:
    r = sh(sys.executable, "scripts/audit_claims.py", timeout=60)
    if r.returncode:
        record("FAIL", "claims + citations", (r.stdout + r.stderr).strip().splitlines()[-1])
    else:
        record("PASS", "claims + citations", "scripts/audit_claims.py ok")


@check("web toolchain")
def _web() -> None:
    node = shutil.which("node")
    if not node:
        record("WARN", "web toolchain", "node not found; web/ cannot build")
        return
    v = sh("node", "--version").stdout.strip()
    nm = (ROOT / "web" / "node_modules").is_dir()
    record(
        "PASS" if nm else "WARN",
        "web toolchain",
        f"node {v}; web/node_modules {'ok' if nm else 'missing: cd web && npm ci'}",
    )


def main() -> int:
    for fn in CHECKS:
        fn()
    width = max(len(n) for _, n, _ in results)
    colour = {"PASS": "\033[32m", "WARN": "\033[33m", "FAIL": "\033[31m"}
    tty = sys.stdout.isatty()
    for status, name, detail in results:
        tag = f"{colour[status]}{status}\033[0m" if tty else status
        print(f"{tag}  {name.ljust(width)}  {detail}")
    fails = sum(s == "FAIL" for s, _, _ in results)
    warns = sum(s == "WARN" for s, _, _ in results)
    print(f"\ndoctor: {len(results) - fails - warns} pass, {warns} warn, {fails} fail")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
