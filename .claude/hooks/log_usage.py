#!/usr/bin/env python3
"""Status-line helper: record this account's rate-limit usage for scripts/overnight_orchestrator.sh.

Claude Code pipes a JSON blob to a ``statusLine`` command on stdin. When it carries
``rate_limits.five_hour.used_percentage`` / ``rate_limits.seven_day.used_percentage`` they are
written to ``/tmp/countonce_claude_usage_<hash>.json``, where ``<hash>`` is the first 8 hex chars
of sha1 of the account's config dir (``$CLAUDE_CONFIG_DIR``, default ``~/.claude``). The
orchestrator computes the same hash. Prints a short status line; never fails the status line.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path


def config_dir_hash(config_dir: str | None = None) -> str:
    d = config_dir or os.environ.get("CLAUDE_CONFIG_DIR") or str(Path.home() / ".claude")
    return hashlib.sha1(d.encode(), usedforsecurity=False).hexdigest()[:8]


def usage_path(config_dir: str | None = None) -> Path:
    return Path(f"/tmp/countonce_claude_usage_{config_dir_hash(config_dir)}.json")


def extract(payload: dict) -> dict[str, float]:
    limits = payload.get("rate_limits")
    out: dict[str, float] = {}
    if not isinstance(limits, dict):
        return out
    for key in ("five_hour", "seven_day"):
        pct = (limits.get(key) or {}).get("used_percentage")
        if isinstance(pct, int | float) and not isinstance(pct, bool):
            out[key] = float(pct)
    return out


def write_usage(path: Path, usage: dict[str, float]) -> None:
    """Atomic write so the orchestrator never reads a half-written file."""
    record = {
        **{f"{k}_pct": v for k, v in usage.items()},
        "updated_at": int(time.time()),
    }
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    with os.fdopen(fd, "w") as f:
        json.dump(record, f)
    os.replace(tmp, path)


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return 0
    if not isinstance(payload, dict):
        return 0
    usage = extract(payload)
    if usage:
        try:
            write_usage(usage_path(), usage)
        except OSError:
            pass
        print(" ".join(f"{k.split('_')[0]}:{v:.0f}%" for k, v in usage.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
