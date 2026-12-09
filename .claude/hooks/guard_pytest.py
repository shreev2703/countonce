#!/usr/bin/env python3
"""PreToolUse hook: block a bare ``pytest`` run (WSL2 OOM guard).

Reads the hook JSON on stdin. Exit 2 (stderr shown to the model) when a Bash command invokes
pytest without ``-m "not slow...``; exit 0 otherwise.
"""

from __future__ import annotations

import json
import re
import sys

PYTEST = re.compile(r"(?:^|[\s;&|(])(?:\S*/)?(?:python3?\s+-m\s+)?pytest\b")
FILTERED = re.compile(r"""-m\s*=?\s*["']?not\s+slow""")


QUOTED = re.compile(r"\"[^\"]*\"|'[^']*'")
HEREDOC = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?.*?\n\1\b", re.S)


def invokes_pytest(segment: str) -> bool:
    """True when pytest is a command word, not text inside a quoted string or heredoc."""
    return bool(PYTEST.search(QUOTED.sub('""', segment)))


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    cmd = (payload.get("tool_input") or {}).get("command", "")
    if not isinstance(cmd, str):
        return 0
    cmd = HEREDOC.sub("", cmd)
    for segment in re.split(r"&&|\|\||;|\n", cmd):
        if invokes_pytest(segment) and not FILTERED.search(segment):
            print(
                'Blocked: run pytest only as `.venv/bin/pytest -m "not slow and not gpu" -q` '
                "(an unfiltered run can OOM WSL2).",
                file=sys.stderr,
            )
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
