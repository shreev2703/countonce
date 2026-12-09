#!/usr/bin/env python3
"""Usage gate for scripts/overnight_orchestrator.sh, reading .claude/hooks/log_usage.py records.

    usage_gate.py check FILE MAX_PCT MAX_AGE_S   -> "ok" | "over WAIT_S"
    usage_gate.py clear FILE                     -> drop reset (or undated) windows

A window limits the account when its ``used_percentage >= MAX_PCT``, except that:
- a window whose ``resets_at`` is already past counts as reset (0%), so a stale file never blocks
  a fresh window;
- a window with no ``resets_at`` whose reading is older than MAX_AGE_S counts as unknown.
WAIT_S is how long until every limiting window of the account has reset: ``resets_at - now + 60``,
or a 900 s poll when ``resets_at`` is missing or a 5-hour reset claims to be more than 6 h away.
Stdlib only; a missing or unreadable file is "ok" (unknown usage does not block).
"""

from __future__ import annotations

import json
import os
import sys
import time

WINDOWS = ("five_hour", "seven_day")
SAFETY_S = 60
POLL_S = 900
FIVE_HOUR_MAX_S = 6 * 3600


def _load(path: str) -> dict:
    try:
        with open(path) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _num(v: object) -> float | None:
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else None


def window_wait(rec: dict, key: str, max_pct: float, max_age: float, now: float) -> int | None:
    """Seconds until window ``key`` stops limiting, or None when it does not limit now."""
    pct = _num(rec.get(f"{key}_pct"))
    if pct is None or pct < max_pct:
        return None
    reset = _num(rec.get(f"{key}_resets_at"))
    if reset is not None:
        if now >= reset:
            return None
        wait = int(reset - now) + SAFETY_S
        if key == "five_hour" and wait > FIVE_HOUR_MAX_S:
            return POLL_S
        return wait
    recorded = _num(rec.get("recorded_at")) or _num(rec.get("updated_at")) or 0.0
    if now - recorded > max_age:
        return None
    return POLL_S


def account_wait(rec: dict, max_pct: float, max_age: float, now: float) -> int | None:
    waits = [w for k in WINDOWS if (w := window_wait(rec, k, max_pct, max_age, now)) is not None]
    return max(waits) if waits else None


def clear_expired(path: str, now: float) -> None:
    """Remove windows that have reset or have no reset time; delete the file if none remain."""
    rec = _load(path)
    if not rec:
        return
    for key in WINDOWS:
        reset = _num(rec.get(f"{key}_resets_at"))
        if reset is None or now >= reset:
            rec.pop(f"{key}_pct", None)
            rec.pop(f"{key}_resets_at", None)
    try:
        if not any(f"{k}_pct" in rec for k in WINDOWS):
            os.remove(path)
            return
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(rec, f)
        os.replace(tmp, path)
    except OSError:
        pass


def main(argv: list[str]) -> int:
    now = time.time()
    if len(argv) == 5 and argv[1] == "check":
        wait = account_wait(_load(argv[2]), float(argv[3]), float(argv[4]), now)
        print("ok" if wait is None else f"over {wait}")
        return 0
    if len(argv) == 3 and argv[1] == "clear":
        clear_expired(argv[2], now)
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
