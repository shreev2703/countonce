"""Ops signals behind the public ``/status``: worker health, queue length, today's spend vs the cap.

Pure functions over the job store and the B1 spend ledger so they are testable without HTTP. The
output carries no ids, users, key names or prompts (``/status`` is public). ``python -m
countonce.ops <api-url>`` prints the alerts and exits 1 when any is raised, for a cron or uptime
monitor.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from typing import Any

ALERT_FRACTION = 0.8  # warn when spend reaches 80% of a cap
STALE_QUEUE_S = 15 * 60  # a job waiting this long with no worker online is an alert


def _fraction(spent: float, cap: float | None) -> float | None:
    if cap is None or cap <= 0:
        return None
    return spent / cap


def spend_status(store: Any, ledger: Any, cfg: Any) -> dict[str, Any]:
    """Today's (UTC) spend against the global cap, and against the busiest key's cap."""
    day = ledger.today()
    total = ledger.spent(day=day)
    top_key = ledger.max_key_spent(day=day)
    g_frac = _fraction(total, cfg.global_daily_spend_cap_usd)
    k_frac = _fraction(top_key, cfg.daily_spend_cap_usd)
    fracs = [f for f in (g_frac, k_frac) if f is not None]
    worst = max(fracs) if fracs else None
    return {
        "day": day,
        "spent_usd": round(total, 4),
        "cap_usd": cfg.global_daily_spend_cap_usd,
        "fraction": None if g_frac is None else round(g_frac, 4),
        "per_key_cap_usd": cfg.daily_spend_cap_usd,
        "busiest_key_fraction": None if k_frac is None else round(k_frac, 4),
        "alert_threshold": ALERT_FRACTION,
        "alert": worst is not None and worst >= ALERT_FRACTION,
        "capped": worst is not None and worst >= 1.0 - 1e-9,
    }


def worker_status(store: Any, online_s: float) -> dict[str, Any]:
    """Worker health and queue age. ``queue_oldest_wait_s`` is None when nothing waits."""
    now = store.clock()
    beats = store._query("SELECT MAX(last_heartbeat) AS t FROM workers", ())
    last = beats[0]["t"] if beats else None
    online = store._query(
        "SELECT COUNT(*) AS n FROM workers WHERE last_heartbeat >= ?", (now - online_s,)
    )
    oldest = store._query("SELECT MIN(created_at) AS t FROM jobs WHERE status = 'queued'", ())
    counts = store.counts()
    waiting = oldest[0]["t"] if oldest else None
    return {
        "online": int(online[0]["n"]),
        "last_heartbeat_age_s": None if last is None else max(0.0, now - float(last)),
        "queued": counts.get("queued", 0),
        "running": counts.get("running", 0),
        "queue_oldest_wait_s": None if waiting is None else max(0.0, now - float(waiting)),
    }


def alerts(worker: dict[str, Any], spend: dict[str, Any]) -> list[dict[str, str]]:
    """Machine-readable alert list: ``code`` is stable, ``message`` is for people."""
    out: list[dict[str, str]] = []
    if spend["capped"]:
        out.append(
            {
                "code": "SPEND_CAP_REACHED",
                "message": "A daily spend cap is reached; new jobs are refused until 00:00 UTC.",
            }
        )
    elif spend["alert"]:
        pct = int(spend["alert_threshold"] * 100)
        out.append({"code": "SPEND_80", "message": f"Daily spend is at or above {pct}% of a cap."})
    wait = worker["queue_oldest_wait_s"]
    if (
        worker["online"] == 0
        and worker["queued"] > 0
        and wait is not None
        and wait >= STALE_QUEUE_S
    ):
        out.append({"code": "WORKER_DOWN", "message": "Jobs are waiting and no worker is online."})
    return out


def fetch_alerts(url: str, timeout: float = 10.0) -> list[dict[str, str]]:
    with urllib.request.urlopen(url.rstrip("/") + "/status", timeout=timeout) as r:  # noqa: S310
        return list(json.load(r).get("alerts", []))


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    url = args[0] if args else os.environ.get("COUNTONCE_PUBLIC_API_URL", "")
    if not url:
        print("usage: python -m countonce.ops <api-url>", file=sys.stderr)
        return 2
    try:
        found = fetch_alerts(url)
    except Exception as e:  # unreachable API is itself an alert
        print(f"API_DOWN: {e}")
        return 1
    for a in found:
        print(f"{a['code']}: {a['message']}")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
