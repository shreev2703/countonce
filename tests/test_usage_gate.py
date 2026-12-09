"""scripts/lib/usage_gate.py: the orchestrator's 99% usage gate and reset-wait arithmetic."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "scripts/lib/usage_gate.py"
spec = importlib.util.spec_from_file_location("usage_gate", GATE)
assert spec and spec.loader
ug = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ug
spec.loader.exec_module(ug)

NOW = 1_765_000_000.0


def test_below_limit_is_ok():
    assert ug.account_wait({"five_hour_pct": 98.9, "recorded_at": NOW}, 99, 21600, NOW) is None


def test_future_reset_waits_until_reset_plus_buffer():
    rec = {"five_hour_pct": 99.0, "five_hour_resets_at": NOW + 1200, "recorded_at": NOW}
    assert ug.account_wait(rec, 99, 21600, NOW) == 1260


def test_past_reset_counts_as_zero_even_if_stale():
    rec = {"seven_day_pct": 100.0, "seven_day_resets_at": NOW - 1, "recorded_at": NOW - 9e5}
    assert ug.account_wait(rec, 99, 21600, NOW) is None


def test_missing_or_implausible_reset_falls_back_to_poll():
    assert ug.account_wait({"five_hour_pct": 99, "recorded_at": NOW}, 99, 21600, NOW) == 900
    far = {"five_hour_pct": 99, "five_hour_resets_at": NOW + 7 * 3600, "recorded_at": NOW}
    assert ug.account_wait(far, 99, 21600, NOW) == 900


def test_undated_stale_reading_does_not_block():
    rec = {"five_hour_pct": 100, "updated_at": NOW - 30000}
    assert ug.account_wait(rec, 99, 21600, NOW) is None


def test_account_waits_for_its_slowest_limiting_window():
    rec = {
        "five_hour_pct": 99,
        "five_hour_resets_at": NOW + 600,
        "seven_day_pct": 99.5,
        "seven_day_resets_at": NOW + 86400,
        "recorded_at": NOW,
    }
    assert ug.account_wait(rec, 99, 21600, NOW) == 86460


def test_clear_drops_reset_windows_and_deletes_empty(tmp_path):
    p = tmp_path / "u.json"
    p.write_text(
        json.dumps(
            {
                "five_hour_pct": 99,
                "five_hour_resets_at": NOW - 5,
                "seven_day_pct": 99,
                "seven_day_resets_at": NOW + 100,
                "recorded_at": NOW,
            }
        )
    )
    ug.clear_expired(str(p), NOW)
    rec = json.loads(p.read_text())
    assert "five_hour_pct" not in rec and rec["seven_day_pct"] == 99
    ug.clear_expired(str(p), NOW + 200)
    assert not p.exists()


def test_cli_check_missing_file_is_ok(tmp_path):
    out = subprocess.run(
        [sys.executable, str(GATE), "check", str(tmp_path / "nope.json"), "99", "21600"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "ok"
