""".claude/hooks/log_usage.py and its key parity with the orchestrator's sha1sum."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("log_usage", ROOT / ".claude/hooks/log_usage.py")
assert spec and spec.loader
log_usage = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = log_usage
spec.loader.exec_module(log_usage)


def test_extract_both_windows_and_missing():
    p = {
        "rate_limits": {"five_hour": {"used_percentage": 42.5}, "seven_day": {"used_percentage": 9}}
    }
    assert log_usage.extract(p) == {"five_hour": 42.5, "seven_day": 9.0}
    assert log_usage.extract({"rate_limits": {"five_hour": {"used_percentage": "x"}}}) == {}
    assert log_usage.extract({}) == {}


def test_hash_matches_shell_sha1sum():
    d = "/home/someone/.claude-acc2"
    sh = subprocess.run(
        ["bash", "-c", f'printf %s "{d}" | sha1sum | cut -c1-8'], capture_output=True, text=True
    ).stdout.strip()
    assert log_usage.config_dir_hash(d) == sh


def test_write_usage_roundtrip(tmp_path):
    path = tmp_path / "u.json"
    log_usage.write_usage(path, {"five_hour": 90.0})
    rec = json.loads(path.read_text())
    assert rec["five_hour_pct"] == 90.0
    assert "seven_day_pct" not in rec
    assert rec["updated_at"] > 0
