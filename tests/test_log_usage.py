""".claude/hooks/log_usage.py and its key parity with the orchestrator's sha1sum."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / ".claude/hooks/log_usage.py"
if not HOOK.is_file():  # .claude/ is git-ignored: the hook exists only on the orchestrator machine
    pytest.skip("untracked .claude/hooks/log_usage.py is absent", allow_module_level=True)
spec = importlib.util.spec_from_file_location("log_usage", HOOK)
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


def test_extract_resets_tolerates_missing_null_and_ms():
    p = {
        "rate_limits": {
            "five_hour": {"used_percentage": 99, "resets_at": 1765300000},
            "seven_day": {"used_percentage": 50, "resets_at": None},
        }
    }
    assert log_usage.extract_resets(p) == {"five_hour": 1765300000}
    ms = {"rate_limits": {"seven_day": {"resets_at": 1765300000123}}}
    assert log_usage.extract_resets(ms) == {"seven_day": 1765300000}
    assert log_usage.extract_resets({"rate_limits": {"five_hour": None}}) == {}
    assert log_usage.extract_resets({"rate_limits": {"five_hour": {"resets_at": True}}}) == {}


def test_main_writes_resets_and_recorded_at(tmp_path):
    cfg = str(tmp_path / "cfg")
    payload = {
        "rate_limits": {
            "five_hour": {"used_percentage": 97.5, "resets_at": 1765300000},
            "seven_day": {"used_percentage": 12, "resets_at": "1765800000"},
        }
    }
    out = subprocess.run(
        [sys.executable, str(ROOT / ".claude/hooks/log_usage.py")],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env={"CLAUDE_CONFIG_DIR": cfg, "PATH": "/usr/bin:/bin"},
    )
    assert out.returncode == 0
    path = log_usage.usage_path(cfg)
    try:
        rec = json.loads(path.read_text())
    finally:
        path.unlink(missing_ok=True)
    assert rec["five_hour_pct"] == 97.5 and rec["five_hour_resets_at"] == 1765300000
    assert rec["seven_day_resets_at"] == 1765800000
    assert rec["recorded_at"] > 0
