"""Dry-run check of the one-command reproduce targets: `make -n` must print the frozen pipeline."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("make") is None, reason="make not installed")


def _dry(target: str) -> str:
    r = subprocess.run(
        ["make", "-n", "--no-print-directory", target],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    return r.stdout


def _in_order(out: str, needles: list[str]) -> None:
    pos = 0
    for n in needles:
        i = out.find(n, pos)
        assert i >= 0, f"{n!r} missing or out of order in:\n{out}"
        pos = i + len(n)


def test_reproduce_fuji_dry_run_order():
    out = _dry("reproduce-fuji")
    _in_order(
        out,
        [
            "run_fuji_core.py overview",
            "run_fuji_core.py bench --split test --config configs/fuji_core.yaml",
            "-m bench.fuji_report",
            "npm run sync:results",
        ],
    )


def test_reproduce_fruitnerf_points_at_pivot_a():
    out = _dry("reproduce-fruitnerf")
    assert "reproduce_check.py --figures strict pivot-a" in out
    assert "run_fruitnerf" not in out


def test_cpu_targets_dry_run():
    out = _dry("reproduce-cpu")
    _in_order(out, ["reproduce_check.py", "pivot-a", "k20", "sparsecount"])


@pytest.mark.parametrize("target", ["pivot-a", "k20", "sparsecount"])
def test_cpu_reproduce_matches_committed(target):
    r = subprocess.run(
        [sys.executable, "scripts/reproduce_check.py", "--figures", "warn", target],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_dry_run_executes_nothing():
    before = (
        (ROOT / "results/bench.csv").stat().st_mtime
        if (ROOT / "results/bench.csv").exists()
        else None
    )
    _dry("reproduce-fuji")
    after = (
        (ROOT / "results/bench.csv").stat().st_mtime
        if (ROOT / "results/bench.csv").exists()
        else None
    )
    assert before == after


def test_referenced_paths_exist():
    out = _dry("reproduce-fuji")
    for rel in set(re.findall(r"(?:scripts/\w+\.py|configs/[\w.]+\.yaml)", out)):
        assert (ROOT / rel).exists(), rel
    assert (ROOT / "web/scripts/sync-results.mjs").exists()
    assert '"sync:results"' in (ROOT / "web/package.json").read_text()
