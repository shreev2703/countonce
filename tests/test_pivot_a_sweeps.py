"""Pivot A sweep runner wiring (P5): --dry-run must work with no data/fruitnerf on disk."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from bench import pivot_a
from bench.sweep import BenchConfig

ROOT = Path(__file__).resolve().parents[1]


def test_config_grid() -> None:
    cfg = BenchConfig.from_yaml(ROOT / "configs/pivot_a.yaml")
    assert cfg.views == [3, 5, 10, 20]
    assert {m.name for m in cfg.all_methods()} == {"sum", "max", "median", "tracking", "co_v2_vggt"}
    assert any(d.name == "fruitnerf" and d.enabled for d in cfg.datasets)


def test_dry_run_main_no_data(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out"
    argv = ["--dry-run", "--data-root", str(tmp_path / "missing"), "--out-dir", str(out)]
    assert pivot_a.main(argv) == 0
    text = capsys.readouterr().out
    assert "k=[3, 5, 10, 20]" in text and "tracking" in text and "oracle_curve.csv" in text
    assert not out.exists()


def test_shell_dry_run(tmp_path: Path) -> None:
    out = tmp_path / "dry"
    r = subprocess.run(
        ["bash", "scripts/run_pivot_a_sweeps.sh", "--dry-run", "--out-dir", str(out)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    assert "pivot_a plan" in r.stdout
    assert not out.exists()


def test_wall_clock_rows() -> None:
    rows = [
        {"scene_id": "a", "runtime_s": "1.5"},
        {"scene_id": "a", "runtime_s": "2.0"},
        {"scene_id": "b", "runtime_s": ""},
    ]
    out = pivot_a.wall_clock_rows(rows, {"a": "real"})
    assert out == [{"scene_id": "a", "tier": "real", "n_jobs": 2, "wall_clock_s": 3.5}]
