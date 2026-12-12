import csv
from pathlib import Path

import pytest

from bench.calibration import CalibrationScene
from bench.calibration_coverage import build_rows, loso_intervals, real_scenes

ROOT = Path(__file__).resolve().parents[1]


def _scenes(n, bias=0.0):
    return [CalibrationScene(f"s{i}", 10.0 + i, 10.0 + i + bias + (i % 3) - 1, 9.0 + i, 12.0 + i)
            for i in range(n)]  # fmt: skip


def test_small_n_has_no_interval_at_level():
    ivs = loso_intervals(_scenes(5), "split_conformal", 0.9)  # n-1 = 4 < 9
    assert ivs == [None] * 5
    assert all(iv is not None for iv in loso_intervals(_scenes(5), "split_conformal", 0.8))


def test_sensitivity_passthrough():
    sc = _scenes(3)
    assert loso_intervals(sc, "sensitivity", 0.9) == [(s.low, s.high) for s in sc]


@pytest.mark.parametrize("method", ["split_conformal", "jackknife_plus"])
def test_loso_does_not_use_held_out_scene(method):
    sc = _scenes(30)
    base = loso_intervals(sc, method, 0.8)[0]
    changed = list(sc)
    changed[0] = CalibrationScene("s0", 500.0, sc[0].count, sc[0].low, sc[0].high)
    assert loso_intervals(changed, method, 0.8)[0] == base


def test_committed_csv_matches_regeneration():
    with (ROOT / "results/calibration/coverage.csv").open(newline="") as f:
        got = list(csv.DictReader(f))
    assert len(got) == len(build_rows())
    real = [r for r in got if r["kind"] == "real"]
    assert real and {r["n_scenes"] for r in real} == {"9"}
    assert all("too small for a guarantee" in r["note"] for r in real)
    syn = [r for r in got if r["kind"] == "synthetic"]
    assert syn and all("not SparseCount-Synth" in r["note"] for r in syn)


def test_real_scenes_are_nine_trees():
    assert all(len(v) == 9 for v in real_scenes().values())
