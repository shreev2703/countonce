"""SC3 regression: on the held-out diagnostic scene (apple), fixed v2 MAPE at k=20 is no worse than
at k=10 beyond TOL (absolute MAPE). Reads the LOSO grid run (`python -m bench.sc3_loso run`) and
the fold choice in configs/pivot_a_v2fix.yaml, so it only means something once `select` has run;
it skips (not passes) before that. The pre-fix v2 collapse was 0.14 at k=10 vs 4.21 at k=20
(results/sc3/exp_apple.csv, docs/K20_DIAGNOSIS.md).
"""

import csv
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
TOL = 0.10  # absolute MAPE slack allowed at k=20 over k=10 (set in advance, SC3)
SCENE = "fruitnerf_synth_apple"


def _mape(rows: list[dict[str, str]], cell: str, k: int) -> float:
    v = [
        abs(float(r["pred"]) - float(r["gt"])) / float(r["gt"])
        for r in rows
        if r["status"] == "ok"
        and r["scene_id"] == SCENE
        and r["method"] == cell
        and int(r["n_views"]) == k
    ]
    assert v, f"no rows for {cell} k={k}"
    return sum(v) / len(v)


def test_v2fix_k20_no_worse_than_k10_on_apple():
    spec = yaml.safe_load((ROOT / "configs" / "pivot_a_v2fix.yaml").read_text())
    grid = ROOT / "results" / "sc3" / "loso_grid.csv"
    if not spec.get("folds") or not grid.exists():
        pytest.skip("LOSO folds not selected yet (run bench.sc3_loso run, then select)")
    cell = spec["folds"][SCENE]["cell"]
    rows = list(csv.DictReader(grid.open()))
    m10, m20 = _mape(rows, cell, 10), _mape(rows, cell, 20)
    assert m20 <= m10 + TOL, f"{cell}: MAPE k=20 {m20:.3f} vs k=10 {m10:.3f} (tol {TOL})"


def test_config_declares_grid_before_folds():
    spec = yaml.safe_load((ROOT / "configs" / "pivot_a_v2fix.yaml").read_text())
    names = [c["name"] for c in spec["grid"]]
    assert len(names) == len(set(names)) and names[0] == "old_v2"
    if spec.get("folds"):
        assert all(f["cell"] in names for f in spec["folds"].values())
