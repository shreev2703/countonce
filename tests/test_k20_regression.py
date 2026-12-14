"""k=20 regression: on the diagnostic scene (apple), the v4 MAPE at k=20 is no worse than at k=10
beyond TOL (absolute MAPE). Reads the v4 LOSO grid (`python -m bench.v4_loso run`) and the fold
choice in configs/v4.yaml (`select`); it skips (not passes) only until those exist. Supersedes the
SC3 version, which targeted configs/pivot_a_v2fix.yaml (SC3 was superseded by A1). The pre-fix v2
collapse was 0.14 at k=10 vs 4.21 at k=20 (results/sc3/exp_apple.csv, docs/K20_DIAGNOSIS.md).
"""

import csv
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
TOL = 0.10  # absolute MAPE slack allowed at k=20 over k=10 (set in advance)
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


@pytest.mark.xfail(
    strict=True,
    reason="v4 does not fix the apple k=20 over-count: MAPE 1.443 at k=20 vs 0.302 at k=10 "
    "(results/v4/loso_grid.csv, fold e0.25_s1). Not loosening TOL; strict, so it fails loudly "
    "(XPASS) when a later change fixes it. See DEVIATIONS C2.",
)
def test_v4_k20_no_worse_than_k10_on_apple():
    spec = yaml.safe_load((ROOT / "configs" / "v4.yaml").read_text())
    grid = ROOT / "results" / "v4" / "loso_grid.csv"
    if not spec.get("folds") or not grid.exists():
        pytest.skip("LOSO folds not selected yet (run bench.v4_loso run, then select)")
    cell = spec["folds"][SCENE]["cell"]
    with grid.open() as fh:
        rows = list(csv.DictReader(fh))
    m10, m20 = _mape(rows, cell, 10), _mape(rows, cell, 20)
    assert m20 <= m10 + TOL, f"{cell}: MAPE k=20 {m20:.3f} vs k=10 {m10:.3f} (tol {TOL})"


def test_config_declares_grid_before_folds():
    spec = yaml.safe_load((ROOT / "configs" / "v4.yaml").read_text())
    names = [c["name"] for c in spec["grid"]]
    assert len(names) == len(set(names)) and names
    if spec.get("folds"):
        assert all(f["cell"] in names for f in spec["folds"].values())


def test_v5_preregistration_is_fixed_before_any_run():
    """configs/pivot_a_v5.yaml (E6): same grid as v4, trim fraction fixed (not a grid axis), the
    decision rule written into the file, and folds either unselected (before the run) or, after
    `bench.v4_loso select` (G6), one per held-out scene, each a grid cell with that cell's
    settings."""
    v5 = yaml.safe_load((ROOT / "configs" / "pivot_a_v5.yaml").read_text())
    v4 = yaml.safe_load((ROOT / "configs" / "v4.yaml").read_text())
    assert v5["grid"] == v4["grid"] and v5["views"] == v4["views"]
    assert v5["fixed"]["v4_trim_frac"] == 0.25
    assert not any("trim" in k for c in v5["grid"] for k in c)
    cells = {c["name"]: {k: v for k, v in c.items() if k != "name"} for c in v5["grid"]}
    for fold in (v5["folds"] or {}).values():
        assert fold["cell"] in cells and fold["settings"] == cells[fold["cell"]]
    assert len(v5["folds"] or {}) in (0, 9)
    from countonce.config import Config

    Config(**{k: v for k, v in v5["fixed"].items() if k != "assoc"}, assoc="v4")
    text = (ROOT / "configs" / "pivot_a_v5.yaml").read_text()
    assert "P1" in text and "P2" in text and "P3" in text
