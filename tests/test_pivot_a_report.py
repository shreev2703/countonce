"""Pivot A report: verification, per-tree/seed tables and the finding on a toy sweep."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from bench import pivot_a_report as pr


def _rows(status: str = "ok") -> list[dict[str, str]]:
    out = []
    for sc, gt in (("fruitnerf_synth_a", 10), ("fruitnerf_real_tree_01", 20)):
        for k in pr.KS:
            for s in pr.SEEDS:
                for m in pr.METHODS:
                    pred = {"max": gt * 0.5, pr.THREE_D: gt * (0.9 if k < 20 else 3.0)}.get(
                        m, gt * 2
                    )
                    out.append(
                        {"scene_id": sc, "n_views": str(k), "sample": s, "method": m,
                         "pred": str(pred), "gt": str(gt), "status": status}
                    )  # fmt: skip
    return out


def test_verify_sweep_ok_and_errors() -> None:
    assert pr.verify_sweep(_rows())["ok"]
    bad = _rows()
    bad[0]["status"] = "error"
    v = pr.verify_sweep(bad)
    assert not v["ok"] and v["n_errors"] == 1


def test_verify_sweep_incomplete_grid() -> None:
    assert not pr.verify_sweep(_rows()[:-1])["ok"]


def test_per_tree_and_seed_advantage_sign() -> None:
    pt = pr.per_tree(_rows())
    assert len(pt) == 2 * len(pr.KS)
    by = {(r["scene_id"], r["k"]): r for r in pt}
    assert by[("fruitnerf_synth_a", 3)]["advantage_3d_vs_max"] == pytest.approx(0.5 - 0.1)
    assert by[("fruitnerf_synth_a", 20)]["advantage_3d_vs_max"] < 0
    assert by[("fruitnerf_synth_a", 3)]["domain"] == "synthetic"
    ps = pr.per_seed(_rows())
    assert len(ps) == len(pr.SEEDS) * (len(pr.KS) + 1)


def test_summary_and_sentence() -> None:
    s = pr.summarize(_rows())
    assert (s["n_synthetic"], s["n_real"]) == (1, 1)
    assert s["by_k"][3]["scenes_3d_beats_max"] == 2
    assert s["by_k"][20]["scenes_3d_beats_max"] == 0
    text = pr.finding_sentence(s)
    assert "k = 3, 5, 10" in text and "loses at k = 20" in text


def test_zero_gt_rejected() -> None:
    with pytest.raises(ValueError):
        pr.ape({"scene_id": "x", "pred": "1", "gt": "0"})


def test_run_writes_outputs(tmp_path: Path) -> None:
    sweep = tmp_path / "sweep.csv"
    rows = _rows()
    with sweep.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    orows = [
        {"scene": "s0", "drop_rate": str(d), "fp_rate": str(f), "method": m,
         "abs_err": str(1.0 if m == "max" else 5.0), "gt": "10"}
        for d in (0.0, 0.5) for f in (0.0, 0.5) for m in ("max", "v2_drop", "sum", "tracking")
    ]  # fmt: skip
    oracle = tmp_path / "oracle.csv"
    with oracle.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(orows[0]))
        w.writeheader()
        w.writerows(orows)
    res = pr.run(sweep, oracle, tmp_path, tmp_path / "fig.png")
    assert (tmp_path / "per_tree.csv").exists() and (tmp_path / "fig.png").exists()
    assert res["oracle"]["cells_v2_beats_max"] == 0
