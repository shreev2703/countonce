"""A2 report: v4 columns, before/after table, data-driven finding sentence on a toy sweep."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from bench import pivot_a_v4_report as r4
from bench.pivot_a_report import KS, SEEDS


def _rows(v4_factor: float = 1.8) -> list[dict[str, str]]:
    out = []
    for sc, gt in (("fruitnerf_synth_a", 10), ("fruitnerf_synth_b", 20), ("fruitnerf_real_01", 30)):
        for k in KS:
            for s in SEEDS:
                for m in r4.ALL:
                    mult = {"max": 0.5, r4.V2: 3.0 if k == 20 else 0.9, r4.V4: v4_factor}.get(
                        m, 2.0
                    )
                    out.append(
                        {
                            "scene_id": sc, "n_views": str(k), "sample": s, "method": m,
                            "pred": str(gt * mult), "gt": str(gt), "status": "ok",
                            "timings_json": json.dumps({"total": 2.0, "associate": 0.5}),
                            "peak_vram_mb": "3000",
                        }
                    )  # fmt: skip
    return out


def _write(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_summary_v4_vs_v2_and_signed() -> None:
    s = r4.summarize(_rows())
    assert s["by_k"][20]["mape"][r4.V4] == pytest.approx(0.8)
    assert s["by_k"][20]["mape"][r4.V2] == pytest.approx(2.0)
    assert s["by_k"][3]["signed"]["max"] == pytest.approx(-0.5)
    cmp = s["by_k"][20]["v4_vs"][r4.V2]
    assert cmp["scenes_a_better"] == 3 and cmp["mean_advantage"] == pytest.approx(1.2)
    assert s["by_k"][3]["v4_vs"]["max"]["scenes_a_better"] == 0


def test_sentence_follows_data() -> None:
    text = r4.finding_sentence(r4.summarize(_rows()))
    assert "does not have lower MAPE than Max at any k" in text
    assert "improves on v2 at k = 20" in text
    better = r4.finding_sentence(r4.summarize(_rows(v4_factor=1.1)))
    assert "lower MAPE than Max at k = 3, 5, 10, 20 (all four k)" in better


def test_before_after_and_cost() -> None:
    ba = r4.before_after(_rows())
    assert [b["k"] for b in ba] == list(KS)
    assert ba[3]["scenes_v4_better"] == 3 and ba[3]["mape_change_pts"] < 0
    cost = r4.cost_rows(_rows())
    assert {c["method"] for c in cost} == {r4.V2, r4.V4}
    assert cost[0]["pipeline_s_per_tree"] == 2.0 and cost[0]["peak_vram_mb_max"] == 3000.0


def test_run_writes_outputs(tmp_path: Path) -> None:
    sweep = tmp_path / "sweep.csv"
    _write(sweep, _rows())
    res = r4.run(sweep, tmp_path, tmp_path / "fig.png")
    for name in ("per_tree.csv", "per_seed.csv", "before_after.csv", "cost.csv", "finding.json"):
        assert (tmp_path / name).exists()
    assert (tmp_path / "fig.png").exists() and res["protocol"] == "pivot_a_v4"


def test_merge_combines_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from bench import pivot_a_v4 as pv

    old = tmp_path / "old.csv"
    v4 = tmp_path / "v4.csv"
    for p, method in ((old, "max"), (v4, pv.METHOD)):
        _write(p, [{"scene_id": "s", "method": method, "pred": "1"}])
    monkeypatch.setattr(pv, "OLD_SWEEP", old)
    monkeypatch.setattr(pv, "V4_CSV", v4)
    monkeypatch.setattr(pv, "OUT", tmp_path)
    monkeypatch.setattr(pv, "SWEEP", tmp_path / "sweep.csv")
    assert pv.merge() == 0
    with (tmp_path / "sweep.csv").open() as fh:
        got = list(csv.DictReader(fh))
    assert [g["method"] for g in got] == ["max", pv.METHOD]
