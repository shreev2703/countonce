"""F7 driver: the v3 real-tree config mirrors the Pivot A grid and points at registry v002."""

from __future__ import annotations

import json
from pathlib import Path

from bench import match_v3_real


def test_config_matches_pivot_a_grid() -> None:
    cfg = match_v3_real.bench_config()
    assert list(cfg.views) == [3, 5, 10, 20]
    assert cfg.random_samples == 3 and cfg.even_sample and cfg.seed == 0
    (m,) = cfg.methods
    assert m.name == "co_v3_vggt"
    assert m.config["assoc"] == "v3" and m.config["backbone"] == "vggt"
    assert "threshold" not in json.dumps(m.config)  # E7-val default 0.5, never tuned here


def test_checkpoint_is_registry_v002() -> None:
    reg = json.loads(Path("models/registry.json").read_text())
    v002 = next(m for m in reg["models"] if m["version"] == "v002")
    assert Path("models", v002["path"]).as_posix() == match_v3_real.CKPT


def _row(method: str, scene: str, k: int, pred: float, gt: float = 100.0) -> dict[str, object]:
    return {
        "method": method,
        "scene_id": scene,
        "n_views": k,
        "sample": "random0",
        "status": "ok",
        "pred": pred,
        "gt": gt,
    }


def test_report_on_tiny_fixture(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import csv

    fields = ["method", "scene_id", "n_views", "sample", "status", "pred", "gt"]
    v4 = tmp_path / "sweep.csv"
    runs = tmp_path / "v3_runs.csv"
    scenes = ("a", "b", "c")
    with v4.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for k in (3, 5, 10, 20):
            for s in scenes:
                w.writerow(_row("co_v2_vggt", s, k, 150.0))  # APE 0.5
                w.writerow(_row("co_v4_vggt", s, k, 120.0))  # APE 0.2
    with runs.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for k in (3, 5, 10, 20):
            for s in scenes:
                w.writerow(_row("co_v3_vggt", s, k, 110.0))  # APE 0.1
        bad = _row("co_v3_vggt", "a", 3, 9999.0)
        bad["status"] = "error"  # errored rows must not enter the MAPE
        w.writerow(bad)
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(match_v3_real, "V4_SWEEP", v4)
    monkeypatch.setattr(match_v3_real, "RUNS", runs)
    monkeypatch.setattr(match_v3_real, "OUT", out)
    assert match_v3_real.report() == 0
    with (out / "v3_vs_v2_v4_by_k.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert [r["k"] for r in rows] == ["3", "5", "10", "20"]
    r = rows[0]
    assert int(r["n_scenes"]) == 3
    assert abs(float(r["mape_v3"]) - 0.1) < 1e-9
    assert abs(float(r["diff_v3_minus_v2"]) + 0.4) < 1e-9
    assert abs(float(r["diff_v3_minus_v4"]) + 0.1) < 1e-9
    assert set(json.loads((out / "finding.json").read_text())) == {"3", "5", "10", "20"}
