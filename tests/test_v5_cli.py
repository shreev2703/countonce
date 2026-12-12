"""--config/--out on bench.v4_loso and bench.pivot_a_v4 (F4): v4 defaults unchanged, v5 redirect."""

import csv
from pathlib import Path

import yaml

from bench import pivot_a_v4, sc3_loso, v4_loso


def _restore(monkeypatch, mod, *names):
    for n in names:
        monkeypatch.setattr(mod, n, getattr(mod, n))


def test_v4_defaults_are_the_committed_paths(monkeypatch):
    assert v4_loso.CFG == Path("configs/v4.yaml") and v4_loso.OUT == Path("results/v4")
    assert pivot_a_v4.CFG == Path("configs/v4.yaml")
    assert pivot_a_v4.OUT == Path("results/pivot_a_v4")
    assert pivot_a_v4.V4_CSV == Path("results/pivot_a_v4/v4_runs.csv")
    assert pivot_a_v4.SWEEP == Path("results/pivot_a_v4/sweep.csv")
    _restore(monkeypatch, pivot_a_v4, "CFG", "OUT", "V4_CSV", "SWEEP")
    pivot_a_v4.point_at(Path("configs/v4.yaml"), Path("results/pivot_a_v4"))
    assert pivot_a_v4.V4_CSV == Path("results/pivot_a_v4/v4_runs.csv")
    pivot_a_v4.point_at(Path("configs/pivot_a_v5.yaml"), Path("results/pivot_a_v5"))
    assert pivot_a_v4.V4_CSV == Path("results/pivot_a_v5/v5_runs.csv")
    assert pivot_a_v4.SWEEP == Path("results/pivot_a_v5/sweep.csv")


def test_select_writes_folds_only_into_named_config(tmp_path, monkeypatch):
    _restore(monkeypatch, sc3_loso, "CFG", "OUT", "GRID_CSV")
    spec = {
        "grid": [{"name": "a", "v4_epi_thr": 0.5}, {"name": "b", "v4_epi_thr": 1.0}],
        "folds": {},
    }
    cfg, out = tmp_path / "v5.yaml", tmp_path / "v5"
    out.mkdir()
    cfg.write_text(yaml.safe_dump(spec))
    rows = [
        {"scene_id": s, "method": m, "status": "ok", "gt": "10", "pred": str(p)}
        for s in ("s1", "s2", "s3")
        for m, p in (("a", 9), ("b", 5))
    ]
    with (out / "loso_grid.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    v4_before = Path("configs/v4.yaml").read_bytes()
    assert v4_loso.main(["select", "--config", str(cfg), "--out", str(out)]) == 0
    assert set(yaml.safe_load(cfg.read_text())["folds"]) == {"s1", "s2", "s3"}
    assert (out / "loso_folds.csv").exists()
    assert Path("configs/v4.yaml").read_bytes() == v4_before
