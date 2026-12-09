"""R3 freeze rule: the best train-split F1 replaces untiled GDINO-tiny only if it gains recall at
equal or better precision; the frozen YAML must load as Config keys."""

from __future__ import annotations

import pytest
import yaml

from bench import detector_sweep as ds
from countonce.config import Config


def _row(det, tiling, t, p, r, f):
    return {"detector": det, "tiling": tiling, "threshold": t, "precision": p, "recall": r,
            "f1": f}  # fmt: skip


BASE = _row("gdino-tiny", "off", 0.2, 0.30, 0.20, 0.24)


def _base_cfg(tmp_path):
    p = tmp_path / "fuji_core.yaml"
    p.write_text("score_threshold: 0.2\nmerge_k: 0.5\n")
    return p


def test_tiled_row_that_gains_recall_at_equal_precision_wins(tmp_path):
    win = _row("gdino-base", "960", 0.3, 0.30, 0.40, 0.34)
    row, kept, why = ds.choose([BASE, win, _row("owlv2", "off", 0.1, 0.1, 0.1, 0.1)], 0.2)
    assert row is win and not kept and "recall" in why
    out = tmp_path / "tiled.yaml"
    cfg = ds.freeze([BASE, win], out, _base_cfg(tmp_path))
    assert cfg["tile_size"] == 960 and cfg["score_threshold"] == 0.3 and cfg["merge_k"] == 0.5
    assert cfg["detector_options"] == {"model_id": "IDEA-Research/grounding-dino-base"}
    loaded = yaml.safe_load(out.read_text())
    assert loaded == cfg
    Config(**loaded)  # every key is a real Config field
    assert "Replaces the old default" in out.read_text()


def test_higher_f1_with_lower_precision_keeps_baseline(tmp_path):
    lossy = _row("gdino-tiny", "640", 0.1, 0.25, 0.40, 0.31)
    row, kept, why = ds.choose([BASE, lossy], 0.2)
    assert row is BASE and kept and "does not beat" in why
    out = tmp_path / "tiled.yaml"
    cfg = ds.freeze([BASE, lossy], out, _base_cfg(tmp_path))
    assert cfg["tile_size"] == 0 and cfg["score_threshold"] == 0.2
    assert "Kept the old default" in out.read_text()


def test_csv_strings_are_handled(tmp_path):
    rows = [{k: str(v) for k, v in r.items()} for r in
            (BASE, _row("gdino-tiny", "960", 0.2, 0.35, 0.25, 0.29))]  # fmt: skip
    row, kept, _ = ds.choose(rows, 0.2)
    assert not kept and row["tiling"] == "960"
    assert ds.freeze(rows, tmp_path / "t.yaml", _base_cfg(tmp_path))["tile_size"] == 960


def test_baseline_best_and_missing_baseline():
    assert ds.choose([BASE, _row("owlv2", "off", 0.2, 0.1, 0.1, 0.1)], 0.2)[1]
    with pytest.raises(ValueError):
        ds.choose([_row("owlv2", "off", 0.2, 0.1, 0.1, 0.1)], 0.2)


def test_nan_rows_are_ignored():
    nan = _row("owlv2", "640", 0.1, float("nan"), 0.0, float("nan"))
    assert ds.choose([BASE, nan], 0.2)[0] is BASE
