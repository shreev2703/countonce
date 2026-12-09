"""R4 ghost-sweep freeze rule and YAML block (no GPU, synthetic rows)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[1]
_spec = importlib.util.spec_from_file_location(
    "sweep_ghost_fuji", ROOT / "scripts" / "sweep_ghost_fuji.py"
)
assert _spec and _spec.loader
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)


def _rows(assoc, mode, mn, mv, errs, k=10):
    base = {"assoc": assoc, "hallucination": mode, "min_expected": mn, "max_views": mv,
            "side": "east", "k": k, "status": "ok", "gt": 10, "error": ""}  # fmt: skip
    return [
        {**base, "tree": f"T{i}", "pred": 10 + e, "abs_err": abs(e), "signed_err": e}
        for i, e in enumerate(errs)
    ]


def test_grid_is_the_r4_grid_plus_off_reference():
    s = sg.settings()
    assert s[0] == ("off", 2, 1) and len(s) == 1 + 2 * 3 * 2


def test_lowest_mae_wins_and_failed_rows_are_excluded():
    rows = (_rows("v2", "downweight", 2, 1, [5, 5]) + _rows("v2", "drop", 1, 1, [2, -2])
            + _rows("v2", "drop", 2, 2, [3, 3]) + _rows("v2", "off", 2, 1, [0, 0]))  # fmt: skip
    rows.append({**rows[0], "status": "failed", "abs_err": "", "signed_err": ""})
    key, s = sg.choose(rows, "v2")
    assert key == ("v2", "drop", 1, 1) and s["mae"] == 2 and s["bias"] == 0  # off is not a choice
    assert sg.summarize(rows)[("v2", "downweight", 2, 1)]["failed"] == 1


def test_ties_prefer_small_bias_then_downweight():
    rows = _rows("v2", "drop", 1, 1, [2, 2]) + _rows("v2", "drop", 2, 1, [2, -2])
    assert sg.choose(rows, "v2")[0] == ("v2", "drop", 2, 1)
    rows = _rows("v2", "drop", 1, 1, [2, -2]) + _rows("v2", "downweight", 3, 2, [-2, 2])
    assert sg.choose(rows, "v2")[0] == ("v2", "downweight", 3, 2)


def test_csv_string_rows_work():
    rows = [{k: str(v) for k, v in r.items()} for r in _rows("v2", "drop", 1, 1, [1, -3])]
    assert sg.choose(rows, "v2")[0] == ("v2", "drop", 1, 1)


def test_freeze_appends_and_replaces_r4_block(tmp_path):
    cfg = tmp_path / "tiled.yaml"
    cfg.write_text("# R3 header\ndetector: gdino\ntile_size: 0\nscore_threshold: 0.2\n")
    rows = (_rows("v2", "drop", 2, 1, [1, -1]) + _rows("sync", "downweight", 1, 2, [3, 3])
            + _rows("v2", "drop", 2, 1, [4, 4], k=5))  # fmt: skip
    sg.freeze(rows, cfg)
    sg.freeze(rows, cfg)  # rerun: the old R4 block is replaced, not duplicated
    text = cfg.read_text()
    assert text.count(sg.R4_MARKER) == 1 and text.startswith("# R3 header")
    assert "k=10 bias +0.00" in text
    y = yaml.safe_load(text)
    assert y["hallucination"] == "drop" and y["hallucination_min_expected"] == 2
    assert y["sync"] == {"hallucination": "downweight", "hallucination_min_expected": 1,
                         "hallucination_max_views": 2}  # fmt: skip
    assert y["tile_size"] == 0


def test_missing_frozen_r3_config_fails_fast(tmp_path):
    with pytest.raises(SystemExit):
        sg.load_frozen_detector(tmp_path / "nope.yaml")
