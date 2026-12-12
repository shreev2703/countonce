"""scripts/capture_splits.py: frozen by-physical-scene splits and G-C readiness."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("capture_splits", ROOT / "scripts/capture_splits.py")
cs = importlib.util.module_from_spec(spec)
sys.modules["capture_splits"] = cs
spec.loader.exec_module(cs)

DOMAINS = ["bike_racks", "furniture", "retail_shelf", "fruit_trees", "small_parts"]


def make_scenes(root: Path, n_per_domain: int = 6, zero: int = 3) -> None:
    k = 0
    for dom in DOMAINS:
        for i in range(n_per_domain):
            sid = f"{dom}_{i}"
            is_zero = k < zero
            gt = {
                "count": 0 if is_zero else 5 + i,
                "domain": dom,
                "zero_target": is_zero,
                "physical_scene": f"{dom}_{i // 2}",  # pairs of captures share a place
            }
            (root / sid).mkdir(parents=True)
            (root / sid / "gt.json").write_text(json.dumps(gt))
            k += 1


def test_freeze_by_physical_scene_and_domain(tmp_path):
    make_scenes(tmp_path / "s")
    man = tmp_path / "m.json"
    cs.freeze(tmp_path / "s", man)
    splits = json.loads(man.read_text())["splits"]
    assert len(splits) == 30
    for dom in DOMAINS:
        for j in range(3):  # a place never spans splits
            assert len({splits[f"{dom}_{2 * j}"], splits[f"{dom}_{2 * j + 1}"]}) == 1
        assert "test" in {sp for sid, sp in splits.items() if sid.startswith(dom)}
    written = json.loads((tmp_path / "s/bike_racks_0/gt.json").read_text())["split"]
    assert written == splits["bike_racks_0"]
    assert cs.verify(tmp_path / "s", man) == []


def test_freeze_is_deterministic_and_refuses_overwrite(tmp_path):
    make_scenes(tmp_path / "a")
    make_scenes(tmp_path / "b")
    da = cs.freeze(tmp_path / "a", tmp_path / "ma.json")
    db = cs.freeze(tmp_path / "b", tmp_path / "mb.json")
    assert da["splits"] == db["splits"]
    with pytest.raises(cs.SplitError, match="frozen"):
        cs.freeze(tmp_path / "a", tmp_path / "ma.json")


def test_verify_detects_drift_and_late_scene(tmp_path):
    make_scenes(tmp_path / "s")
    man = tmp_path / "m.json"
    cs.freeze(tmp_path / "s", man)
    p = tmp_path / "s/bike_racks_0/gt.json"
    gt = json.loads(p.read_text())
    gt["split"] = "train" if gt["split"] != "train" else "test"
    p.write_text(json.dumps(gt))
    (tmp_path / "s/late").mkdir()
    (tmp_path / "s/late/gt.json").write_text(
        json.dumps({"count": 1, "domain": "furniture", "physical_scene": "late"})
    )
    probs = cs.verify(tmp_path / "s", man)
    assert any("bike_racks_0" in x for x in probs)
    assert any("late" in x and "after the freeze" in x for x in probs)


def test_mixed_domain_physical_scene_rejected(tmp_path):
    for sid, dom in [("a", "furniture"), ("b", "bike_racks")]:
        (tmp_path / sid).mkdir()
        (tmp_path / sid / "gt.json").write_text(
            json.dumps({"count": 1, "domain": dom, "physical_scene": "same"})
        )
    with pytest.raises(cs.SplitError, match="one domain"):
        cs.freeze(tmp_path, tmp_path / "m.json")


def test_readiness_thresholds(tmp_path):
    make_scenes(tmp_path / "s", n_per_domain=5, zero=3)
    r = cs.readiness(cs.load_scenes(tmp_path / "s"))
    assert r["ready"] and r["n_scenes"] == 25 and r["n_domains"] == 5
    make_scenes(tmp_path / "t", n_per_domain=4, zero=2)
    r = cs.readiness(cs.load_scenes(tmp_path / "t"))
    assert not r["ready"]
    assert not r["checks"][">=25 scenes"] and not r["checks"][">=3 zero-target"]


def test_score_hand_computed():
    scenes = {
        "a": {"count": 10, "split": "test"},
        "b": {"count": 20, "split": "test"},
        "z": {"count": 0, "split": "test"},
        "t": {"count": 5, "split": "train"},
    }
    rows = [
        {"scene_id": "a", "method": "m", "pred": "11", "low": "9", "high": "12"},
        {"scene_id": "b", "method": "m", "pred": "15", "low": "16", "high": "18"},
        {"scene_id": "z", "method": "m", "pred": "2", "low": "", "high": ""},
        {"scene_id": "t", "method": "m", "pred": "99", "low": "", "high": ""},
    ]
    m = cs.score(scenes, rows, error_target_pct=20)["m"]
    assert m["n"] == 3  # train scene excluded
    assert m["mape_pct"] == pytest.approx((10 + 25) / 2)
    assert m["within10_pct"] == pytest.approx(50.0)
    assert m["zero_false_count_mean"] == 2.0
    assert m["range_coverage"] == pytest.approx(0.5)
    assert m["meets_error_target"] is True


def test_cli_gate_and_freeze(tmp_path, capsys):
    missing = ["--scenes", str(tmp_path / "none"), "--manifest", str(tmp_path / "m")]
    assert cs.main(["freeze", *missing]) == 2
    make_scenes(tmp_path / "s")
    base = ["--scenes", str(tmp_path / "s"), "--manifest", str(tmp_path / "m.json")]
    assert cs.main(["freeze", *base]) == 0
    assert cs.main(["verify", *base]) == 0
    pred = tmp_path / "p.csv"
    with open(pred, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scene_id", "method", "pred"])
        w.writerow(["bike_racks_0", "sum", "7"])
    assert cs.main(["gate", "--scenes", str(tmp_path / "s"), "--predictions", str(pred)]) == 0
    assert '"ready": true' in capsys.readouterr().out
