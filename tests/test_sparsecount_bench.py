"""A11 SparseCount package: loaders, metrics vs hand values, schema, evaluate CLI, fresh clone."""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from bench.sparsecount import baselines, evaluate, loaders, submission
from bench.sparsecount import metrics as scm

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "sparsecount"


def _sub(preds: dict, **kw):
    return submission.parse(
        {"schema_version": submission.SCHEMA_VERSION, "method": "t", "predictions": preds, **kw}
    )


def test_metrics_match_hand_computed_values():
    # pred 12,15,4 vs gt 10,20,4: pct 20%, 25%, 0% -> MAPE 15; signed +2,-5,0 -> -1; MAE 7/3
    m = scm.summarize([12, 15, 4], [10, 20, 4], n_boot=200)
    assert m["mape"] == pytest.approx(15.0)
    assert m["signed_error"] == pytest.approx(-1.0)
    assert m["mae"] == pytest.approx(7 / 3)
    assert m["mape_ci"]["low"] <= 15.0 <= m["mape_ci"]["high"]
    d = scm.per_domain(["a", "a", "b"], [12, 15, 4], [10, 20, 4], n_boot=200)
    assert d["a"]["mape"] == pytest.approx(22.5)
    assert d["a"]["signed_error"] == pytest.approx(-1.5)
    assert d["a"]["mae"] == pytest.approx(3.5)
    assert d["b"]["mape"] == pytest.approx(0.0)


def test_zero_gt_scene_excluded_from_mape_only():
    m = scm.summarize([3, 5], [0, 10], n_boot=100)
    assert m["mape"] == pytest.approx(50.0)
    assert m["mae"] == pytest.approx(4.0)


def test_evaluate_fixture_in_process():
    reg = loaders.load_registry(FIX / "registry.csv")
    res = evaluate.evaluate(submission.load(FIX / "dummy_submission.json"), reg, n_boot=100)
    assert res["n_scenes_scored"] == res["n_scenes_expected"] == 3  # val scene not required
    assert res["overall"]["mape"] == pytest.approx(15.0)
    assert set(res["per_domain"]) == {"toy:alpha", "toy:beta"}


def test_bad_submissions_fail_clearly(tmp_path):
    reg = loaders.load_registry(FIX / "registry.csv")
    with pytest.raises(submission.SubmissionError, match="lacks 1 of 3 test scenes"):
        evaluate.evaluate(_sub({"fx_a": {"count": 1}, "fx_b": {"count": 1}}), reg)
    with pytest.raises(submission.SubmissionError, match="not in the benchmark"):
        evaluate.evaluate(_sub({"nope": {"count": 1}}), reg)
    with pytest.raises(submission.SubmissionError, match="count"):
        _sub({"fx_a": {"count": -1}})
    with pytest.raises(submission.SubmissionError, match="schema_version"):
        submission.parse(
            {"schema_version": "v0", "method": "t", "predictions": {"a": {"count": 1}}}
        )
    with pytest.raises(submission.SubmissionError, match="interval"):
        _sub({"fx_a": {"count": 1, "interval": [5, 2]}})
    p = tmp_path / "bad.json"
    p.write_text("{not json")
    with pytest.raises(submission.SubmissionError, match="not valid JSON"):
        submission.load(p)
    # partial is explicit opt-in
    res = evaluate.evaluate(_sub({"fx_a": {"count": 10}}), reg, allow_partial=True, n_boot=50)
    assert res["n_scenes_scored"] == 1 and res["n_scenes_expected"] == 3


def test_cli_bad_submission_exit_code(tmp_path, capsys):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"schema_version": submission.SCHEMA_VERSION, "method": "x"}))
    rc = evaluate.main([str(p), "--registry", str(FIX / "registry.csv")])
    assert rc == 2
    assert "predictions" in capsys.readouterr().err


def test_schema_file_in_sync():
    on_disk = json.loads(submission.SCHEMA_PATH.read_text())
    assert on_disk == json.loads(json.dumps(submission.json_schema()))
    assert on_disk["properties"]["schema_version"]


def test_synth_loader_uses_frozen_manifest():
    scenes = loaders.load_synth()
    assert len(scenes) == 504
    assert {s.split for s in scenes} == {"train", "val", "test"}
    with open(loaders.SYNTH_MANIFEST, newline="") as fh:
        splits = {r["scene_id"]: r["split"] for r in csv.DictReader(fh)}
    assert all(splits[s.scene_id] == s.split and s.gt > 0 for s in scenes)


def test_fruitnerf_loader_never_fuji():
    scenes = loaders.load_fruitnerf()
    assert len(scenes) == 9 and all(s.split == "test" for s in scenes)
    assert not any("fuji" in s.scene_id.lower() or "fuji" in s.domain for s in scenes)
    assert {s.scene_id: s.gt for s in scenes}["fruitnerf_real_tree_01"] == 179


def test_own_loader_skips_when_absent_and_reads_gt_json(tmp_path):
    assert loaders.load_own(tmp_path / "missing") == []
    d = tmp_path / "scenes" / "shelf_1"
    d.mkdir(parents=True)
    (d / "gt.json").write_text(json.dumps({"count": 5, "domain": "shelf"}))
    bad = tmp_path / "scenes" / "broken"
    bad.mkdir()
    (bad / "gt.json").write_text("{}")
    (tmp_path / "scenes" / "no_gt").mkdir()
    [s] = loaders.load_own(tmp_path / "scenes")
    assert (s.scene_id, s.domain, s.split, s.gt) == ("shelf_1", "own:shelf", "test", 5.0)


def test_committed_baselines_score():
    reg = loaders.load_synth() + loaders.load_fruitnerf()
    files = sorted(baselines.OUT_DIR.glob("*.json"))
    assert {f.stem for f in files} >= {"baseline-sum", "baseline-max", "baseline-median"}
    for f in files:
        res = evaluate.evaluate(submission.load(f), reg, allow_partial=True, n_boot=50)
        assert res["n_scenes_scored"] == 9  # FruitNeRF only; Synth omitted (no cached detections)


def _run(clone: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "bench.sparsecount.evaluate", *args],
        cwd=clone,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(clone)},
    )


def test_fresh_clone_scores_dummy_submission_in_one_command(tmp_path):
    clone = tmp_path / "clone"
    shutil.copytree(ROOT / "bench", clone / "bench", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "configs" / "sparsecount", clone / "configs" / "sparsecount")
    shutil.copytree(FIX, clone / "tests" / "fixtures" / "sparsecount")
    assert not (clone / "data").exists()
    r = _run(
        clone,
        "tests/fixtures/sparsecount/dummy_submission.json",
        "--registry",
        "tests/fixtures/sparsecount/registry.csv",
        "--n-boot",
        "100",
    )
    assert r.returncode == 0, r.stderr
    assert "ALL" in r.stdout and "15.0" in r.stdout
    # the real registry also works without data/: a perfect submission scores on the test split
    reg = loaders.load_synth() + loaders.load_fruitnerf()
    perfect = {
        "schema_version": submission.SCHEMA_VERSION,
        "method": "oracle",
        "predictions": {s.scene_id: {"count": s.gt} for s in reg if s.split == "test"},
    }
    (clone / "oracle.json").write_text(json.dumps(perfect))
    r = _run(clone, "oracle.json", "--n-boot", "50")
    assert r.returncode == 0, r.stderr
    assert "scored 79/79" in r.stdout
