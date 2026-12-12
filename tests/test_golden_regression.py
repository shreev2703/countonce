"""Fast CPU golden regression: expected count range and result-schema stability.

Complements ``test_golden.py`` (exact pinned counts) by asserting a tolerant count band
(so a silent over/under-count fails every PR) and the exact public key set of
``result.json`` (so an accidental schema change is caught). Deterministic: seeded scene,
fake detector, fake plane reconstructor; no GPU, no network.
"""

import json

import pytest

from countonce import schemas
from countonce.config import Config
from countonce.detect.base import FakeDetector
from countonce.pipeline import run
from tests.test_golden import N_OBJECTS, seeded_scene
from tests.test_pipeline import PlaneRecon

COUNT_RANGE = (N_OBJECTS - 1, N_OBJECTS + 1)

RESULT_KEYS = {
    "cameras", "confidence_method", "config", "count", "coverage", "detection_status", "detections",
    "input_hash", "instances", "interval", "match_evidence", "model_versions",
    "negative_prompts", "oom_fallback_rung", "peak_vram_mb", "per_frame_counts", "prompt",
    "recon_cache_hit", "recon_cache_key", "reject_reasons", "schema_version", "timings",
    "warnings", "zero_count",
}  # fmt: skip
INSTANCE_KEYS = {
    "conf", "id", "members", "n_views", "possibly_moving", "reproj_err_rel", "seen_once",
    "size", "tri_angle_deg", "xyz",
}  # fmt: skip
INTERVAL_KEYS = {"high", "level", "low", "method", "n_calibration"}


def _run(tmp):
    img_dir, script = seeded_scene(tmp)
    cfg = Config(out_dir=tmp / "out", max_frames=0)
    return run(img_dir, "widgets", cfg, detector=FakeDetector(script), reconstructor=PlaneRecon())


@pytest.fixture(scope="module")
def golden_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("golden_regression")
    res = _run(tmp)
    return res, json.loads((tmp / "out" / "result.json").read_text())


@pytest.mark.golden
def test_count_within_expected_range(golden_run):
    res, _ = golden_run
    lo, hi = COUNT_RANGE
    assert lo <= res.count <= hi
    assert res.interval.low <= res.count <= res.interval.high
    assert len(res.instances) == res.count
    assert not res.zero_count


@pytest.mark.golden
def test_result_schema_is_stable(golden_run):
    _, raw = golden_run
    assert set(raw) == RESULT_KEYS
    # Pinned literal: a schema version bump must be a conscious change to this test.
    assert raw["schema_version"] == "1.2" == schemas.CURRENT_VERSION
    assert set(raw["interval"]) == INTERVAL_KEYS
    assert raw["instances"]
    assert all(set(i) == INSTANCE_KEYS for i in raw["instances"])
    assert schemas.load_result(raw).count == raw["count"]


@pytest.mark.golden
def test_run_is_deterministic(golden_run, tmp_path):
    res, _ = golden_run
    again = _run(tmp_path)
    assert again.count == res.count
    assert [[round(float(x), 6) for x in i.xyz] for i in again.instances] == [
        [round(float(x), 6) for x in i.xyz] for i in res.instances
    ]
