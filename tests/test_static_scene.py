"""A4 static-scene check: moved objects are flagged, static scenes are not, scale is irrelevant."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_pipeline import PlaneRecon, make_scene  # noqa: E402
from test_triangulate_v4 import lifted_scene, make_recon, objects  # noqa: E402

from countonce import pipeline  # noqa: E402
from countonce.config import Config  # noqa: E402
from countonce.detect.base import FakeDetector  # noqa: E402
from countonce.errors import ERROR_INFO, ErrorCode, MovingSceneError, is_retryable  # noqa: E402
from countonce.merge.triangulate import V4Associator, V4Config  # noqa: E402
from countonce.types import Instance  # noqa: E402
from countonce.warnings import MOVING_OBJECTS, WarningThresholds, moving_scene_check  # noqa: E402

OBJ = 0.25
DIR = np.array([0.6, 0.0, 0.8])


def associate(n_moved, disp=1.0, scale=1.0, n_views=10, n_obj=12):
    """Objects ``0..n_moved-1`` sit displaced by ``disp`` object sizes in every odd view."""
    recon = make_recon(n_views, scale=scale)
    pts = objects(n_obj, seed=1, scale=scale)
    lifted = []
    for v in range(n_views):
        p = pts.copy()
        if v % 2:
            p[:n_moved] += disp * OBJ * scale * DIR
        lifted += [ld for ld in lifted_scene(recon, p, OBJ * scale)[0] if ld.det.frame_id == v]
    return V4Associator(V4Config(use_appearance=False)).associate(lifted, recon)


def flagged(res):
    return sorted(i.id for i in res.instances if i.possibly_moving)


def test_static_scene_is_not_flagged():
    res = associate(0)
    assert len(res.instances) == 12
    assert flagged(res) == []


def test_object_displaced_in_half_the_views_is_flagged():
    res = associate(1)
    flagged_members = {m for i in res.instances if i.possibly_moving for m in i.members}
    assert flagged_members, "the displaced object must be flagged"
    assert {m.split(":")[1] for m in flagged_members} == {"0"}, "only the moved object"


@pytest.mark.parametrize("n_moved", [0, 1, 4])
@pytest.mark.parametrize("scale", [0.01, 100.0])
def test_flags_do_not_depend_on_scale(n_moved, scale):
    base, scaled = associate(n_moved), associate(n_moved, scale=scale)
    assert flagged(scaled) == flagged(base)
    assert len(scaled.instances) == len(base.instances)


def _inst(n, moving):
    return [
        Instance(
            id=i,
            xyz=np.zeros(3),
            size=1.0,
            members=[str(i)],
            n_views=2,
            conf=0.5,
            possibly_moving=i < moving,
        )
        for i in range(n)
    ]


def test_scene_rule_ok_warn_refuse():
    assert moving_scene_check(_inst(20, 2)) == (None, False)  # exactly 10%: not above
    warn, refuse = moving_scene_check(_inst(20, 3))
    assert warn is not None and warn["code"] == MOVING_OBJECTS and not refuse
    warn, refuse = moving_scene_check(_inst(20, 7))
    assert warn is not None and refuse
    assert "moved between photos" in warn["message"] and warn["fix"]


def test_scene_rule_needs_enough_objects_and_honours_overrides():
    assert moving_scene_check(_inst(4, 4)) == (None, False)
    th = WarningThresholds.from_overrides({"moving_refuse_fraction": 0.9})
    assert moving_scene_check(_inst(20, 7), th)[1] is False


def test_moving_scene_error_is_typed_and_permanent():
    err = MovingSceneError("7 of 20 objects moved", tip="Retake.")
    assert err.code is ErrorCode.ERR_MOVING_SCENE and err.tip == "Retake."
    assert not is_retryable(ErrorCode.ERR_MOVING_SCENE)
    assert ErrorCode.ERR_MOVING_SCENE in ERROR_INFO


@pytest.mark.parametrize(("mode", "raises"), [("refuse", True), ("warn", False), ("off", False)])
def test_pipeline_static_check_modes(tmp_path, monkeypatch, mode, raises):
    refusal = {"code": MOVING_OBJECTS, "message": "7 of 20 objects moved", "fix": "Retake."}
    monkeypatch.setattr(pipeline, "moving_scene_check", lambda *a, **k: (refusal, True))
    img_dir, script = make_scene(tmp_path)
    cfg = Config(
        out_dir=tmp_path / "out", cache_dir=tmp_path / "cache", max_frames=0, static_check=mode
    )
    args = (img_dir, "widgets", cfg)
    kw = {"detector": FakeDetector(script), "reconstructor": PlaneRecon()}
    if raises:
        with pytest.raises(MovingSceneError) as ei:
            pipeline.run(*args, **kw)
        assert ei.value.code is ErrorCode.ERR_MOVING_SCENE and ei.value.tip == "Retake."
    else:
        res = pipeline.run(*args, **kw)
        assert (MOVING_OBJECTS in {w["code"] for w in res.warnings}) == (mode == "warn")
