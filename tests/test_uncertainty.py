"""A6: triangulation angle, view-sphere coverage, per-object fields and schema compatibility."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_triangulate_v4 import lifted_scene, make_recon, objects  # noqa: E402

from countonce import schemas  # noqa: E402
from countonce.export.writers import to_markers, to_result  # noqa: E402
from countonce.merge.triangulate import V4Associator, V4Config  # noqa: E402
from countonce.types import CountResult, Instance, Interval, ModelVersions  # noqa: E402
from countonce.uncertainty import (  # noqa: E402
    annotate,
    camera_centers,
    coverage,
    triangulation_angle_deg,
)

Z = [0.0, 0.0, 1.0]


def look_at_ext(c, target=(0.0, 0.0, 0.0)):
    c, target = np.asarray(c, float), np.asarray(target, float)
    z = (target - c) / np.linalg.norm(target - c)
    x = np.cross(z, [0.0, 0.0, 1.0] if abs(z[2]) < 0.99 else [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    r = np.stack([x, y, z])
    return np.hstack([r, (-r @ c)[:, None]])


def ring(n, elev_deg, radius=5.0, start=0.0):
    out = []
    for k in range(n):
        a, e = np.deg2rad(start + 360.0 * k / n), np.deg2rad(elev_deg)
        out.append(
            [radius * np.cos(a) * np.cos(e), radius * np.sin(a) * np.cos(e), radius * np.sin(e)]
        )
    return np.array(out)


def test_camera_centers_roundtrip():
    c = ring(5, 20)
    ext = np.array([look_at_ext(x) for x in c])
    np.testing.assert_allclose(camera_centers(ext), c, atol=1e-9)


@pytest.mark.parametrize("deg", [10.0, 45.0, 90.0, 180.0])
def test_triangulation_angle_known(deg):
    a = np.deg2rad(deg / 2)
    centers = np.array(
        [[5 * np.sin(a), -5 * np.cos(a), 0.0], [-5 * np.sin(a), -5 * np.cos(a), 0.0]]
    )
    assert triangulation_angle_deg([0, 0, 0], centers) == pytest.approx(deg, abs=1e-6)


def test_triangulation_angle_needs_two_views():
    assert triangulation_angle_deg([0, 0, 0], np.array([[1.0, 0, 0]])) is None


def test_coverage_full_set_is_full():
    pts = np.vstack([ring(8, e, start=10) for e in (-60, 0, 60)])
    cov = coverage(pts, [0, 0, 0], Z)
    assert cov["score"] == 1.0 and cov["bins_hit"] == 24 and cov["n_cameras"] == 24


def test_coverage_single_ring_is_one_third():
    cov = coverage(ring(8, 0, start=10), [0, 0, 0], Z)
    assert cov["score"] == pytest.approx(8 / 24)


def test_coverage_half_circle_arc():
    arc = ring(16, 0, start=5)[:8]  # azimuth 5..160 deg -> 4 of 8 sectors
    cov = coverage(arc, [0, 0, 0], Z)
    assert cov["bins_hit"] == 4 and cov["score"] == pytest.approx(4 / 24)


def test_coverage_invariant_to_scale_and_shift():
    pts = ring(8, 30)
    a = coverage(pts, [0, 0, 0], Z)["score"]
    assert coverage(pts * 100 + 7, [7, 7, 7], Z)["score"] == a


def _inst(i, xyz, members):
    return Instance(
        id=i, xyz=np.array(xyz, float), size=0.2, members=members, n_views=len(members), conf=0.5
    )


def test_annotate_sets_angles_and_coverage():
    ext = np.array([look_at_ext(x) for x in ring(4, 0)])  # azimuth 0, 90, 180, 270
    two = _inst(0, [0, 0, 0], ["0:0", "2:0"])  # opposite cameras
    adj = _inst(1, [0, 0, 0], ["0:1", "1:0"])  # 90 deg apart
    one = _inst(2, [0, 0, 0], ["3:0"])
    cov = annotate([two, adj, one], ext)
    assert two.tri_angle_deg == pytest.approx(180.0)
    assert adj.tri_angle_deg == pytest.approx(90.0)
    assert one.tri_angle_deg is None
    assert cov is not None and cov["score"] == pytest.approx(4 / 24)
    assert annotate([], ext) is None and annotate([two], None) is None


def test_v4_sets_reproj_err_and_seen_once():
    recon = make_recon(6)
    lifted, _ = lifted_scene(recon, objects(6, seed=3), 0.25)
    res = V4Associator(V4Config(use_appearance=False)).associate(lifted, recon)
    assert res.instances
    for inst in res.instances:
        if inst.n_views >= 2:
            assert inst.seen_once is False
            assert inst.reproj_err_rel is not None and inst.reproj_err_rel >= 0.0
        else:
            assert inst.seen_once is True and inst.reproj_err_rel is None


def _result(coverage_dict=None):
    inst = _inst(0, [0, 0, 0], ["0:0"])
    inst.tri_angle_deg, inst.reproj_err_rel, inst.seen_once = 33.0, 0.05, False
    return CountResult(
        prompt="x",
        count=1,
        interval=Interval(1, 1, 0.9, "sensitivity"),
        model_versions=ModelVersions("d", "b", "v4"),
        input_hash="h",
        instances=[inst],
        coverage=coverage_dict,
    )


def test_writers_export_fields():
    cov = {"score": 0.5, "n_azimuth": 8, "n_elevation": 3, "bins_hit": 12, "n_cameras": 9}
    out = to_result(_result(cov)).model_dump(mode="json")
    i = out["instances"][0]
    assert (i["tri_angle_deg"], i["reproj_err_rel"], i["seen_once"]) == (33.0, 0.05, False)
    assert out["coverage"] == cov
    m = to_markers(to_result(_result(cov))).model_dump(mode="json")["markers"][0]
    assert m["tri_angle_deg"] == 33.0 and m["seen_once"] is False
    assert to_result(_result()).model_dump(mode="json")["coverage"] is None


FIXTURES = sorted((Path(__file__).parent / "fixtures" / "schemas").glob("v*"))


@pytest.mark.parametrize("vdir", FIXTURES, ids=lambda p: p.name)
def test_older_result_files_still_load_with_defaults(vdir):
    res = schemas.load_result(json.loads((vdir / "result.json").read_text()))
    assert res.schema_version == schemas.CURRENT_VERSION
    if vdir.name != "v1.2":
        assert res.coverage is None
        assert all(i.tri_angle_deg is None and i.reproj_err_rel is None for i in res.instances)
        assert not any(i.seen_once for i in res.instances)


def test_unknown_version_gives_clear_error():
    raw = json.loads((FIXTURES[-1] / "result.json").read_text())
    raw["schema_version"] = "9.9"
    with pytest.raises(ValueError, match="unsupported schema_version '9.9'"):
        schemas.load_result(raw)
    raw.pop("schema_version")
    with pytest.raises(ValueError, match="missing schema_version"):
        schemas.load_result(raw)
