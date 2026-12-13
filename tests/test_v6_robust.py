"""Association v6 (countonce/merge/v6.py) and its numerical core (countonce/merge/robust.py).

Deterministic CPU tests on the synthetic arc scenes of test_triangulate_v4. Pose noise is a
per-camera rotation about the camera centre (common mode, like VGGT's ~2.4 deg error on the
FruitNeRF apple tree, docs/K20_DIAGNOSIS.md). Objects are 0.12 units across with >= 0.45
spacing, about the real tree's 4-diameter nearest-neighbour gap.
"""

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
from test_triangulate_v4 import lifted_scene, make_recon, objects  # noqa: E402

from countonce.config import Config  # noqa: E402
from countonce.merge import robust  # noqa: E402
from countonce.merge.base import Associator  # noqa: E402
from countonce.merge.triangulate import V4Associator, V4Config, _Cams  # noqa: E402
from countonce.merge.v6 import V6Associator, V6Config  # noqa: E402
from countonce.pipeline import _make_associator  # noqa: E402

OBJ = 0.12
OFF = {"refine_poses": False, "gate_mode": "fixed", "robust": "none"}


def perturb(recon, deg, seed):
    """Rotate each camera about its own centre by N(0, deg) around a random axis."""
    rng = np.random.default_rng(seed)
    ext = recon.extrinsics.copy()
    for v in range(len(ext)):
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        dr = Rotation.from_rotvec(ax * np.deg2rad(rng.normal(0, deg))).as_matrix()
        ext[v, :, :3] = dr @ ext[v, :, :3]
        ext[v, :, 3] = dr @ ext[v, :, 3]
    return replace(recon, extrinsics=ext)


def scene(k, n_obj=30, seed=0, deg=0.0, obj=OBJ, scale=1.0):
    rc = make_recon(k, scale=scale)
    lifted, truth = lifted_scene(rc, objects(n_obj, seed, scale=scale), obj * scale, 0.5, seed)
    return lifted, truth, perturb(rc, deg, seed + 100) if deg else rc


def v4(lifted, recon):
    return V4Associator(V4Config(use_appearance=False)).associate(lifted, recon)


def v6(lifted, recon, **kw):
    return V6Associator(V6Config(use_appearance=False, **kw)).associate(lifted, recon)


def members(res):
    return sorted(tuple(i.members) for i in res.instances)


# ---------------------------------------------------------------- noise model
def test_dof_factor():
    assert robust.dof_factor(2) == pytest.approx(0.5)
    assert robust.dof_factor(20) == pytest.approx(math.sqrt(37 / 40))
    assert robust.dof_factor(1) == 1.0


def test_truncated_rayleigh_mle_recovers_sigma_where_the_median_does_not():
    rng = np.random.default_rng(0)
    sigma, trunc = 0.3, 0.5
    n_boxes = rng.integers(3, 12, 20000)
    c = np.array([robust.dof_factor(int(n)) for n in n_boxes])
    r = rng.rayleigh(sigma * c)
    keep = r <= trunc  # a fixed-gate association never accepts more
    est = robust.rayleigh_sigma_mle(r[keep], c[keep], truncation=trunc)
    assert est == pytest.approx(sigma, rel=0.03)
    naive = float(np.median(r[keep])) / math.sqrt(2 * math.log(2))
    assert naive < 0.85 * sigma  # the truncation bias the MLE removes


def test_mle_closed_form_and_degenerate_inputs():
    r = np.array([0.1, 0.2, 0.3])
    assert robust.rayleigh_sigma_mle(r) == pytest.approx(math.sqrt(np.mean(r**2) / 2))
    assert robust.rayleigh_sigma_mle([0.1]) is None
    assert robust.rayleigh_sigma_mle([np.inf, np.nan, 0.2, 0.9], truncation=0.5) is None


def test_quantile_is_a_false_refusal_rate():
    rng = np.random.default_rng(1)
    q = robust.rayleigh_quantile(0.2, 0.01)
    assert q == pytest.approx(0.2 * math.sqrt(-2 * math.log(0.01)))
    assert np.mean(rng.rayleigh(0.2, 200000) > q) == pytest.approx(0.01, abs=0.001)
    with pytest.raises(ValueError):
        robust.rayleigh_quantile(0.2, 1.0)


def test_shrinkage_moves_toward_scene_value():
    assert robust.shrink_sigma(None, 0, 0.2, 10) == 0.2
    s = robust.shrink_sigma(0.4, 10, 0.2, 10)
    assert 0.2 < s < 0.4 and s == pytest.approx(math.sqrt(0.4 * 0.2))


# ---------------------------------------------------------------- MSAC
def _track_arrays(cams, pts_view, views, size=10.0):
    v = np.array(views)
    uv = []
    for p, vi in zip(pts_view, views, strict=True):
        proj, _ = cams.project(np.asarray(p)[None], vi)
        uv.append(proj[0])
    uv = np.array(uv)
    rays = np.stack([cams.ray(vi, u) for vi, u in zip(views, uv, strict=True)])
    n = len(views)
    return (cams.centre[v], rays, cams.r[v], cams.t[v], cams.k[v], uv, np.full(n, size))


def test_msac_ejects_two_foreign_boxes_that_veto_v4s_max_rule():
    recon = make_recon(8)
    cams = _Cams(recon)
    a = np.array([0.05, 0.0, 0.0])
    b = a + np.array([0.15, 0.1, 0.0])  # another object, a few box sizes away
    pts = [a] * 6 + [b] * 2
    centre, ray, r, t, k, uv, size = _track_arrays(cams, pts, list(range(8)))
    gate = np.full(8, 0.5)
    fit = robust.msac_triangulate(centre, ray, r, t, k, uv, size, gate)
    assert fit.x is not None
    assert fit.inlier.tolist() == [True] * 6 + [False] * 2
    assert np.linalg.norm(fit.x - a) < 1e-6  # exact on the inliers
    assert fit.err[6:].min() > 0.5  # the max rule would refuse the whole track


def test_msac_is_deterministic_and_handles_tiny_inputs():
    recon = make_recon(14)
    cams = _Cams(recon)
    arrs = _track_arrays(cams, [np.zeros(3)] * 14, list(range(14)))
    g = np.full(14, 0.5)
    f1 = robust.msac_triangulate(*arrs, g, max_hypotheses=16)  # sampled hypotheses
    f2 = robust.msac_triangulate(*arrs, g, max_hypotheses=16)
    assert np.array_equal(f1.x, f2.x) and f1.n_inliers == 14
    one = robust.msac_triangulate(*(a[:1] for a in arrs), g[:1])
    assert one.x is None and one.n_inliers == 0


# ---------------------------------------------------------------- pose refinement
def test_refine_poses_removes_common_mode_rotation_error():
    """With correct tracks, a 1.5 deg per-camera error collapses to near-zero residual."""
    lifted, truth, noisy = scene(10, n_obj=25, deg=1.5)
    cams = _Cams(noisy)
    assoc = V6Associator(V6Config(use_appearance=False))
    _, dets = assoc._prepare(lifted, noisy, None)
    by_obj: dict[int, list[int]] = {}
    for i, d in enumerate(dets):
        by_obj.setdefault(truth[d.ld.det.id], []).append(i)
    tracks = [m for m in by_obj.values() if len(m) >= 3]
    x0 = []
    for m in tracks:
        x, _ = assoc._solve(cams, [dets[i] for i in m])
        x0.append(x)
    ref = robust.refine_poses(
        cams.r,
        cams.t,
        cams.k,
        tracks,
        np.array([d.view for d in dets]),
        np.stack([d.uv for d in dets]),
        np.array([d.size for d in dets]),
        np.stack(x0),
    )
    assert ref.cost_after < 0.01 * ref.cost_before
    assert ref.n_tracks == len(tracks) and ref.rot_deg.max() < 10


# ---------------------------------------------------------------- associator
def test_protocol_and_all_switches_off_is_v4():
    assert isinstance(V6Associator(), Associator)
    for seed in (0, 1):
        lifted, _, noisy = scene(10, seed=seed, deg=1.0, obj=0.25)
        assert members(v6(lifted, noisy, **OFF)) == members(v4(lifted, noisy))


@pytest.mark.parametrize("k", [2, 5, 10])
def test_exact_poses_give_exact_counts(k):
    lifted, _, recon = scene(k, n_obj=12)
    assert len(v6(lifted, recon).instances) == len(v4(lifted, recon).instances) == 12


def test_pose_noise_v6_removes_most_of_v4s_duplicates():
    """1 deg of pose noise at k=10: v4 over-counts by about 3x the truth, v6 is exact."""
    lifted, _, noisy = scene(10, deg=1.0)
    assoc = V6Associator(V6Config(use_appearance=False))
    n6 = len(assoc.associate(lifted, noisy).instances)
    n4 = len(v4(lifted, noisy).instances)
    assert n4 - 30 >= 60
    assert abs(n6 - 30) <= 0.1 * (n4 - 30)
    cal = assoc.last_calibration
    assert cal.refined and cal.refine_cost_ratio < 0.1
    assert cal.identifiable and cal.noise_floor is not None and cal.noise_floor <= 0.15


def test_order_and_scale_invariance():
    lifted, _, noisy = scene(6, n_obj=15, deg=1.0)
    ref = members(v6(lifted, noisy))
    assert members(v6(list(reversed(lifted)), noisy)) == ref
    big_l, _, big_r = scene(6, n_obj=15, deg=1.0, scale=50.0)
    assert len(v6(big_l, big_r).instances) == len(ref)


def test_motion_flags_need_identifiable_geometry():
    """Exact poses: displaced objects are flagged. Pose noise only: v4 flags most of a static
    scene, v6 refines the cameras and flags almost nothing."""
    k, n_obj = 10, 12
    recon = make_recon(k)
    pts = objects(n_obj, seed=1)
    d = np.array([0.6, 0.0, 0.8]) * 0.25
    lifted = []
    for v in range(k):
        p = pts.copy()
        if v % 2:
            p[:2] += d
        lifted += [ld for ld in lifted_scene(recon, p, 0.25)[0] if ld.det.frame_id == v]
    flagged = [i for i in v6(lifted, recon).instances if i.possibly_moving]
    assert flagged and len(flagged) <= 6

    lifted, _, noisy = scene(10, deg=1.0)
    f4 = sum(i.possibly_moving for i in v4(lifted, noisy).instances)
    f6 = sum(i.possibly_moving for i in v6(lifted, noisy).instances)
    assert f4 >= 30 and f6 <= 3


def test_config_wiring_reaches_the_associator():
    cfg = Config(assoc="v6", v6_gate_mode="fixed", v6_robust="none", v6_alpha=0.05)
    a = _make_associator(cfg, cfg.merge_k)
    assert isinstance(a, V6Associator)
    assert (a.cfg6.gate_mode, a.cfg6.robust, a.cfg6.alpha) == ("fixed", "none", 0.05)
    assert a.cfg6.refine_poses is True and a.cfg6.epi_thr == cfg.v4_epi_thr
    # defaults of the new fields leave every other associator untouched
    assert type(_make_associator(Config(assoc="v4"), 0.5)).__name__ == "V4Associator"


def test_calibration_record_is_json_ready():
    lifted, _, noisy = scene(6, n_obj=15, deg=1.0)
    a = V6Associator(V6Config(use_appearance=False))
    a.associate(lifted, noisy)
    d = a.last_calibration.as_dict()
    assert set(d) >= {"refined", "sigma_scene", "gate_median", "noise_floor", "identifiable"}
    assert all(isinstance(v, (bool, int, float, type(None))) for v in d.values())
