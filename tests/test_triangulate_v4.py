"""v4 triangulated association (countonce/merge/triangulate.py, docs/K20_DIAGNOSIS.md)."""

import numpy as np
import pytest

from countonce.config import Config
from countonce.merge.base import Associator
from countonce.merge.triangulate import FALLBACK_FLAG, V4Associator, V4Config
from countonce.pipeline import _make_associator
from countonce.types import Detection, LiftedDetection, Recon

H, W, F = 240, 320, 300.0


def look_at(centre, target=(0.0, 0.0, 0.0)):
    z = np.asarray(target, float) - centre
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    r = np.stack([x, y, z])  # world -> camera
    return r, -r @ centre


def make_recon(n_views, radius=6.0, scale=1.0):
    """Cameras on a tilted arc around the origin (distinct baselines, not collinear)."""
    ext, ks = [], []
    for v in range(n_views):
        ang = np.deg2rad(-50 + 100 * v / max(n_views - 1, 1))
        elev = np.deg2rad(8 + 10 * np.sin(3 * v))
        c = (
            radius
            * scale
            * np.array([np.sin(ang) * np.cos(elev), -np.cos(ang) * np.cos(elev), np.sin(elev)])
        )
        r, t = look_at(c)
        ext.append(np.hstack([r, t[:, None]]))
        ks.append([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
    n = n_views
    return Recon(
        backbone="vggt",
        intrinsics=np.array(ks),
        extrinsics=np.array(ext),
        depth=np.full((n, H, W), radius * scale),
        depth_conf=np.ones((n, H, W)),
        world_points=np.zeros((n, H, W, 3)),
        world_points_conf=np.ones((n, H, W)),
    )


def objects(n_obj, seed, scale=1.0):
    rng = np.random.default_rng(seed)
    pts: list[np.ndarray] = []
    while len(pts) < n_obj:
        p = rng.uniform([-1.2, -1.2, -0.8], [1.2, 1.2, 0.8])
        if all(np.linalg.norm(p - q) > 0.45 for q in pts):
            pts.append(p)
    return np.array(pts) * scale


def lifted_scene(recon, pts, obj_size, depth_error=0.0, seed=0):
    """One box per visible object per view; xyz is the (optionally wrongly lifted) fallback."""
    rng = np.random.default_rng(seed)
    out, truth = [], {}
    for v in range(recon.n_views):
        r, t = recon.extrinsics[v, :, :3], recon.extrinsics[v, :, 3]
        for o, p in enumerate(pts):
            cam = r @ p + t
            uv = (recon.intrinsics[v] @ cam)[:2] / cam[2]
            half = obj_size * F / cam[2] / 2
            if not (half < uv[0] < W - half and half < uv[1] < H - half):
                continue
            did = f"{v}:{o}"
            box = np.array([uv[0] - half, uv[1] - half, uv[0] + half, uv[1] + half])
            lift = p + rng.normal(0, depth_error * obj_size, 3) if depth_error else p
            out.append(
                LiftedDetection(
                    det=Detection(id=did, frame_id=v, score=0.9, box_xyxy=box),
                    xyz=lift,
                    size=obj_size,
                    lift_conf=0.9,
                )
            )
            truth[did] = o
    return out, truth


def count(recon, lifted, **kw):
    cfg = V4Config(use_appearance=False, **kw)
    return len(V4Associator(cfg).associate(lifted, recon).instances)


@pytest.mark.parametrize(("n_views", "n_obj"), [(2, 4), (5, 12), (20, 12)])
def test_exact_counts_known_cameras(n_views, n_obj):
    recon = make_recon(n_views)
    pts = objects(n_obj, seed=1)
    lifted, truth = lifted_scene(recon, pts, 0.25)
    res = V4Associator(V4Config(use_appearance=False)).associate(lifted, recon)
    assert len(res.instances) == len(set(truth.values()))
    for inst in res.instances:  # pure: one ground-truth object per instance
        assert len({truth[m] for m in inst.members}) == 1


def test_wrong_depth_does_not_change_count():
    """The K20 failure: v4 ignores lifted depth wherever two views decide."""
    recon = make_recon(10)
    pts = objects(12, seed=2)
    good, _ = lifted_scene(recon, pts, 0.25)
    bad, _ = lifted_scene(recon, pts, 0.25, depth_error=6.0, seed=3)
    assert count(recon, bad) == count(recon, good)


def test_one_view_never_merges_with_itself():
    recon = make_recon(3)
    pts = objects(6, seed=4)
    lifted, _ = lifted_scene(recon, pts, 0.25)
    first = lifted[0]
    twin = LiftedDetection(  # a coincident second box in the same view
        det=Detection(
            id="0:dup", frame_id=first.det.frame_id, score=0.8, box_xyxy=first.det.box_xyxy.copy()
        ),
        xyz=first.xyz,
        size=0.25,
        lift_conf=0.9,
    )
    res = V4Associator(V4Config(use_appearance=False)).associate([*lifted, twin], recon)
    for inst in res.instances:
        frames = [m.split(":")[0] for m in inst.members]
        assert len(frames) == len(set(frames))
    in_view = [d for d in [*lifted, twin] if d.det.frame_id == first.det.frame_id]
    assert len(res.instances) >= len(in_view)


def test_k20_not_worse_than_k10_noise_free():
    pts = objects(14, seed=5)
    errs = {}
    for k in (10, 20):
        recon = make_recon(k)
        lifted, truth = lifted_scene(recon, pts, 0.25)
        errs[k] = abs(count(recon, lifted) - len(set(truth.values())))
    assert errs[20] <= errs[10]


@pytest.mark.parametrize("scale", [0.01, 100.0])
def test_scale_invariance(scale):
    pts = objects(12, seed=6)
    base_recon = make_recon(8)
    base, _ = lifted_scene(base_recon, pts, 0.25)
    recon = make_recon(8, scale=scale)
    scaled, _ = lifted_scene(recon, pts * scale, 0.25 * scale)
    assert count(recon, scaled) == count(base_recon, base)


def test_single_view_boxes_fall_back_and_are_flagged():
    recon = make_recon(2)
    lifted, _ = lifted_scene(recon, objects(3, seed=7), 0.25)
    only0 = [d for d in lifted if d.det.frame_id == 0]  # nothing to triangulate against
    res = V4Associator(V4Config(use_appearance=False)).associate(only0, recon)
    assert len(res.instances) == len(only0)
    assert set(res.instance_flags.values()) == {FALLBACK_FLAG}
    assert all(i.conf <= 0.5 for i in res.instances)
    both = V4Associator(V4Config(use_appearance=False)).associate(lifted, recon)
    assert not both.instance_flags


def test_unliftable_single_box_is_rejected():
    recon = make_recon(2)
    lifted, _ = lifted_scene(recon, objects(2, seed=8), 0.25)
    one = [lifted[0]]
    one[0].xyz, one[0].fail_reason = None, "low_conf"
    res = V4Associator(V4Config(use_appearance=False)).associate(one, recon)
    assert not res.instances and res.detection_status[one[0].det.id] == "rejected"


def test_appearance_feature_path_runs_and_stays_pure():
    class Fake:
        def extract(self, frame, dets):
            return np.array(
                [[1.0, 0.0] if int(d.id.split(":")[1]) % 2 == 0 else [0.0, 1.0] for d in dets]
            )

    recon = make_recon(2)
    lifted, truth = lifted_scene(recon, objects(4, seed=9), 0.25)
    res = V4Associator(V4Config(), Fake()).associate(lifted, recon)
    for inst in res.instances:
        assert len({truth[m] for m in inst.members}) == 1


def test_protocol_and_config_wiring():
    assert isinstance(V4Associator(), Associator)
    a = _make_associator(Config(assoc="v4", appearance=False), 0.5)
    assert a.name == "v4"
    out = _make_associator(Config(assoc="v4", v4_epi_thr=0.4, appearance=False), 1.0)
    assert out.config.epi_thr == pytest.approx(0.8)


def test_v4_config_and_alias_declare_grid_before_folds():
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[1] / "configs"
    spec = yaml.safe_load((root / "v4.yaml").read_text())
    assert (root / "pivot_a_v4.yaml").read_text() == (root / "v4.yaml").read_text()
    names = [c["name"] for c in spec["grid"]]
    assert len(names) == len(set(names)) and spec["fixed"]["assoc"] == "v4"
    for cell in spec["grid"]:  # every grid key is a real Config field
        Config(**{**spec["fixed"], **{k: v for k, v in cell.items() if k != "name"}})
    if spec.get("folds"):
        assert all(f["cell"] in names for f in spec["folds"].values())


def _outlier_track():
    """One object seen in 6 views, one box shifted 12 px: a pose-noisy box on a single track."""
    recon = make_recon(6)
    lifted, _ = lifted_scene(recon, objects(1, seed=1), 0.25)
    box = lifted[2].det.box_xyxy.copy()
    box[[0, 2]] += 12
    lifted[2] = LiftedDetection(
        det=Detection(
            id=lifted[2].det.id, frame_id=lifted[2].det.frame_id, score=0.9, box_xyxy=box
        ),
        xyz=lifted[2].xyz,
        size=0.25,
        lift_conf=0.9,
    )
    return recon, lifted


def _members(recon, lifted, **kw):
    cfg = V4Config(use_appearance=False, reproj_thr=0.5, **kw)
    res = V4Associator(cfg).associate(lifted, recon)
    return sorted(sorted(i.members) for i in res.instances)


def test_trim_zero_reproduces_v4_and_trim_changes_outlier_track():
    recon, lifted = _outlier_track()
    assert V4Config().trim_frac == 0.0
    assert _members(recon, lifted, trim_frac=0.0) == _members(recon, lifted)  # flag 0 == v4
    assert len(_members(recon, lifted, trim_frac=0.0)) == 2  # max-error rule fragments the track
    assert len(_members(recon, lifted, trim_frac=0.25)) == 1  # trimming the outlier keeps it whole
    clean, _ = lifted_scene(recon, objects(1, seed=1), 0.25)  # no outlier: trim is a no-op
    assert _members(recon, clean, trim_frac=0.25) == _members(recon, clean, trim_frac=0.0)


def test_v5_config_trim_frac_reaches_associator():
    from pathlib import Path

    import yaml

    spec = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs/pivot_a_v5.yaml").read_text()
    )
    cfg = Config(**{**spec["fixed"], **{k: v for k, v in spec["grid"][0].items() if k != "name"}})
    assert cfg.v4_trim_frac == 0.25
    assert _make_associator(cfg, 3).config.trim_frac == 0.25
    assert _make_associator(Config(assoc="v4"), 3).config.trim_frac == 0.0
