"""M6 failure-source harness: conditions, identical upstream inputs, tuning, both fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bench import failure_sources as fs
from synth.geometry import GeometryConfig, generate_episode

TINY = Path(__file__).resolve().parents[1] / "examples" / "tiny_scene"


def _synth(seed: int) -> fs.SceneBundle:
    ep = generate_episode(seed, GeometryConfig(n_instances=(6, 10), n_views=(4, 5)))
    return fs.synth_bundle(ep, seed=seed)


@pytest.fixture(scope="module")
def tiny() -> fs.SceneBundle:
    return fs.tiny_scene_bundle(TINY)


def test_tiny_oracle_detections_see_each_sphere(tiny):
    dets, ident = fs.oracle_detections(tiny)
    assert {v for v in ident.values()} == set(tiny.gt_ids)
    assert len(dets) == len(ident) > 0


def test_tiny_runs_all_conditions_and_methods(tiny):
    rows = fs.run_scene(tiny, fs.build_associators())
    assert {r["condition"] for r in rows} == set(fs.CONDITIONS)
    assert {r["method"] for r in rows} == {"v1", "v2", "sync"}
    assert all(r["gt"] == 5 for r in rows)


def test_decomposition_identity(tiny):
    for r in fs.run_scene(tiny, fs.build_associators()):
        assert (
            r["duplicates"] + r["false_positives"] - r["missed"] - r["wrong_merges"]
            == (r["signed_err"])
        )


def test_identical_upstream_for_every_associator(tiny):
    rows = fs.run_scene(tiny, fs.build_associators())
    for cond in fs.CONDITIONS:
        hashes = {r["input_hash"] for r in rows if r["condition"] == cond}
        assert len(hashes) == 1
    assert len({r["input_hash"] for r in rows}) > 1  # conditions do differ


def test_oracle_ceiling_on_tiny_with_tuned_settings(tiny):
    """With perfect detections and geometry, tuned associators recover the true count; the
    defaults do not (front-surface lifting puts one sphere's views ~0.2 apart)."""
    tuned = fs.tune_associators([tiny], "oracle_det__oracle_geom")
    rows = fs.run_scene(tiny, fs.build_associators(tuned), ["oracle_det__oracle_geom"])
    assert [r["abs_err"] for r in rows] == [0.0, 0.0, 0.0]


def test_perturb_recon_is_deterministic_and_changes_geometry(tiny):
    a = fs.perturb_recon(tiny.oracle_recon, seed=3)
    b = fs.perturb_recon(tiny.oracle_recon, seed=3)
    assert np.array_equal(a.extrinsics, b.extrinsics)
    assert not np.allclose(a.extrinsics, tiny.oracle_recon.extrinsics)
    assert np.array_equal(np.nan_to_num(a.world_points), np.nan_to_num(b.world_points))


def test_synth_fixture_runs_and_decomposes():
    bundles = [_synth(s) for s in (1, 2)]
    rows = fs.run_bundles(bundles, fs.build_associators())
    assert len(rows) == 2 * len(fs.CONDITIONS) * 3
    for r in rows:
        assert (
            r["missed"] + r["duplicates"] + r["false_positives"] - r["wrong_merges"]
            == (r["signed_err"])
        )
    summ = fs.summarize(rows)
    assert {s["condition"] for s in summ} == set(fs.CONDITIONS)
    att = fs.attribution(summ)
    assert {a["method"] for a in att} == {"v1", "v2", "sync"}


def test_synth_oracle_detections_have_no_false_positives():
    b = _synth(4)
    up = fs.build_upstream(b, "oracle_det__oracle_geom")
    assert all(v is not None for v in up.identity.values())


def test_tune_returns_grid_points_and_not_worse_than_default():
    val = [_synth(s) for s in (10, 11)]
    best = fs.tune_associators(val, methods=("v1",))
    assert best["v1"]["k"] in fs.V1_GRID["k"]
    up = [fs.build_upstream(b, "full") for b in val]

    def mae(assoc):
        return np.mean(
            [
                fs.score(b, u, assoc.associate(u.lifted, u.recon, b.frames))["abs_err"]
                for b, u in zip(val, up, strict=True)
            ]
        )

    assert mae(fs.make_v1(best["v1"])) <= mae(fs.make_v1({})) + 1e-9


def test_unknown_condition_rejected(tiny):
    with pytest.raises(ValueError):
        fs.build_upstream(tiny, "nope")


# --- G7: SparseCount-Synth bundle on a generated two-scene fixture (CPU, no data/) ----------


def _look_at(c: np.ndarray) -> np.ndarray:
    z = -c / np.linalg.norm(c)
    x = np.cross(np.array([0.0, 0.0, 1.0]), z)
    x /= np.linalg.norm(x)
    r = np.stack([x, np.cross(z, x), z])
    return np.hstack([r, (-r @ c)[:, None]])


def _sparsecount_fixture(root: Path, name: str, centres: np.ndarray, radius: float = 0.3):
    """Rendered-like scene: ray-cast spheres -> depth, scene.json, PNGs and an npz with metadata."""
    import json

    from PIL import Image

    size, f = 48, 60.0
    k = np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1.0]])
    d = root / name
    (d / "images").mkdir(parents=True)
    views = []
    for v, ang in enumerate(np.deg2rad([-30.0, 0.0, 30.0])):
        c = 4.0 * np.array([np.sin(ang), -np.cos(ang), 0.4])
        e = _look_at(c)
        u, w = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
        rays = np.linalg.inv(k) @ np.stack([u.ravel(), w.ravel(), np.ones(u.size)])
        rays_w = e[:, :3].T @ (rays / np.linalg.norm(rays, axis=0))
        depth = np.full(u.size, 50.0)
        for p in centres:
            oc = c - p
            b = rays_w.T @ oc
            disc = b**2 - (oc @ oc - radius**2)
            t = -b - np.sqrt(np.clip(disc, 0, None))
            hit = (disc > 0) & (t > 0)
            z = t * (rays[2] / np.linalg.norm(rays, axis=0))  # ray length -> camera z
            depth = np.where(hit & (z < depth), z, depth)
        depth = depth.reshape(size, size)
        img = np.where(depth[..., None] < 50, 200, 30).astype(np.uint8).repeat(3, axis=2)
        Image.fromarray(img).save(d / "images" / f"{v:05d}.png")
        views.append({"image": f"{v:05d}.png", "intrinsics": k.tolist(),
                      "extrinsics": e.tolist(), "depth": depth.round(4).tolist()})  # fmt: skip
    (d / "scene.json").write_text(
        json.dumps(
            {
                "format": "countonce-tiny-scene-1",
                "image_size": [size, size],
                "gt_count": len(centres),
                "views": views,
            }
        )  # fmt: skip
    )
    ids = list(range(1, len(centres) + 1))
    meta = {"scene_id": name, "prompt": "ball", "target_ids": json.dumps(ids),
            "instance_centers": repr({str(i): centres[i - 1].tolist() for i in ids}),
            "instance_radius": repr({str(i): radius for i in ids})}  # fmt: skip
    np.savez(root / f"{name}.npz", metadata=np.array(json.dumps(meta)))
    return d, root / f"{name}.npz"


def test_sparsecount_bundle_two_scenes_cpu(tmp_path):
    from countonce.merge.triangulate import V4Associator, V4Config

    scenes = [
        _sparsecount_fixture(tmp_path, "s1", np.array([[0.0, 0.0, 0.0], [1.0, 0.5, 0.0]])),
        _sparsecount_fixture(
            tmp_path, "s2", np.array([[-0.8, 0.0, 0.2], [0.0, 0.6, 0.0], [0.8, -0.4, 0.1]])
        ),  # fmt: skip
    ]
    bundles = []
    for d, npz in scenes:
        full = fs.sparsecount_bundle(d, npz)
        dets, _ = fs.oracle_detections(full)  # stand-in "real" detector: projected GT
        b = fs.sparsecount_bundle(d, npz, detections=dets, views=[0, 1, 2], seed=1)
        assert b.true_count == len(b.gt_ids) and len(b.frames) == 3
        assert b.oracle_recon.depth.shape == (3, 48, 48)
        bundles.append(b)
    assert [b.true_count for b in bundles] == [2, 3]
    sub = fs.sparsecount_bundle(*scenes[0], views=[0, 2])
    assert sorted(sub.frames) == [0, 1]  # k-view subset is re-numbered like make_frames
    assoc = {"v4": V4Associator(V4Config(use_appearance=False))}
    rows = fs.run_bundles(bundles, assoc, conditions=["oracle_det__oracle_geom", "full"])
    assert len(rows) == 4
    ceiling = [r for r in rows if r["condition"] == "oracle_det__oracle_geom"]
    assert [r["pred"] for r in ceiling] == [2.0, 3.0]  # perfect inputs: exact count
    assert len({r["input_hash"] for r in rows if r["scene"] == "s1"}) == 2
