"""SparseCount-Synth (A10): seed determinism, view-consistent IDs, depth vs geometry, manifest."""

from __future__ import annotations

import numpy as np
import pytest

from synth.render_cpu import Camera, Instance, Lighting, Prim, render_view
from synth.sparsecount import (
    DOMAINS,
    Cell,
    build_manifest,
    build_scene,
    load_config,
    read_manifest,
    render_scene,
    split_of,
    to_rendered_scene,
)
from synth.validate import validate_scene

CFG = load_config()
SMALL = {**CFG, "resolution": 48, "views": 4}


def _render(domain: str, seed: int, density: str = "low", occ: str = "high"):
    spec = build_scene(Cell(domain, density, occ, "normal", True), seed, CFG)
    return spec, render_scene(spec, SMALL)


def test_determinism_by_seed():
    for dom in ("fruit_tree", "chairs_room"):
        _, a = _render(dom, 123)
        _, b = _render(dom, 123)
        _, c = _render(dom, 124)
        for k in ("images", "depth", "ids", "R", "t"):
            assert np.array_equal(a[k], b[k])
        assert a["metadata"] == b["metadata"]
        assert not np.array_equal(a["images"], c["images"])


@pytest.mark.parametrize("domain", DOMAINS)
def test_every_domain_renders_clean(domain):
    spec, r = _render(domain, 7, "low", "low")
    assert validate_scene(to_rendered_scene(r)) == []
    assert spec.n_targets == CFG["density"]["low"]
    assert np.isfinite(r["depth"]).all()


def test_ids_consistent_across_views():
    """Pixels carrying one id, unprojected from every view, stay inside that instance's bound."""
    spec, r = _render("warehouse_boxes", 11, "medium", "high")
    meta = r["metadata"]
    known = {int(k) for k in meta["instance_kinds"]} | {0}
    assert set(np.unique(r["ids"]).tolist()) <= known
    seen_in = {}
    for v in range(r["ids"].shape[0]):
        K, R, t = r["K"][v].astype(float), r["R"][v].astype(float), r["t"][v].astype(float)
        vv, uu = np.nonzero(r["ids"][v] > 0)
        z = r["depth"][v][vv, uu].astype(float)
        cam = np.stack(
            [(uu + 0.5 - K[0, 2]) / K[0, 0] * z, (vv + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1
        )
        world = (cam - t) @ R  # R is world->camera
        for i in np.unique(r["ids"][v][vv, uu]):
            sel = r["ids"][v][vv, uu] == i
            c = np.array(meta["instance_centers"][str(i)])
            rad = meta["instance_radius"][str(i)]
            assert np.linalg.norm(world[sel] - c, axis=1).max() <= rad + 1e-3
            seen_in.setdefault(int(i), set()).add(v)
    targets = set(meta["target_ids"])
    assert sum(len(seen_in.get(i, ())) >= 2 for i in targets) > 0  # same id seen from >= 2 views
    # a target never leaks a distractor/occluder id
    assert {meta["instance_kinds"][str(i)] for i in meta["target_ids"]} == {"target"}


def test_depth_matches_geometry_sphere_and_ground():
    sphere = Instance(1, "target", [Prim("ellipsoid", (0, 0, 1.0), (0.5, 0.5, 0.5))], (1, 0, 0))
    cam = Camera(np.array([3.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0]), 50.0)
    out = render_view([sphere], cam, Lighting(), 65, 65)
    # centre pixel looks straight at the sphere: z-depth = distance - radius
    assert out.ids[32, 32] == 1
    assert out.depth[32, 32] == pytest.approx(3.0 - 0.5, abs=1e-4)
    # a ground pixel: z-depth equals the analytic ray/plane intersection
    cam2 = Camera(np.array([0.0, -3.0, 2.0]), np.array([0.0, 0.0, 0.0]), 50.0)
    o2 = render_view([], cam2, Lighting(), 33, 33)
    K = cam2.K(33, 33)
    u, v = 16, 28
    d = cam2.R.T @ np.array([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], 1.0])
    assert o2.depth[v, u] == pytest.approx(-2.0 / d[2], rel=1e-5)
    assert o2.ids[v, u] == 0


def test_depth_reprojection_box_in_scene():
    """Unproject depth from view A, project into B: points on a target land on that target in B
    wherever B sees it nearest (depth agrees), so depth and masks match the 3D geometry."""
    spec = build_scene(Cell("warehouse_boxes", "low", "low", "normal", False), 5, CFG)
    r = render_scene(spec, {**CFG, "resolution": 160, "views": 3})
    ids, depth = r["ids"], r["depth"]
    K, R, t = r["K"].astype(float), r["R"].astype(float), r["t"].astype(float)
    va, vb = 0, 1
    ys, xs = np.nonzero(ids[va] > 0)
    z = depth[va][ys, xs].astype(float)
    cam = np.stack(
        [(xs + 0.5 - K[va][0, 2]) / K[va][0, 0] * z, (ys + 0.5 - K[va][1, 2]) / K[va][1, 1] * z, z],
        1,
    )
    world = (cam - t[va]) @ R[va]
    cb = world @ R[vb].T + t[vb]
    pb = cb @ K[vb].T
    u, v = (pb[:, 0] / pb[:, 2]).astype(int), (pb[:, 1] / pb[:, 2]).astype(int)
    h, w = ids.shape[1:]
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (pb[:, 2] > 0)
    dB = depth[vb][v[ok], u[ok]]
    unocc = (
        np.abs(dB - cb[ok, 2]) < 0.03 * cb[ok, 2]
    )  # B sees the same surface (not occluded there)
    assert unocc.mean() > 0.3
    same = ids[vb][v[ok], u[ok]][unocc] == ids[va][ys, xs][ok][unocc]
    assert same.mean() > 0.9


def test_density_and_occlusion_controls_move_the_right_way():
    _, lo = _render("nursery_pots", 3, "low", "low")
    _, hi = _render("nursery_pots", 3, "medium", "high")
    assert hi["metadata"]["n_objects"] > lo["metadata"]["n_objects"]
    assert hi["metadata"]["occlusion_measured"] > lo["metadata"]["occlusion_measured"]


def test_manifest_frozen_and_split_by_seed():
    rows = build_manifest(CFG)
    committed = read_manifest()
    assert [r["scene_id"] for r in committed] == [r["scene_id"] for r in rows]
    assert [r["split"] for r in committed] == [r["split"] for r in rows]
    assert len(rows) >= 300 and len({r["seed"] for r in rows}) == len(rows)
    assert all(r["split"] == split_of(int(r["seed"]), CFG) for r in committed)
    assert {r["split"] for r in rows} == {"train", "val", "test"}
    pilot = [r for r in rows if r["pilot"] == 1]
    assert len(pilot) >= 7 * 3 * 2
    assert {r["domain"] for r in pilot} == set(DOMAINS)
