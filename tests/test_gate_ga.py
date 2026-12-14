"""Gate G-A pipeline upgrades, CPU only (no GPU, no weights).

* visibility-gated singleton pruning and the min-views floor (countonce/merge/visibility.py);
* the depth-first pair pre-gate of v4/v6 (countonce/merge/triangulate.py);
* CountGD++ negative prompts, two-pass cross-view pseudo-exemplars and tiling (mocked model);
* MapAnything checkpoint aliases / licence guard;
* the offline ablation runner (bench/ablate_singleton_pruning.py).

Scenes come from the z-buffer renderer of the ablation runner: arc cameras, a back wall and a
ground plane, round objects, so depth and occlusion are consistent across views.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from bench import ablate_singleton_pruning as abl
from bench.ablate_singleton_pruning import (
    FP_ID,
    Sphere,
    arc_cameras,
    lifted_box,
    make_recon,
    make_scene,
    project,
    render,
)
from countonce.config import Config
from countonce.detect.base import Exemplar
from countonce.detect.countgdpp import CountGDPPDetector, grid_windows
from countonce.merge.base import ClusterResult
from countonce.merge.triangulate import V4Associator, V4Config
from countonce.merge.v6 import V6Associator, V6Config
from countonce.merge.visibility import (
    MIN_VIEWS_REASON,
    PRUNE_REASON,
    SingletonPruneConfig,
    SingletonPruningAssociator,
    backproject,
    box_median_depth,
    prune_singletons,
)
from countonce.pipeline import _make_associator, build_detector
from countonce.recon.mapanything import APACHE_CHECKPOINT, NC_CHECKPOINT, MapAnythingMethod
from countonce.types import Detection, Frame, Instance, LiftedDetection, Recon

OBJ = 0.25
GATED = SingletonPruneConfig(prune_unoccluded_singletons=True)


# ------------------------------------------------------------------------------ scene helpers
def _scene(n_views: int, pts: list[np.ndarray]) -> tuple[Recon, np.ndarray]:
    intr, ext = arc_cameras(n_views)
    depth, who = render(intr, ext, [Sphere(p, OBJ, i) for i, p in enumerate(pts)])
    return make_recon(intr, ext, depth), who


def _detect_all(recon: Recon, who: np.ndarray, pts: list[np.ndarray]) -> list[LiftedDetection]:
    """One exact box per object in every view where it is the front surface."""
    out = []
    for v in range(recon.n_views):
        k = 0
        for o, p in enumerate(pts):
            uv, z = project(recon, v, p)
            half = 0.5 * OBJ * recon.intrinsics[v][0, 0] / z
            if not (half < uv[0] < abl.W - half and half < uv[1] < abl.H - half):
                continue
            if who[v, int(uv[1]), int(uv[0])] != o:
                continue
            out.append(lifted_box(recon, v, f"{v}:{k}", uv, half, z, 0.9))
            k += 1
    return out


def _single(
    recon: Recon, view: int, did: str, uv: np.ndarray, score: float = 0.5
) -> LiftedDetection:
    """A one-view detection at ``uv`` lifted to the rendered depth there."""
    z = float(recon.depth[view, int(uv[1]), int(uv[0])])
    half = 0.5 * OBJ * recon.intrinsics[view][0, 0] / z
    return lifted_box(recon, view, did, uv, half, z, score)


PTS = [np.array(p) for p in ([-0.6, 0.0, 0.0], [0.5, 0.3, 0.2], [0.0, -0.4, -0.3])]


# ------------------------------------------------------------------------------ geometry helpers
def test_box_median_depth_ignores_invalid_pixels_and_backproject_inverts_projection() -> None:
    depth = np.zeros((20, 20))
    depth[5:15, 5:15] = 4.0
    depth[9, 9] = np.nan
    depth[10, 10] = 100.0  # one outlier: the median ignores it
    assert box_median_depth(depth, [4, 4, 16, 16]) == 4.0
    assert box_median_depth(np.zeros((20, 20)), [4, 4, 16, 16]) is None
    assert box_median_depth(depth, [30, 30, 40, 40]) is None  # outside the map
    recon, _ = _scene(3, PTS)
    for v in range(3):
        uv, z = project(recon, v, PTS[1])
        x = backproject(recon.intrinsics[v], recon.extrinsics[v], uv, z)
        assert np.allclose(x, PTS[1])


# ------------------------------------------------------------------------------ pruning
def test_unoccluded_one_view_false_positive_is_pruned_with_an_auditable_reason() -> None:
    recon, who = _scene(6, PTS)
    lifted = _detect_all(recon, who, PTS)
    v = 2  # a FP on the back wall in a middle camera: in clear view of the others, no box there
    uv = np.array([60.0, 60.0])
    assert who[v, 60, 60] == -1 and recon.depth[v, 60, 60] > 0
    fp = _single(recon, v, f"{v}:99", uv)
    base = V4Associator(V4Config(use_appearance=False)).associate([*lifted, fp], recon)
    assert len(base.instances) == len(PTS) + 1  # the FP is a single-view depth-lift instance

    pruner = SingletonPruningAssociator(V4Associator(V4Config(use_appearance=False)), GATED)
    res = pruner.associate([*lifted, fp], recon)
    assert len(res.instances) == len(PTS)
    assert res.detection_status[fp.det.id] == "rejected"
    assert res.reject_reasons[fp.det.id] == PRUNE_REASON
    (entry,) = [a for a in res.pruning_audit if a["det_id"] == fp.det.id]
    assert entry["decision"] == "pruned" and entry["reason"] == PRUNE_REASON
    assert entry["point_source"] == "box_median_depth"
    assert len(entry["views"]["clear_empty"]) >= 3 and not entry["views"]["clear_hit"]
    x = backproject(recon.intrinsics[v], recon.extrinsics[v], uv, recon.depth[v, 60, 60])
    assert np.allclose(entry["xyz"], x, atol=0.05)
    assert [i.id for i in res.instances] == list(range(len(PTS)))  # renumbered


def test_genuinely_occluded_one_view_object_is_kept_and_min_views_floor_would_drop_it() -> None:
    hidden = np.array([0.2, 0.1, 0.5])
    recon, who = _scene(6, [*PTS, hidden])
    lifted = [ld for ld in _detect_all(recon, who, PTS)]
    depth = recon.depth.copy()
    for v in range(1, recon.n_views):  # foreground foliage in front of it in every other view
        uv, z = project(recon, v, hidden)
        ys, xs = np.mgrid[0 : abl.H, 0 : abl.W]
        disc = (xs + 0.5 - uv[0]) ** 2 + (ys + 0.5 - uv[1]) ** 2 <= 15.0**2
        depth[v][disc] = z - 1.0
    occl = make_recon(recon.intrinsics, recon.extrinsics, depth)
    uv0, _ = project(occl, 0, hidden)
    single = _single(occl, 0, "0:99", uv0, 0.8)
    pruner = SingletonPruningAssociator(V4Associator(V4Config(use_appearance=False)), GATED)
    res = pruner.associate([*lifted, single], occl)
    assert len(res.instances) == len(PTS) + 1
    assert single.det.id not in res.reject_reasons
    (entry,) = [a for a in res.pruning_audit if a["det_id"] == single.det.id]
    assert entry["decision"] == "kept" and entry["reason"] == "occluded_or_out_of_frustum"
    assert len(entry["views"]["occluded"]) >= 3 and not entry["views"]["clear_empty"]

    floor = SingletonPruningAssociator(
        V4Associator(V4Config(use_appearance=False)), SingletonPruneConfig(min_views=2)
    ).associate([*lifted, single], occl)
    assert floor.reject_reasons[single.det.id] == MIN_VIEWS_REASON  # the blunt floor loses it


def test_out_of_frustum_and_detected_elsewhere_singletons_are_kept() -> None:
    recon, who = _scene(5, PTS)
    lifted = _detect_all(recon, who, PTS)
    # behind every other camera: lift a view-0 box to a point behind cameras 1..4
    k = recon.intrinsics[0]
    flipped = make_recon(recon.intrinsics, recon.extrinsics.copy(), recon.depth.copy())
    for v in range(1, 5):  # turn cameras 1..4 around (look away from the scene)
        flipped.extrinsics[v, :, :3] = np.diag([-1.0, 1.0, -1.0]) @ recon.extrinsics[v, :, :3]
        flipped.extrinsics[v, :, 3] = np.diag([-1.0, 1.0, -1.0]) @ recon.extrinsics[v, :, 3]
    one = _single(flipped, 0, "0:50", np.array([k[0, 2] + 30.0, k[1, 2] - 20.0]))
    inst = Instance(0, np.asarray(one.xyz), OBJ, [one.det.id], 1, 0.4, seen_once=True)
    res = prune_singletons(ClusterResult([inst]), [one], flipped, None, GATED)
    (entry,) = res.pruning_audit
    assert entry["decision"] == "kept" and len(entry["views"]["out_of_frustum"]) == 4

    # a singleton whose projection lands on detections in most clear views is a matching miss
    v = 1
    target = lifted[[ld.det.frame_id for ld in lifted].index(v)]
    assert target.det.box_xyxy is not None
    c = (target.det.box_xyxy[:2] + target.det.box_xyxy[2:]) / 2
    dup = _single(recon, v, f"{v}:77", c)
    inst = Instance(0, np.asarray(dup.xyz), OBJ, [dup.det.id], 1, 0.4)
    res = prune_singletons(ClusterResult([inst]), [*lifted, dup], recon, None, GATED)
    (entry,) = res.pruning_audit
    assert entry["decision"] == "kept" and entry["reason"] == "detected_in_other_view"


def test_min_views_floor_and_per_k_floor_renumber_and_remap_flags() -> None:
    lifted = [
        LiftedDetection(
            Detection(f"{f}:0", f, 0.9, np.array([0, 0, 4, 4.0])), np.zeros(3), 1.0, 0.9
        )
        for f in range(3)
    ]
    insts = [
        Instance(0, np.zeros(3), 1.0, ["0:0"], 1, 0.5, seen_once=True),
        Instance(1, np.ones(3), 1.0, ["1:0", "2:0"], 2, 0.8),
    ]
    res = ClusterResult(list(insts), {"0:0": "new"}, instance_flags={0: "a", 1: "b"})
    out = prune_singletons(res, lifted, None, None, SingletonPruneConfig(min_views=2))
    assert [i.members for i in out.instances] == [["1:0", "2:0"]] and out.instances[0].id == 0
    assert out.instance_flags == {0: "b"} and out.reject_reasons == {"0:0": MIN_VIEWS_REASON}
    assert out.detection_status["0:0"] == "rejected" and res.instances == insts  # input untouched
    by_k = SingletonPruneConfig(min_views_by_k={5: 1, 10: 2, 20: 3})
    assert [by_k.floor_for(n) for n in (3, 5, 9, 10, 19, 20, 40)] == [1, 1, 1, 2, 2, 3, 3]
    assert prune_singletons(res, lifted, None, None, by_k).instances == res.instances  # 3 views
    assert prune_singletons(res, lifted, None, None, SingletonPruneConfig()) is res  # inactive
    with pytest.raises(ValueError):
        SingletonPruneConfig(min_views_by_k={0: 2})
    with pytest.raises(ValueError):
        SingletonPruneConfig(max_support_frac=1.0)


def test_pruning_is_order_invariant_and_never_drops_true_objects_on_synthetic_scenes() -> None:
    for k in (5, 10):
        sc = make_scene(k, seed=3)
        base = V4Associator(V4Config(use_appearance=False)).associate(sc.lifted, sc.recon)
        res = prune_singletons(base, sc.lifted, sc.recon, None, GATED)
        shuffled = list(sc.lifted)
        random.Random(0).shuffle(shuffled)
        base2 = V4Associator(V4Config(use_appearance=False)).associate(shuffled, sc.recon)
        res2 = prune_singletons(base2, shuffled, sc.recon, None, GATED)
        assert res.reject_reasons == res2.reject_reasons
        pruned = [d for d, r in res.reject_reasons.items() if r == PRUNE_REASON]
        assert pruned and all(sc.truth[d] == FP_ID for d in pruned)
        assert len(res.instances) < len(base.instances)


def test_gated_pruning_flattens_the_error_rise_from_10_to_20_views() -> None:
    rows = []
    for k in (10, 20):
        for seed in (0, 1):
            rows.extend(abl.run_scene(make_scene(k, seed)))
    summ = {(r["k"], r["arm"]): r for r in abl.summarise(rows)}
    base_rise = summ[(20, "baseline")]["mean_err"] - summ[(10, "baseline")]["mean_err"]
    gated_rise = summ[(20, "gated")]["mean_err"] - summ[(10, "gated")]["mean_err"]
    assert base_rise > 4 and gated_rise < base_rise / 2
    assert all(summ[(k, "gated")]["dropped_true"] == 0 for k in (10, 20))


def test_pipeline_wiring_of_pruning_and_pregate() -> None:
    plain = _make_associator(Config(assoc="v4"), 0.5)
    assert isinstance(plain, V4Associator) and not plain.config.depth_pregate
    wrapped = _make_associator(
        Config(assoc="v6", prune_unoccluded_singletons=True, prune_min_clear_views=4,
               min_views_by_k={10: 2}, depth_pregate=True, depth_pregate_radius=1.5),
        0.5,
    )  # fmt: skip
    assert isinstance(wrapped, SingletonPruningAssociator)
    assert wrapped.config.min_clear_views == 4 and wrapped.config.floor_for(12) == 2
    assert isinstance(wrapped.inner, V6Associator)
    assert wrapped.inner.config.depth_pregate and wrapped.inner.config.pregate_radius == 1.5
    motion = _make_associator(Config(assoc="v4", motion_filter=True, min_views=2), 0.5)
    assert isinstance(motion, SingletonPruningAssociator)  # pruning outermost: audit survives
    assert type(motion.inner).__name__ == "MotionAwareAssociator"


# ------------------------------------------------------------------------------ depth pre-gate
def _epipolar_trap() -> tuple[Recon, list[LiftedDetection]]:
    """P1 seen by both cameras; P2 behind P1 on camera 0's ray (hidden there), seen by camera 1.

    In view 1 both boxes lie on the epipolar line of camera 0's box; P1's box is nudged off the
    line by 0.15 box sizes, so pure epipolar matching prefers the wrong partner (P2).
    """
    intr, ext = arc_cameras(2)
    c0 = -ext[0, :, :3].T @ ext[0, :, 3]
    p1 = np.array([0.0, 0.0, 0.0])
    p2 = c0 + (p1 - c0) * 1.5  # same ray from camera 0, 50% further away
    depth, who = render(intr, ext, [Sphere(p1, OBJ, 0), Sphere(p2, OBJ, 1)])
    recon = make_recon(intr, ext, depth)
    uv_a, za = project(recon, 0, p1)
    assert who[0, int(uv_a[1]), int(uv_a[0])] == 0  # P2 hidden in view 0
    uv1, z1 = project(recon, 1, p1)
    uv2, z2 = project(recon, 1, p2)
    line = (uv2 - uv1) / np.linalg.norm(uv2 - uv1)
    normal = np.array([-line[1], line[0]])
    f = recon.intrinsics[0][0, 0]
    h1, h2, ha = 0.5 * OBJ * f / z1, 0.5 * OBJ * f / z2, 0.5 * OBJ * f / za
    a1 = lifted_box(recon, 0, "0:0", uv_a, ha, za, 0.9)
    b1 = lifted_box(recon, 1, "1:0", uv1 + 0.15 * 2 * h1 * normal, h1, z1, 0.9)
    b2 = lifted_box(recon, 1, "1:1", uv2, h2, z2, 0.9)
    return recon, [a1, b1, b2]


def _groups(res: ClusterResult) -> set[tuple[str, ...]]:
    return {tuple(sorted(i.members)) for i in res.instances}


@pytest.mark.parametrize("assoc", ["v4", "v6"])
def test_depth_pregate_separates_two_objects_on_one_epipolar_line(assoc: str) -> None:
    recon, lifted = _epipolar_trap()

    def run(pregate: bool) -> tuple[ClusterResult, V4Associator]:
        a: V4Associator
        if assoc == "v4":
            a = V4Associator(V4Config(use_appearance=False, depth_pregate=pregate))
        else:
            a = V6Associator(V6Config(use_appearance=False, depth_pregate=pregate))
        return a.associate(lifted, recon), a

    base, a0 = run(False)
    assert _groups(base) == {("0:0", "1:1"), ("1:0",)}  # wrong partner: P1's box joins P2's
    assert a0.last_pregate == {}
    fixed, a1 = run(True)
    assert _groups(fixed) == {("0:0", "1:0"), ("1:1",)}
    assert a1.last_pregate["lifted"] == 3 and a1.last_pregate["pairs_rejected"] >= 1
    merged = [e for e in fixed.evidence if e.merged]
    assert [(e.det_a, e.det_b) for e in merged] == [("0:0", "1:0")]
    assert merged[0].reproj_error_px > 0  # the epipolar distance is still the audited gate


def test_depth_pregate_does_not_gate_boxes_without_depth_and_keeps_counts() -> None:
    recon, lifted = _epipolar_trap()
    blind = make_recon(recon.intrinsics, recon.extrinsics, np.zeros_like(recon.depth))
    a = V4Associator(V4Config(use_appearance=False, depth_pregate=True))
    res = a.associate(lifted, blind)
    assert a.last_pregate["lifted"] == 0 and a.last_pregate["pairs_rejected"] == 0
    off = V4Associator(V4Config(use_appearance=False)).associate(lifted, blind)
    assert _groups(res) == _groups(off)
    # clean scenes (no false positives): the gate never costs a true object, and it removes the
    # epipolar-ambiguity errors of plain v4 (seed 1: +2, seed 2: -1 against the truth of 24)
    for seed, n_v4 in ((0, 24), (1, 26), (2, 23)):
        sc = make_scene(5, seed=seed, fp_rate=0.0)
        counts = [
            len(V4Associator(V4Config(use_appearance=False, depth_pregate=on))
                .associate(sc.lifted, sc.recon).instances)
            for on in (False, True)
        ]  # fmt: skip
        assert counts == [n_v4, 24] and sc.gt == 24


# ------------------------------------------------------------------------------ CountGD++
def _png(path: Path, w: int = 64, h: int = 48) -> Path:
    rng = np.random.default_rng(len(str(path)))
    Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(path)
    return path


def _frames(tmp_path: Path, n: int = 2, w: int = 64, h: int = 48) -> list[Frame]:
    return [
        Frame(id=i, path=_png(tmp_path / f"f{i}.png", w, h), width=w, height=h, sha256=f"s{i}")
        for i in range(n)
    ]


CountOut = dict[str, np.ndarray]


def _centre(d: Detection) -> tuple[float, float]:
    assert d.box_xyxy is not None
    c = (d.box_xyxy[:2] + d.box_xyxy[2:]) / 2
    return round(float(c[0]), 2), round(float(c[1]), 2)


class ScriptedCount:
    """Fake ``countgdpp.count``: pass 1 (no exemplars) and pass 2 return different boxes."""

    def __init__(self, pass1_scores: tuple[float, ...] = (0.9, 0.6, 0.2)) -> None:
        self.calls: list[dict[str, Any]] = []
        self.pass1_scores = np.asarray(pass1_scores, float)

    def __call__(self, model: Any, image: Any, text: str | None = None, **kw: Any) -> CountOut:
        self.calls.append({"image_size": image.size, "text": text, **kw})
        n = len(self.calls)
        if kw.get("exemplar_boxes") is None:
            boxes = np.array([[0.3, 0.3, 0.2, 0.2], [0.7, 0.7, 0.2, 0.2], [0.5, 0.2, 0.1, 0.1]])
            # odd calls (frames 0, 2, ...) score 0.01 lower, so the ranking spans frames
            return {"boxes": boxes, "scores": self.pass1_scores - 0.01 * (n % 2)}
        return {"boxes": np.array([[0.5, 0.5, 0.3, 0.3]]), "scores": np.array([0.77])}


def test_countgdpp_negative_text_prompts_reach_the_negative_interface(tmp_path: Path) -> None:
    fake = ScriptedCount()
    det = CountGDPPDetector(
        negative_texts=["stem"],
        negative_text_prompts=["leaves", " branches ", "shadows", "stem"],
        model=object(),
        count_fn=fake,
    )
    det.detect(_frames(tmp_path, 1), "apples, not twigs")
    assert fake.calls[0]["text"] == "apples"
    assert fake.calls[0]["negative_texts"] == ["twigs", "stem", "leaves", "branches", "shadows"]
    assert det.config()["negative_texts"] == ["branches", "leaves", "shadows", "stem"]
    # spelling the same negatives through either option gives the same cache key
    same = CountGDPPDetector(negative_texts=["stem", "leaves", "branches", "shadows"])
    assert det.config() == same.config()


def test_countgdpp_two_pass_pseudo_exemplars_across_views(tmp_path: Path) -> None:
    frames = _frames(tmp_path, 3)
    fake = ScriptedCount()
    det = CountGDPPDetector(
        use_pseudo_exemplars=True, pseudo_exemplar_top_k=2, model=object(), count_fn=fake
    )
    dets = det.detect(frames, "apples")
    assert len(fake.calls) == 6  # pass 1 + pass 2, one call per frame each
    pass2 = fake.calls[3:]
    assert all(len(c["exemplar_boxes"]) == 2 for c in pass2)
    assert all(c["exemplar_image"] is pass2[0]["exemplar_image"] for c in pass2)  # one prompt
    info = det.last_prompting
    assert info["pseudo_exemplars"] == "used"
    picked = info["pseudo_exemplar_boxes"]
    assert [p["score"] for p in picked] == pytest.approx([0.9, 0.89])  # best over all views
    assert len({p["frame_id"] for p in picked}) == 2  # crops from two views -> a mosaic image
    mosaic = pass2[0]["exemplar_image"]
    assert mosaic.size[1] > 8 and all(
        0 <= b[0] < b[2] <= mosaic.size[0] and 0 <= b[1] < b[3] <= mosaic.size[1]
        for b in pass2[0]["exemplar_boxes"]
    )
    assert [d.score for d in dets] == [0.77, 0.77, 0.77]  # pass-2 output is returned
    assert "pseudo_exemplars" in det.config()


def test_countgdpp_pseudo_exemplars_fall_back_and_yield_to_user_exemplars(tmp_path: Path) -> None:
    frames = _frames(tmp_path, 2)
    weak = ScriptedCount(pass1_scores=(0.3, 0.2, 0.1))
    det = CountGDPPDetector(use_pseudo_exemplars=True, model=object(), count_fn=weak)
    dets = det.detect(frames, "apples")
    assert len(weak.calls) == 2 and det.last_prompting["pseudo_exemplars"] == (
        "fallback_no_confident_box"
    )
    assert sorted(d.score for d in dets) == pytest.approx([0.09, 0.1, 0.19, 0.2, 0.29, 0.3])
    user = ScriptedCount()
    det = CountGDPPDetector(use_pseudo_exemplars=True, model=object(), count_fn=user)
    ex = [Exemplar(frame_id=0, box_xyxy=(4.0, 4.0, 20.0, 20.0), path=frames[0].path)]
    det.detect(frames, "apples", ex)
    assert len(user.calls) == 2 and det.last_prompting["pseudo_exemplars"] == (
        "skipped_user_exemplars"
    )
    # one source frame: that frame itself is the exemplar image, boxes unchanged
    single = ScriptedCount(pass1_scores=(0.9, 0.85, 0.1))
    det = CountGDPPDetector(
        use_pseudo_exemplars=True, pseudo_exemplar_top_k=2, model=object(), count_fn=single
    )
    det.detect(frames[:1], "apples")
    assert single.calls[1]["exemplar_image"].size == (64, 48)
    assert np.allclose(single.calls[1]["exemplar_boxes"][0], [12.8, 9.6, 25.6, 19.2])


def test_countgdpp_2x2_tiling_maps_boxes_back_and_merges(tmp_path: Path) -> None:
    assert grid_windows(64, 48, 2, 0.2) == [
        (0, 0, 36, 27), (28, 0, 64, 27), (0, 21, 36, 48), (28, 21, 64, 48)
    ]  # fmt: skip
    assert grid_windows(64, 48, 1, 0.2) == [(0, 0, 64, 48)]

    class CornerCount:
        def __init__(self) -> None:
            self.sizes: list[tuple[int, int]] = []

        def __call__(self, model: Any, image: Any, text: str | None = None, **kw: Any) -> CountOut:
            self.sizes.append(image.size)
            return {"boxes": np.array([[0.25, 0.25, 0.1, 0.1]]), "scores": np.array([0.8])}

    fake = CornerCount()
    det = CountGDPPDetector(tile_grid=2, tile_overlap=0.2, model=object(), count_fn=fake)
    dets = det.detect(_frames(tmp_path, 1), "apples")
    assert fake.sizes == [(64, 48), (36, 27), (36, 27), (36, 27), (36, 27)]  # full frame + 4
    centres = sorted(_centre(d) for d in dets)
    assert centres == sorted([(16.0, 12.0), (9.0, 6.75), (37.0, 6.75), (9.0, 27.75),
                              (37.0, 27.75)])  # fmt: skip
    assert det.last_prompting["windows"] == [5]
    assert det.config()["tiling"] == {
        "grid": 2, "size": 0, "overlap": 0.2, "nms_iou": 0.5, "include_full": True
    }  # fmt: skip

    class MarkerCount:  # finds the white square in whatever crop it is given
        def __call__(self, model: Any, image: Any, text: str | None = None, **kw: Any) -> CountOut:
            a = np.asarray(image)
            ys, xs = np.nonzero(a.min(axis=2) == 255)
            if not xs.size:
                return {"boxes": np.zeros((0, 4)), "scores": np.zeros(0)}
            w, h = image.size
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            box = [(x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h]
            return {"boxes": np.array([box]), "scores": np.array([0.9 if w == 64 else 0.5])}

    img = np.zeros((48, 64, 3), np.uint8)
    img[21:27, 27:33] = 255  # one object, seen by the full frame and several tiles
    path = tmp_path / "marker.png"
    Image.fromarray(img).save(path)
    frame = Frame(id=0, path=path, width=64, height=48, sha256="m")
    det = CountGDPPDetector(tile_size=40, tile_overlap=0.5, model=object(), count_fn=MarkerCount())
    out = det.detect([frame], "apples")
    assert det.last_prompting["windows"] == [7]  # full frame + 3 x 2 tiles
    assert len(out) == 1 and out[0].score == 0.9
    assert np.allclose(out[0].box_xyxy, [27, 21, 33, 27])


def test_countgdpp_new_options_keep_the_default_cache_key_and_validate(tmp_path: Path) -> None:
    base = CountGDPPDetector().config()
    assert base == CountGDPPDetector(use_pseudo_exemplars=False, tile_grid=0).config()
    assert "tiling" not in base and "pseudo_exemplars" not in base
    assert set(base) == {"repo_id", "revision", "floor", "negative_texts", "negative_exemplars"}
    for bad in (
        {"tile_grid": 2, "tile_size": 100},
        {"tile_overlap": 1.0},
        {"pseudo_exemplar_top_k": 0},
        {"pseudo_exemplar_min_score": 1.5},
    ):
        with pytest.raises(ValueError):
            CountGDPPDetector(**bad)
    built = build_detector(
        Config(
            detector="countgdpp",
            detector_options={"tile_grid": 2, "use_pseudo_exemplars": True,
                              "negative_text_prompts": ["leaves"]},
        )
    )  # fmt: skip
    assert isinstance(built, CountGDPPDetector)
    assert built.tile_grid == 2 and built.use_pseudo_exemplars
    assert built.negative_texts == ["leaves"]


# ------------------------------------------------------------------------------ MapAnything
def test_mapanything_apache_default_aliases_and_commercial_guard() -> None:
    default = MapAnythingMethod(model=object())
    assert default.checkpoint == APACHE_CHECKPOINT and default.commercial_safe
    alias = MapAnythingMethod(checkpoint="apache", model=object())
    assert alias.config() == default.config() and alias.licence == "Apache-2.0"
    nc = MapAnythingMethod(checkpoint="NC", model=object())
    assert nc.checkpoint == NC_CHECKPOINT and not nc.commercial_safe
    assert MapAnythingMethod(require_commercial_licence=True, model=object()).commercial_safe
    with pytest.raises(ValueError, match="CC-BY-NC"):
        MapAnythingMethod(checkpoint=NC_CHECKPOINT, require_commercial_licence=True)


# ------------------------------------------------------------------------------ bench runner
def test_ablation_runner_cli_and_scene_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sc = make_scene(5, seed=2)
    path = tmp_path / "scene.npz"
    abl.save_scene(path, sc)
    back = abl.load_scene(path)
    assert back.gt == sc.gt and len(back.lifted) == len(sc.lifted)
    assert np.allclose(back.recon.depth, sc.recon.depth)
    out = tmp_path / "runs.csv"
    assert abl.main(["--scene", str(path), "--with-pregate", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    for arm in ("baseline", "min_views2", "gated", "pregate+gated"):
        assert arm in text
    assert out.read_text().count("\n") == 5  # header + four arms
    assert abl.main(["--ks", "5", "--seeds", "0"]) == 0  # synthetic path, writes nothing
