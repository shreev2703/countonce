"""Gate G-A: visibility-gated singleton pruning and depth-first box lifting.

Why: from 10 to 20 photos the count error *rises*. Each extra photo brings a few detector false
positives (leaves, shadows, branch knots) that no other view confirms. The triangulating
associators (v4/v6) cannot pair them, so each becomes a one-view ``single_view_depth_lift``
instance, and their number grows with the number of photos. A real object seen once is different:
the other cameras either do not see that spot (outside the frame) or something closer hides it.

``prune_singletons`` checks this for every one-view instance:

1. Lift the box to 3D: take the robust median depth inside the box's central region and
   backproject the box centre along its ray (``box_median_depth`` + ``backproject``). If the box
   has no valid depth, fall back to the instance's own ``xyz``.
2. Project the point into every other camera and classify that view:

   * ``out_of_frustum``: behind the camera, or the projected centre lies within
     ``frustum_margin`` expected box sizes of the border;
   * ``no_depth``: the depth map there is invalid (0 / NaN), so nothing can be concluded;
   * ``occluded``: the median depth around the projection is closer than the point by more
     than ``max(occlusion_tol x object size, occlusion_rel_tol x depth)``;
   * ``clear_hit``: the line of sight is clear and a 2D detection lies within
     ``detection_radius`` expected box sizes (the object *was* seen there, just not matched);
   * ``clear_empty``: the line of sight is clear and no detection is nearby.

3. Prune when at least ``min_clear_views`` views are ``clear_empty`` and the ``clear_hit`` views
   are few: at most ``max(max_supporting_views, max_support_frac x clear views)``. The detection
   becomes ``rejected`` with reason ``pruned_unoccluded_singleton``; singletons that are occluded
   or out of frame elsewhere are kept.

Every one-view instance gets an entry in ``ClusterResult.pruning_audit`` (kept or pruned, the
per-view verdicts, the point and where it came from), so every dropped sighting can be audited.
``min_views`` / ``min_views_by_k`` is the blunt alternative for ablations: drop every instance
seen in fewer views than a floor (reason ``below_min_views``).

v2's hallucination filter does a related check inside v2; this module is associator-agnostic: it
wraps any associator (``SingletonPruningAssociator``) and works on the finished ``ClusterResult``.
All thresholds are relative to the object's size, so nothing depends on scene scale. Pure numpy.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from countonce.merge.base import Associator, ClusterResult
from countonce.merge.match import _det_center_scale, _Views
from countonce.types import Detection, Frame, LiftedDetection, Recon

PRUNE_REASON = "pruned_unoccluded_singleton"
MIN_VIEWS_REASON = "below_min_views"
VIEW_STATES = ("out_of_frustum", "no_depth", "occluded", "clear_hit", "clear_empty")


@dataclass
class SingletonPruneConfig:
    """Switches and thresholds; both filters are off by default (shipped behaviour unchanged)."""

    prune_unoccluded_singletons: bool = False
    min_clear_views: int = 3  # clear, empty other views needed to prune a singleton
    # Prune only if at most max(max_supporting_views, max_support_frac x clear views) of the clear
    # views hold a detection near the projection. A real object the matcher failed to link is
    # still detected in most of its clear views (detector recall); a false positive's projection
    # lands near some detection only by chance, which with 19 other views happens in a few.
    max_supporting_views: int = 0
    max_support_frac: float = 0.35
    occlusion_tol: float = 1.0  # object sizes: a closer surface beyond this occludes the point
    occlusion_rel_tol: float = 0.05  # fraction of the point's depth (slack for depth noise)
    detection_radius: float = 1.0  # expected box sizes: a detection this close supports the point
    frustum_margin: float = 0.5  # expected box sizes the projected centre must lie inside
    depth_window: float = 0.25  # half-width of the depth sample window, expected box sizes
    inner_frac: float = 0.5  # central fraction of the box whose median depth lifts it
    # Never prune a singleton flagged possibly_moving. Off by default: v4/v6 also flag every box
    # that took part in a refused union, which most one-view false positives did.
    skip_moving: bool = False
    # Blunt floor for ablations: drop instances seen in fewer views. ``min_views_by_k`` maps the
    # number of views in the scene to the floor (the largest key <= n_views applies) and, when
    # given, overrides ``min_views``.
    min_views: int = 1
    min_views_by_k: Mapping[int, int] | None = None

    def __post_init__(self) -> None:
        if self.min_clear_views < 1:
            raise ValueError("min_clear_views must be >= 1")
        if self.max_supporting_views < 0 or self.min_views < 1:
            raise ValueError("max_supporting_views must be >= 0 and min_views >= 1")
        if not 0.0 <= self.max_support_frac < 1.0:
            raise ValueError("max_support_frac must be in [0, 1)")
        if not 0.0 < self.inner_frac <= 1.0:
            raise ValueError("inner_frac must be in (0, 1]")
        for k, v in (self.min_views_by_k or {}).items():
            if int(k) < 1 or int(v) < 1:
                raise ValueError("min_views_by_k keys and values must be >= 1")

    @property
    def active(self) -> bool:
        return self.prune_unoccluded_singletons or self.min_views > 1 or bool(self.min_views_by_k)

    def floor_for(self, n_views: int) -> int:
        """Minimum views an instance needs in a scene of ``n_views`` views."""
        if not self.min_views_by_k:
            return self.min_views
        keys = sorted(int(k) for k in self.min_views_by_k if int(k) <= n_views)
        if not keys:
            return 1
        return int(self.min_views_by_k[keys[-1]])


# ---------------------------------------------------------------------------- geometry helpers
def box_median_depth(
    depth: np.ndarray, box_xyxy: Sequence[float] | np.ndarray, inner_frac: float = 0.5
) -> float | None:
    """Robust depth of a box: median of the valid depths in its central ``inner_frac`` region.

    ``box_xyxy`` is in the depth map's pixels. Invalid depths (<= 0, NaN, inf) are ignored; None
    when the region holds no valid depth. At least the pixel under the box centre is sampled.
    """
    h, w = depth.shape
    x0, y0, x1, y1 = (float(v) for v in box_xyxy)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hw, hh = max((x1 - x0) * inner_frac / 2, 0.5), max((y1 - y0) * inner_frac / 2, 0.5)
    c0, c1 = max(int(np.floor(cx - hw)), 0), min(int(np.ceil(cx + hw)), w)
    r0, r1 = max(int(np.floor(cy - hh)), 0), min(int(np.ceil(cy + hh)), h)
    if c1 <= c0 or r1 <= r0:
        return None
    vals = np.asarray(depth[r0:r1, c0:c1], float).reshape(-1)
    vals = vals[np.isfinite(vals) & (vals > 0)]
    return float(np.median(vals)) if vals.size else None


def backproject(
    k: np.ndarray, extrinsic: np.ndarray, uv: Sequence[float] | np.ndarray, z: float
) -> np.ndarray:
    """World point at camera depth ``z`` (z-buffer depth, not ray length) under pixel ``uv``."""
    r, t = extrinsic[:, :3], extrinsic[:, 3]
    cam = z * (np.linalg.inv(k) @ np.array([float(uv[0]), float(uv[1]), 1.0]))
    out: np.ndarray = r.T @ (cam - t)
    return out


def det_box_recon(det: Detection, affine: tuple[float, float, float, float]) -> np.ndarray | None:
    """Detection box (or a square of the mask/point extent) in recon pixels; None if no size."""
    sx, sy, ox, oy = affine
    if det.box_xyxy is not None:
        b = np.asarray(det.box_xyxy, float)
        return np.array([b[0] * sx + ox, b[1] * sy + oy, b[2] * sx + ox, b[3] * sy + oy])
    centre, scale = _det_center_scale(det)
    if scale is None:
        return None
    c = centre * np.array([sx, sy]) + np.array([ox, oy])
    half = 0.5 * scale * (sx + sy) / 2
    return np.array([c[0] - half, c[1] - half, c[0] + half, c[1] + half])


def _window_median(depth: np.ndarray, uv: np.ndarray, half: float) -> float | None:
    h, w = depth.shape
    half = max(half, 1.0)
    c0, c1 = max(int(np.floor(uv[0] - half)), 0), min(int(np.ceil(uv[0] + half)), w)
    r0, r1 = max(int(np.floor(uv[1] - half)), 0), min(int(np.ceil(uv[1] + half)), h)
    if c1 <= c0 or r1 <= r0:
        return None
    vals = np.asarray(depth[r0:r1, c0:c1], float).reshape(-1)
    vals = vals[np.isfinite(vals) & (vals > 0)]
    return float(np.median(vals)) if vals.size else None


# ---------------------------------------------------------------------------- the check
@dataclass
class SingletonVerdict:
    """Why one one-view instance was kept or pruned (one ``pruning_audit`` entry)."""

    det_id: str
    view: int
    decision: str  # "pruned" | "kept"
    reason: str  # PRUNE_REASON, or why it was kept
    point_source: str  # "box_median_depth" | "instance_xyz" | "none"
    xyz: list[float] | None = None
    views: dict[str, list[int]] = field(default_factory=dict)  # VIEW_STATES -> view indices
    box_xyxy: list[float] | None = None  # the judged detection's box, frame pixels (audit only)

    def as_dict(self) -> dict[str, Any]:
        return {
            "det_id": self.det_id,
            "view": self.view,
            "decision": self.decision,
            "reason": self.reason,
            "point_source": self.point_source,
            "xyz": self.xyz,
            "views": {k: list(v) for k, v in self.views.items()},
            "box_xyxy": self.box_xyxy,
        }


@dataclass
class _Box2D:
    uv: np.ndarray  # centre, recon pixels
    size: float  # recon pixels


class _SceneIndex:
    """Detections per view in recon pixels, with geometry helpers over one ``Recon``."""

    def __init__(
        self,
        lifted: Sequence[LiftedDetection],
        recon: Recon,
        frames: Mapping[int, Frame] | None,
        frame_to_view: Mapping[int, int] | None,
    ):
        self.recon = recon
        self.geo = _Views(recon, frames, frame_to_view)
        self.by_id: dict[str, LiftedDetection] = {ld.det.id: ld for ld in lifted}
        self.boxes: dict[int, list[_Box2D]] = {}
        for ld in sorted(lifted, key=lambda m: m.det.id):
            view = self.geo.view(ld.det.frame_id)
            box = det_box_recon(ld.det, self.geo.affine(ld.det.frame_id))
            if box is None:
                continue
            uv = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
            size = float(max(box[2] - box[0], box[3] - box[1]))
            self.boxes.setdefault(view, []).append(_Box2D(uv, size))

    def focal(self, view: int) -> float:
        k = self.recon.intrinsics[view]
        return float((k[0, 0] + k[1, 1]) / 2)

    def project(self, x: np.ndarray, view: int) -> tuple[np.ndarray, float]:
        ext, k = self.recon.extrinsics[view], self.recon.intrinsics[view]
        cam = ext[:, :3] @ x + ext[:, 3]
        z = float(cam[2])
        if z <= 1e-9:
            return np.full(2, np.nan), z
        return (k @ cam)[:2] / z, z


def _judge(
    idx: _SceneIndex, ld: LiftedDetection, cfg: SingletonPruneConfig, fallback_xyz: np.ndarray
) -> SingletonVerdict:
    recon = idx.recon
    det = ld.det
    view = idx.geo.view(det.frame_id)
    box = det_box_recon(det, idx.geo.affine(det.frame_id))
    states: dict[str, list[int]] = {s: [] for s in VIEW_STATES}
    box_list = None if det.box_xyxy is None else [float(v) for v in det.box_xyxy]
    x: np.ndarray | None = None
    source = "none"
    size_px = 0.0
    z_v = None
    if box is not None:
        size_px = float(max(box[2] - box[0], box[3] - box[1]))
        uv = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        z_v = box_median_depth(recon.depth[view], box, cfg.inner_frac)
        if z_v is not None:
            x = backproject(recon.intrinsics[view], recon.extrinsics[view], uv, z_v)
            source = "box_median_depth"
    if x is None and np.all(np.isfinite(fallback_xyz)):
        x = np.asarray(fallback_xyz, float)
        source = "instance_xyz"
        _, z_v = idx.project(x, view)
    if x is None or z_v is None or z_v <= 1e-9 or size_px <= 0:
        return SingletonVerdict(det.id, view, "kept", "no_3d_point", source, None, states, box_list)

    obj = size_px * z_v / idx.focal(view)  # world units
    h, w = recon.depth.shape[1:]
    for other in range(recon.n_views):
        if other == view:
            continue
        uv_o, z_o = idx.project(x, other)
        if z_o <= 1e-9:
            states["out_of_frustum"].append(other)
            continue
        exp_px = obj * idx.focal(other) / z_o  # expected box size there
        m = cfg.frustum_margin * exp_px
        if not (m <= uv_o[0] < w - m and m <= uv_o[1] < h - m):
            states["out_of_frustum"].append(other)
            continue
        d = _window_median(recon.depth[other], uv_o, cfg.depth_window * exp_px)
        if d is None:
            states["no_depth"].append(other)
            continue
        tol = max(cfg.occlusion_tol * obj, cfg.occlusion_rel_tol * z_o)
        if d < z_o - tol:
            states["occluded"].append(other)
            continue
        radius = cfg.detection_radius * exp_px
        hit = any(
            float(np.linalg.norm(b.uv - uv_o)) <= max(radius, cfg.detection_radius * b.size)
            for b in idx.boxes.get(other, [])
        )
        states["clear_hit" if hit else "clear_empty"].append(other)

    decision, reason = decide(len(states["clear_empty"]), len(states["clear_hit"]), cfg)
    xyz = [float(v) for v in x]
    return SingletonVerdict(det.id, view, decision, reason, source, xyz, states, box_list)


def decide(n_empty: int, n_hit: int, cfg: SingletonPruneConfig) -> tuple[str, str]:
    """(decision, reason) for a singleton with ``n_empty`` clear, detection-free views and
    ``n_hit`` clear views holding a nearby detection. Depends only on these two numbers and on
    ``min_clear_views`` / ``max_supporting_views`` / ``max_support_frac``, so an audit entry's
    ``views`` can be re-decided under other values of those three without re-running."""
    allowed = max(cfg.max_supporting_views, int(cfg.max_support_frac * (n_empty + n_hit)))
    if n_hit > allowed:
        return "kept", "detected_in_other_view"
    if n_empty >= cfg.min_clear_views:
        return "pruned", PRUNE_REASON
    return "kept", "occluded_or_out_of_frustum"


def prune_singletons(
    res: ClusterResult,
    lifted: Sequence[LiftedDetection],
    recon: Recon | None,
    frames: Mapping[int, Frame] | None,
    cfg: SingletonPruneConfig,
    frame_to_view: Mapping[int, int] | None = None,
) -> ClusterResult:
    """``res`` with one-view false positives (and instances under the view floor) removed.

    Instances are renumbered 0..n-1 in their original order; ``instance_flags`` follow them.
    Without a ``Recon`` only the ``min_views`` floor can apply.
    """
    if not cfg.active:
        return res
    n_scene = recon.n_views if recon is not None else len({ld.det.frame_id for ld in lifted})
    floor = cfg.floor_for(n_scene)
    idx = _SceneIndex(lifted, recon, frames, frame_to_view) if recon is not None else None
    drop: dict[int, str] = {}
    audit: list[dict[str, Any]] = []
    for i, inst in enumerate(res.instances):
        if inst.n_views < floor:
            drop[i] = MIN_VIEWS_REASON
            continue
        if not cfg.prune_unoccluded_singletons or idx is None or inst.n_views != 1:
            continue
        if cfg.skip_moving and inst.possibly_moving:
            audit.append(
                SingletonVerdict(inst.members[0], -1, "kept", "possibly_moving", "none").as_dict()
            )
            continue
        members = [idx.by_id[m] for m in inst.members if m in idx.by_id]
        if not members:
            continue
        best = max(members, key=lambda m: (m.det.score, m.det.id))
        verdict = _judge(idx, best, cfg, np.asarray(inst.xyz, float))
        audit.append(verdict.as_dict())
        if verdict.decision == "pruned":
            drop[i] = PRUNE_REASON
    out = ClusterResult(
        instances=[],
        detection_status=dict(res.detection_status),
        reject_reasons=dict(res.reject_reasons),
        evidence=list(res.evidence),
        instance_flags={},
        pruning_audit=list(res.pruning_audit) + audit,
    )
    for i, inst in enumerate(res.instances):
        if i in drop:
            for m in inst.members:
                out.detection_status[m] = "rejected"
                out.reject_reasons[m] = drop[i]
            continue
        new_id = len(out.instances)
        if i in res.instance_flags:
            out.instance_flags[new_id] = res.instance_flags[i]
        out.instances.append(replace(inst, id=new_id))
    return out


class SingletonPruningAssociator:
    """Wrap any associator: run it, then ``prune_singletons`` on its result."""

    def __init__(
        self,
        inner: Associator,
        config: SingletonPruneConfig | None = None,
        frame_to_view: Mapping[int, int] | None = None,
    ):
        self.inner = inner
        self.config = config or SingletonPruneConfig(prune_unoccluded_singletons=True)
        self.frame_to_view = frame_to_view
        self.name = inner.name

    def associate(
        self,
        lifted: Sequence[LiftedDetection],
        recon: Recon | None = None,
        frames: Mapping[int, Frame] | None = None,
    ) -> ClusterResult:
        res = self.inner.associate(lifted, recon, frames)
        return prune_singletons(res, lifted, recon, frames, self.config, self.frame_to_view)
