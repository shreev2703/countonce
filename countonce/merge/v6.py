"""Associate v6: pose-refined, noise-calibrated, robust triangulated association.

v4 (``countonce/merge/triangulate.py``) refuses a union when the *maximum* reprojection error
over every box of the merged track exceeds a fixed gate of 0.5 box sizes. The k=20 diagnosis
(docs/V4_K20_DIAGNOSIS.md) shows what that does under per-scene camera-pose noise: 75% of union
attempts refused at k=20, 90% of the duplicates are fragmented multi-view tracks, and 89 of 198
broken chains were never even proposed by the epipolar stage. v6 attacks the cause, not the
threshold, in four steps that each have an ablation switch:

1. ``refine_poses``: pose error is common-mode per camera, so tracks seen in >= 3 views pin it
   down. A first fixed-gate pass (v4's pair matching and union rule) gives those tracks; a small
   robust bundle adjustment (``robust.refine_poses``) corrects each camera's rotation and centre;
   pair matching then runs again on the corrected cameras. This also helps the "never paired"
   chains: their epipolar distances shrink once the cameras are right.
2. ``gate_mode: noise``: the remaining per-box noise sigma is fitted by a truncated Rayleigh MLE
   (``robust.rayleigh_sigma_mle``) per view, shrunk toward the scene value, and the gate becomes
   the residual a true static match exceeds with probability ``alpha``, clipped to
   [``reproj_thr``, ``gate_cap``]. The cap is the identifiability limit: beyond about one box size
   neighbouring objects cannot be told apart, so v6 refuses to buy recall with wrong merges.
3. ``robust: msac``: a union is judged on its consensus set (``robust.msac_triangulate``), not
   its worst box. At most ``outlier_frac`` of the merged boxes may be ejected, and both sides must
   keep an inlier. An ejected box that never finds another track is attached to the track that
   ejected it as a duplicate (``attach_ejected``), so a noisy box does not become a new object.
4. Motion is flagged only where the noise model cannot explain it, and only when it is
   identifiable at all: after refinement the scene's noise floor (median worst residual of the
   3+-view tracks, as ``countonce.warnings.scene_noise_floor``) must be at most
   ``identifiable_resid`` (= ``WarningThresholds.moving_max_scene_resid``); otherwise geometric
   motion flags are withheld and the warnings layer explains that motion and pose noise cannot be
   separated.

All four off (``refine_poses=False, gate_mode="fixed", robust="none"``) is v4's union rule; the
test suite checks the counts match v4. Output does not depend on view or detection order, and
every threshold is relative to box size, so it does not depend on scene scale.

Kept apart from ``triangulate.py`` on purpose: the pre-registered v5 sweep imports that module
while this was written, so v4/v5 behaviour stays byte-for-byte untouched. Detection preparation
(``_prepare``) mirrors ``V4Associator.associate``; fold the two together once v5 has finished
(docs/ARCHITECTURE_AUDIT.md).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np

from countonce.merge import robust
from countonce.merge.appearance import FeatureExtractor
from countonce.merge.base import ClusterResult
from countonce.merge.match import V2Associator, V2Config, _det_center_scale, _Views
from countonce.merge.order import canonical_frame_order
from countonce.merge.triangulate import (
    FALLBACK_FLAG,
    V4Associator,
    V4Config,
    _Cams,
    _Det,
    _lift_dist,
    _Track,
)
from countonce.types import Frame, Instance, LiftedDetection, MatchEvidence, Recon

GateMode = Literal["fixed", "noise"]
RobustMode = Literal["none", "msac"]


@dataclass
class V6Config(V4Config):
    refine_poses: bool = True
    refine_rounds: int = 3  # alternations of (associate, refine cameras)
    refine_coarse_scale: float = 3.0  # gate multiplier of the first round's association
    refine_min_tracks: int = 8  # tracks with >= 3 views needed before cameras are refined
    refine_huber: float = 0.5  # Huber scale of the refinement, box sizes
    refine_prior_rot_deg: float = 5.0  # prior std of a rotation correction
    refine_prior_centre: float = 0.05  # prior std of a centre correction, x camera spread
    gate_mode: GateMode = "noise"
    alpha: float = 0.01  # false-refusal rate of a true static match under the fitted noise
    gate_cap: float = 1.0  # box sizes; identifiability limit of the calibrated gate
    sigma_prior_n: int = 10  # shrinkage of a view's sigma toward the scene sigma
    sigma_min_tracks: int = 5  # 3+-view tracks needed to fit sigma at all
    robust: RobustMode = "msac"
    outlier_frac: float = 0.25  # most of a merged track that may be ejected
    ransac_hypotheses: int = 64
    attach_ejected: bool = True
    identifiable_resid: float = 0.15  # = WarningThresholds.moving_max_scene_resid


@dataclass
class Calibration:
    """What v6 measured about the scene; ``V6Associator.last_calibration`` after each run."""

    refined: bool = False
    rot_deg_median: float = 0.0  # median per-view rotation correction
    rot_deg_max: float = 0.0
    refine_cost_ratio: float = 1.0  # robust cost after / before refinement
    sigma_scene: float | None = None  # fitted per-box noise, box sizes
    gate: dict[int, float] = field(default_factory=dict)  # per view, box sizes
    noise_floor: float | None = None  # median worst residual of 3+-view tracks, after refinement
    identifiable: bool = False
    n_ejected: int = 0
    n_attached: int = 0

    def as_dict(self) -> dict[str, object]:
        return {
            "refined": self.refined,
            "rot_deg_median": round(self.rot_deg_median, 4),
            "rot_deg_max": round(self.rot_deg_max, 4),
            "refine_cost_ratio": round(self.refine_cost_ratio, 4),
            "sigma_scene": None if self.sigma_scene is None else round(self.sigma_scene, 4),
            "gate_median": round(float(np.median(list(self.gate.values()))), 4)
            if self.gate
            else None,
            "noise_floor": None if self.noise_floor is None else round(self.noise_floor, 4),
            "identifiable": self.identifiable,
            "n_ejected": self.n_ejected,
            "n_attached": self.n_attached,
        }


@dataclass
class _Track6(_Track):
    attached: list[int] = field(default_factory=list)  # ejected boxes kept as duplicates


@dataclass
class _Union:
    members: list[int]
    x: np.ndarray
    err: float  # worst inlier error / box size
    ejected: list[int]


class V6Associator(V4Associator):
    """Pose-refined, noise-calibrated, robust triangulated matcher (``Associator`` protocol)."""

    name = "v6"

    def __init__(
        self,
        config: V6Config | None = None,
        extractor: FeatureExtractor | None = None,
        frame_to_view: Mapping[int, int] | None = None,
    ):
        super().__init__(config or V6Config(), extractor, frame_to_view)
        self.cfg6: V6Config = self.config  # type: ignore[assignment]
        self.last_calibration = Calibration()
        self._gate: np.ndarray = np.zeros(0)  # per view, box sizes
        self._robust: RobustMode = self.cfg6.robust  # the fixed first pass switches it off

    # ------------------------------------------------------------------ preparation
    def _prepare(
        self,
        lifted: Sequence[LiftedDetection],
        recon: Recon,
        frames: Mapping[int, Frame] | None,
    ) -> tuple[_Cams, list[_Det]]:
        """Cameras and box records, exactly as ``V4Associator.associate`` builds them."""
        geo = _Views(recon, frames, self.frame_to_view)
        cams = _Cams(recon)
        feats: dict[str, np.ndarray] = {}
        if self.config.use_appearance:
            shim = V2Associator(V2Config(use_appearance=True), self.extractor)
            feats = shim._features(list(lifted), frames)
        by_frame: dict[int, list[LiftedDetection]] = {}
        for ld in lifted:
            by_frame.setdefault(ld.det.frame_id, []).append(ld)
        dets: list[_Det] = []
        sizes_px = []
        for fid in canonical_frame_order(by_frame, recon, self.frame_to_view):
            view = geo.view(fid)
            sx, sy, ox, oy = geo.affine(fid)
            for ld in sorted(by_frame[fid], key=lambda m: m.det.id):
                centre, scale = _det_center_scale(ld.det)
                uv = centre * np.array([sx, sy]) + np.array([ox, oy])
                size = None if scale is None else float(scale) * (sx + sy) / 2
                if size is not None:
                    sizes_px.append(size)
                dets.append(
                    _Det(ld, view, fid, uv, size if size is not None else -1.0, cams.ray(view, uv))
                )
        default_size = float(np.median(sizes_px)) if sizes_px else 20.0
        for d in dets:
            if d.size <= 0:
                d.size = default_size
            d.feat = feats.get(d.ld.det.id)
        return cams, dets

    # ------------------------------------------------------------------ main
    def associate(
        self,
        lifted: Sequence[LiftedDetection],
        recon: Recon | None = None,
        frames: Mapping[int, Frame] | None = None,
    ) -> ClusterResult:
        if recon is None:
            raise ValueError("V6Associator needs the Recon for triangulation")
        cfg = self.cfg6
        self.last_calibration = cal = Calibration()
        res = ClusterResult(instances=[])
        if not lifted:
            return res
        cams, dets = self._prepare(lifted, recon, frames)
        self._depth_lift(recon, frames, dets)  # no-op unless the depth pre-gate is on
        self._gate = np.full(recon.n_views, cfg.reproj_thr)
        self._robust = cfg.robust

        if cfg.refine_poses and recon.n_views >= 3:
            cams = self._refine(cams, dets, cal)
        if cfg.gate_mode == "noise":
            self._calibrate(cams, dets, cal)

        edges = self._pair_edges(cams, dets)
        refused: set[int] = set()
        tracks, ejected_from = self._join6(cams, dets, edges, res, refused)
        self._merge_tracks6(cams, dets, tracks, ejected_from)
        if cfg.absorb:
            self._absorb6(cams, dets, tracks, ejected_from)
        if cfg.attach_ejected:
            self._attach(dets, tracks, ejected_from, cal)
        cal.noise_floor = self._noise_floor(tracks)
        cal.identifiable = cal.noise_floor is not None and cal.noise_floor <= cfg.identifiable_resid
        self._build6(cams, dets, tracks, res, refused, cal.identifiable)
        return res

    # ------------------------------------------------------------------ geometry helpers
    def _arrays(self, cams: _Cams, dets: list[_Det], idx: Sequence[int]) -> tuple[np.ndarray, ...]:
        views = np.array([dets[i].view for i in idx])
        return (
            cams.centre[views],
            np.stack([dets[i].ray for i in idx]),
            cams.r[views],
            cams.t[views],
            cams.k[views],
            np.stack([dets[i].uv for i in idx]),
            np.array([dets[i].size for i in idx]),
            self._gate[views],
        )

    def _fit(self, cams: _Cams, dets: list[_Det], idx: Sequence[int]) -> robust.RobustFit:
        """Triangulate ``idx`` under the current per-view gates (MSAC, or v4's all-boxes rule)."""
        idx = list(idx)
        if self._robust == "msac":
            centre, ray, r, t, k, uv, size, gate = self._arrays(cams, dets, idx)
            return robust.msac_triangulate(
                centre,
                ray,
                r,
                t,
                k,
                uv,
                size,
                gate,
                max_hypotheses=self.cfg6.ransac_hypotheses,
                seed=0,
            )
        x, errs = self._solve(cams, [dets[i] for i in idx])
        err = np.array(errs) if x is not None else np.full(len(idx), np.inf)
        gate = self._gate[[dets[i].view for i in idx]]
        inl = err <= gate if x is not None else np.zeros(len(idx), bool)
        return robust.RobustFit(x, err, inl)

    def _try_union(
        self, cams: _Cams, dets: list[_Det], a: Sequence[int], b: Sequence[int]
    ) -> _Union | None:
        """Accept a ∪ b if its consensus keeps an inlier from each side and ejects few boxes."""
        idx = sorted(list(a) + list(b))
        fit = self._fit(cams, dets, idx)
        if fit.x is None:
            return None
        inl = {i for i, ok in zip(idx, fit.inlier.tolist(), strict=True) if ok}
        out = [i for i in idx if i not in inl]
        if self._robust == "none" and out:
            return None
        if len(out) > math.floor(self.cfg6.outlier_frac * len(idx)):
            return None
        if not inl.intersection(a) or not inl.intersection(b) or len(inl) < 2:
            return None
        kept = [i for i in idx if i in inl]
        worst = float(max(fit.err[j] for j, i in enumerate(idx) if i in inl))
        return _Union(kept, fit.x, worst, out)

    def _noise_floor(self, tracks: Sequence[_Track6]) -> float | None:
        errs = [t.err for t in tracks if len(t.views) >= 3 and t.x is not None]
        return float(np.median(errs)) if len(errs) >= self.cfg6.sigma_min_tracks else None

    def _pass(
        self, cams: _Cams, dets: list[_Det], scale: float = 1.0, mode: RobustMode = "none"
    ) -> list[_Track6]:
        """One association pass at uniform gates: epipolar ``epi_thr * scale``, reprojection
        ``reproj_thr * scale``. ``scale=1, mode="none"`` is v4's pair matching and union rule."""
        saved = (self._gate, self._robust, self.config)
        self._gate = np.full(len(cams.r), self.cfg6.reproj_thr * scale)
        self._robust = mode
        self.config = replace(self.cfg6, epi_thr=self.cfg6.epi_thr * scale)
        try:
            tracks, _ = self._join6(
                cams, dets, self._pair_edges(cams, dets), ClusterResult([]), set()
            )
        finally:
            self._gate, self._robust, self.config = saved
        return tracks

    # ------------------------------------------------------------------ step 1: cameras
    def _refine(self, cams: _Cams, dets: list[_Det], cal: Calibration) -> _Cams:
        """Coarse-to-fine: round 0 collects tracks at ``refine_coarse_scale`` x the gates (pose
        noise of about a box size breaks most pairs at the fine gates), the scale then falls
        geometrically to x1 on the corrected cameras. A round is kept only if it lowers the
        robust cost."""
        cfg = self.cfg6
        r0 = cams.r.copy()
        views = np.array([d.view for d in dets])
        uv = np.stack([d.uv for d in dets])
        size = np.array([d.size for d in dets])
        before = after = None
        for rnd in range(cfg.refine_rounds):
            # geometric schedule from refine_coarse_scale down to 1 (3, 1.73, 1 for the defaults)
            n_r = max(cfg.refine_rounds - 1, 1)
            scale = cfg.refine_coarse_scale ** (max(n_r - rnd, 0) / n_r)
            tracks = [t for t in self._pass(cams, dets, scale, "msac") if len(t.views) >= 3]
            if len(tracks) < cfg.refine_min_tracks:
                break
            ref = robust.refine_poses(
                cams.r,
                cams.t,
                cams.k,
                [t.members for t in tracks],
                views,
                uv,
                size,
                np.stack([t.x for t in tracks if t.x is not None]),
                huber=cfg.refine_huber,
                prior_rot_deg=cfg.refine_prior_rot_deg,
                prior_centre=cfg.refine_prior_centre,
            )
            if not ref.cost_after < ref.cost_before:
                break
            before = ref.cost_before if before is None else before
            after = ref.cost_after
            cams = copy.copy(cams)
            cams.r, cams.t = ref.r, ref.t
            cams.centre = -np.einsum("vji,vj->vi", ref.r, ref.t)
            for d in dets:
                d.ray = cams.ray(d.view, d.uv)
        if before is None or after is None:
            return cams
        rel = np.einsum("vij,vkj->vik", cams.r, r0)  # R_new R_old^T per view
        ang = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        cal.refined = True
        cal.rot_deg_median = float(np.median(ang))
        cal.rot_deg_max = float(np.max(ang))
        cal.refine_cost_ratio = after / max(before, 1e-12)
        return cams

    # ------------------------------------------------------------------ step 2: gate
    def _calibrate(self, cams: _Cams, dets: list[_Det], cal: Calibration) -> None:
        cfg = self.cfg6
        tracks = [t for t in self._pass(cams, dets) if len(t.views) >= 3]
        if len(tracks) < cfg.sigma_min_tracks:
            return
        res, scale, view = [], [], []
        for tr in tracks:
            x, errs = self._solve(cams, [dets[m] for m in tr.members])
            if x is None:
                continue
            c = robust.dof_factor(len(tr.members))
            for m, e in zip(tr.members, errs, strict=True):
                res.append(e)
                scale.append(c)
                view.append(dets[m].view)
        sigma = robust.rayleigh_sigma_mle(res, scale, truncation=cfg.reproj_thr)
        if sigma is None:
            return
        cal.sigma_scene = sigma
        arr_r, arr_c, arr_v = np.array(res), np.array(scale), np.array(view)
        for v in range(len(self._gate)):
            sel = arr_v == v
            sv = robust.rayleigh_sigma_mle(arr_r[sel], arr_c[sel], truncation=cfg.reproj_thr)
            s = robust.shrink_sigma(sv, int(sel.sum()), sigma, cfg.sigma_prior_n)
            g = robust.rayleigh_quantile(s, cfg.alpha)
            self._gate[v] = float(np.clip(g, cfg.reproj_thr, max(cfg.gate_cap, cfg.reproj_thr)))
            cal.gate[v] = self._gate[v]

    # ------------------------------------------------------------------ step 3: tracks
    def _join6(
        self,
        cams: _Cams,
        dets: list[_Det],
        edges: list[tuple[float, int, int, float, float, float]],
        res: ClusterResult,
        refused: set[int],
    ) -> tuple[list[_Track6], dict[int, int]]:
        """Cheapest-first union with robust acceptance; ejected boxes start their own track."""
        cfg = self.cfg6
        owner = list(range(len(dets)))
        comp: dict[int, _Track6] = {
            i: _Track6(members=[i], views={d.view}) for i, d in enumerate(dets)
        }
        next_id = len(dets)
        ejected_from: dict[int, int] = {}  # box -> a member of the track that ejected it
        ids = [d.ld.det.id for d in dets]
        for cost, i, j, epi_px, sim, _dn in sorted(
            edges, key=lambda e: (e[0], ids[e[1]], ids[e[2]])
        ):
            ri, rj = owner[i], owner[j]
            if ri == rj:
                continue
            ti, tj = comp[ri], comp[rj]
            reason = "matched"
            u: _Union | None = None
            if cfg.cannot_link and ti.views & tj.views:
                reason = "same_frame_cannot_link"
            else:
                u = self._try_union(cams, dets, ti.members, tj.members)
                if u is None:
                    reason = "reproj_reject"
            if u is not None and (i in u.ejected or j in u.ejected):
                reason = "robust_eject"
            merged = reason == "matched"
            res.evidence.append(
                MatchEvidence(
                    det_a=ids[i],
                    det_b=ids[j],
                    dist_3d_norm=_lift_dist(dets[i], dets[j]),
                    reproj_error_px=epi_px,
                    appearance_sim=sim,
                    match_prob=float(np.clip(1.0 - cost / (cfg.epi_thr + 1.0), 0.0, 1.0))
                    if merged
                    else 0.0,
                    merged=merged,
                    reason=reason,
                )
            )
            if reason == "reproj_reject":
                refused.update(ti.members + tj.members)
            if u is None:
                continue
            del comp[rj]
            ti.members, ti.x, ti.err = u.members, u.x, u.err
            ti.views = {dets[m].view for m in u.members}
            for m in u.members:
                owner[m] = ri
            for m in u.ejected:
                comp[next_id] = _Track6(members=[m], views={dets[m].view})
                owner[m] = next_id
                ejected_from[m] = u.members[0]
                next_id += 1
        tracks = [comp[r] for r in sorted(comp, key=lambda r: min(ids[m] for m in comp[r].members))]
        return tracks, ejected_from

    def _merge_tracks6(
        self, cams: _Cams, dets: list[_Det], tracks: list[_Track6], ejected_from: dict[int, int]
    ) -> None:
        from scipy.spatial import cKDTree

        cfg = self.cfg6
        for _ in range(3):
            live = [t for t in tracks if not t.dead and t.x is not None]
            if len(live) < 2:
                return
            pts = np.stack([t.x for t in live if t.x is not None])
            tree = cKDTree(pts)
            sizes = np.array([self._track_size(cams, dets, t) for t in live])
            cand = []
            for i, j in sorted(tree.query_pairs(float(cfg.merge_radius * sizes.max()))):
                dist = float(np.linalg.norm(pts[i] - pts[j]))
                rad = cfg.merge_radius * 0.5 * (sizes[i] + sizes[j])
                if dist <= rad and not (live[i].views & live[j].views):
                    cand.append((dist / rad, i, j))
            changed = False
            for _, i, j in sorted(cand):
                ti, tj = live[i], live[j]
                if ti.dead or tj.dead or ti.views & tj.views:
                    continue
                u = self._try_union(cams, dets, ti.members, tj.members)
                if u is None:
                    continue
                self._apply(dets, tracks, ti, tj, u, ejected_from)
                changed = True
            tracks[:] = [t for t in tracks if not t.dead]
            if not changed:
                return

    def _absorb6(
        self, cams: _Cams, dets: list[_Det], tracks: list[_Track6], ejected_from: dict[int, int]
    ) -> None:
        singles = [t for t in tracks if len(t.members) == 1 and not t.dead]
        multi = [t for t in tracks if len(t.members) >= 2 and t.x is not None]
        if not singles or not multi:
            return
        cand = []
        for ti, tr in enumerate(multi):
            assert tr.x is not None
            for si, s in enumerate(singles):
                d = dets[s.members[0]]
                if d.view in tr.views:
                    continue
                uv, z = cams.project(tr.x[None], d.view)
                if z[0] <= 1e-9:
                    continue
                e = float(np.linalg.norm(uv[0] - d.uv)) / d.size
                if e <= self._gate[d.view]:
                    cand.append((e, d.ld.det.id, ti, si))
        for _, _, ti, si in sorted(cand):
            tr, s = multi[ti], singles[si]
            if s.dead or tr.dead or dets[s.members[0]].view in tr.views:
                continue
            u = self._try_union(cams, dets, tr.members, s.members)
            if u is None or u.ejected:
                continue  # absorbing a box must not push another one out
            self._apply(dets, tracks, tr, s, u, ejected_from)
        tracks[:] = [t for t in tracks if not t.dead]

    def _apply(
        self,
        dets: list[_Det],
        tracks: list[_Track6],
        keep: _Track6,
        gone: _Track6,
        u: _Union,
        ejected_from: dict[int, int],
    ) -> None:
        keep.members, keep.x, keep.err = u.members, u.x, u.err
        keep.views = {dets[m].view for m in u.members}
        gone.dead = True
        for m in u.ejected:
            tracks.append(_Track6(members=[m], views={dets[m].view}))
            ejected_from[m] = u.members[0]

    def _attach(
        self,
        dets: list[_Det],
        tracks: list[_Track6],
        ejected_from: dict[int, int],
        cal: Calibration,
    ) -> None:
        """An ejected box still alone joins (as a duplicate) the track that ejected it."""
        cal.n_ejected = len(ejected_from)
        owner = {m: t for t in tracks for m in t.members}
        for m, rep in sorted(ejected_from.items(), key=lambda kv: dets[kv[0]].ld.det.id):
            alone = owner.get(m)
            host = owner.get(rep)
            if alone is None or host is None or alone is host or len(alone.members) != 1:
                continue
            if dets[m].view in host.views or host.x is None:
                continue
            host.attached.append(m)
            host.views = host.views | {dets[m].view}
            alone.dead = True
            owner[m] = host
            cal.n_attached += 1
        tracks[:] = [t for t in tracks if not t.dead]

    # ------------------------------------------------------------------ output
    def _build6(
        self,
        cams: _Cams,
        dets: list[_Det],
        tracks: list[_Track6],
        res: ClusterResult,
        refused: set[int],
        identifiable: bool,
    ) -> None:
        cfg = self.cfg6
        ids = [d.ld.det.id for d in dets]
        groups: list[tuple[_Track6, bool]] = []
        for tr in tracks:
            if len(tr.members) >= 2:
                groups.append((tr, True))
                continue
            d = dets[tr.members[0]]
            if d.ld.ok:
                groups.append((tr, False))
            else:
                res.detection_status[d.ld.det.id] = "rejected"
                res.reject_reasons[d.ld.det.id] = d.ld.fail_reason or "no_xyz"
        groups.sort(key=lambda g: min(ids[m] for m in g[0].members))
        for next_id, (tr, tri) in enumerate(groups):
            geo_members = [dets[m] for m in tr.members]
            extra = [dets[m] for m in tr.attached]
            members = geo_members + extra
            moving = any(m.ld.possibly_moving for m in members)
            if tri and identifiable:
                # v4 flags a track at moving_resid / reproj_thr (60%) of its gate; keep that
                # ratio against the calibrated gate, so pose noise alone does not flag.
                gate = max(float(self._gate[m.view]) for m in geo_members)
                moving = moving or tr.err >= cfg.moving_resid * gate / cfg.reproj_thr
                if cfg.flag_refused and refused.intersection(tr.members):
                    moving = True
            if tri:
                assert tr.x is not None
                xyz = cams.c0 + cams.s * tr.x
                size = cams.s * self._track_size(cams, dets, tr)
                n = len(geo_members)
                conf = float(
                    np.clip(np.mean([m.ld.det.score for m in geo_members]) * (1.0 - 0.5**n), 0, 1)
                )
            else:
                ld = members[0].ld
                assert ld.xyz is not None
                xyz = np.asarray(ld.xyz, float)
                size = float(ld.size) if ld.size is not None and ld.size > 0 else 1.0
                conf = float(np.clip(ld.lift_conf * 0.5 * cfg.fallback_conf, 0, 1))
                res.instance_flags[next_id] = FALLBACK_FLAG
            res.instances.append(
                Instance(
                    id=next_id,
                    xyz=xyz,
                    size=size,
                    members=sorted(m.ld.det.id for m in members),
                    n_views=len({m.frame_id for m in members}),
                    conf=conf,
                    possibly_moving=moving,
                    reproj_err_rel=float(tr.err) if tri else None,
                    seen_once=not tri,
                )
            )
            best = max(geo_members, key=lambda m: (m.ld.det.score, m.ld.det.id))
            for m in members:
                res.detection_status[m.ld.det.id] = "new" if m is best else "duplicate"
