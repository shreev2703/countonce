"""Associate v4: triangulated cross-view association (docs/K20_DIAGNOSIS.md).

v2 lifts every box to 3D with monocular depth and matches in 3D. The k=20 diagnosis found the
cameras are good and the depth is bad, so v4 never trusts depth where two views can decide:

1. Per view pair, candidate box matches are gated by the epipolar distance of the box centres
   (from the reconstruction's cameras), normalised by box size. The cost adds a DINOv2 crop
   dissimilarity and a third-view support term (does the two-view point land on a detection in
   the other views?). Each pair is solved with the Hungarian algorithm.
2. The pairwise matches are joined into tracks with union-find, cheapest first. A union is
   refused when it would put two boxes of one view in a track, or when the merged track does not
   triangulate (DLT, positive depth, reprojection error / box size under a threshold).
3. Triangulated tracks that are one object split by a missed pair are merged when their 3D
   points lie within ``merge_radius`` object sizes; single boxes that a track explains by
   reprojection join it. Object size is box pixels x depth / focal, so every threshold is
   relative and the count does not change with scene scale.
4. Boxes still alone fall back to depth lifting and are flagged in ``instance_flags``.

Output does not depend on the order of views or detections.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from countonce.lift import mask_centroid
from countonce.merge.appearance import FeatureExtractor
from countonce.merge.base import ClusterResult
from countonce.merge.match import V2Associator, V2Config, _det_center_scale, _Views
from countonce.merge.order import canonical_frame_order
from countonce.merge.visibility import box_median_depth, det_box_recon
from countonce.types import Frame, Instance, LiftedDetection, MatchEvidence, Recon

_BIG = 1e9
FALLBACK_FLAG = "single_view_depth_lift"


@dataclass
class V4Config:
    epi_thr: float = 0.5  # epipolar distance (mean of both images) / box size gate
    sim_weight: float = 0.5  # weight of (1 - cos) / 2 in the pair cost (needs features)
    min_sim: float = -1.0  # hard appearance gate when both features exist (-1 = off)
    support_weight: float = 0.5  # weight of (1 - third-view support) in the pair cost
    support_thr: float = 0.5  # third-view hit: nearest box centre within this many box sizes
    reproj_thr: float = 0.5  # track check: max reprojection error / box size
    merge_radius: float = 0.5  # object sizes: track-track merge radius; also scales absorb gate
    max_cands: int = 8  # keep this many cheapest candidates per row / column per pair
    fallback_conf: float = 0.5  # confidence multiplier for single-view depth-lift instances
    use_appearance: bool = True
    absorb: bool = True  # let tracks absorb single boxes explained by reprojection
    cannot_link: bool = True  # never two boxes of one view in a track (ablation hook)
    # Static-scene check (A4): an accepted track whose worst reprojection error / box size is at
    # least this is flagged ``possibly_moving``; so is any track holding a box that took part in
    # a union the reprojection check refused (epipolar-consistent boxes that do not triangulate
    # together). Fixed before any real-data look; keep below ``reproj_thr``.
    moving_resid: float = 0.3
    flag_refused: bool = True
    # v5 candidate (configs/pivot_a_v5.yaml, docs/V4_K20_DIAGNOSIS.md): robust track check. For a
    # track of n >= 4 boxes the worst ``floor(n * trim_frac)`` boxes (by reprojection error) are
    # dropped, the point is refit on the rest, and ``reproj_thr`` is applied to the kept boxes
    # only. 0.0 = the v4 behaviour (max over all boxes), bit for bit.
    trim_frac: float = 0.0
    # Gate G-A depth-first pre-gate (off = v4 bit for bit). Each box centre is lifted along its
    # ray to the robust median depth inside the box (``Recon.depth``: VGGT or MapAnything). A
    # candidate pair whose lifted points are further apart than ``pregate_radius`` object sizes
    # (or ``pregate_rel_depth`` x their mean depth, whichever is larger: slack for depth noise)
    # never reaches the Hungarian step. Pairs where either box has no valid depth are not gated.
    # The epipolar distance and the triangulation check remain the final, auditable merge gates.
    depth_pregate: bool = False
    pregate_radius: float = 2.0
    pregate_rel_depth: float = 0.05
    # Q6 (docs/REPORT.md "Pre-registration: Q6 mask-based lifting"): the 2D point each detection
    # contributes to the epipolar gate, the third-view support, the triangulation and the
    # reprojection checks. "box" = box centre (v4, bit for bit); "mask" = centroid of the
    # detection's mask when it has a non-empty one, else the box centre. Box size is kept as the
    # scale of every relative threshold either way.
    centre: str = "box"


@dataclass
class _Det:
    ld: LiftedDetection
    view: int
    frame_id: int
    uv: np.ndarray  # box centre, recon pixels
    size: float  # box size, recon pixels
    ray: np.ndarray  # unit ray direction, world
    feat: np.ndarray | None = None
    depth_z: float | None = None  # robust box depth, recon units (depth pre-gate only)


class _Cams:
    """Cameras re-centred and rescaled by the camera spread, so numerics are scale free."""

    def __init__(self, recon: Recon):
        n = recon.n_views
        self.k = recon.intrinsics.astype(float)
        self.r = recon.extrinsics[:, :, :3].astype(float)
        t = recon.extrinsics[:, :, 3].astype(float)
        centres = -np.einsum("vji,vj->vi", self.r, t)
        self.c0 = centres.mean(axis=0)
        spread = float(np.mean(np.linalg.norm(centres - self.c0, axis=1))) if n > 1 else 0.0
        self.s = spread if spread > 1e-12 else 1.0
        self.centre = (centres - self.c0) / self.s
        self.t = (np.einsum("vij,j->vi", self.r, self.c0) + t) / self.s
        self.kinv = np.linalg.inv(self.k)
        self.h, self.w = recon.depth.shape[1:]

    def ray(self, view: int, uv: np.ndarray) -> np.ndarray:
        x = self.kinv[view] @ np.array([uv[0], uv[1], 1.0])
        d = self.r[view].T @ x
        out: np.ndarray = d / np.linalg.norm(d)
        return out

    def project(self, x: np.ndarray, view: int) -> tuple[np.ndarray, np.ndarray]:
        """Normalised points (n,3) -> (uv (n,2), depth z (n,)) in view."""
        cam = x @ self.r[view].T + self.t[view]
        z = cam[:, 2]
        pix = cam @ self.k[view].T
        # Points on or behind the camera give inf/nan uv; callers that read uv gate on z > 0.
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = pix[:, :2] / pix[:, 2:3]
        return uv, z

    def fundamental(self, a: int, b: int) -> np.ndarray | None:
        rab = self.r[b] @ self.r[a].T
        tab = self.t[b] - rab @ self.t[a]
        # No baseline (pure rotation): epipolar geometry is undefined, so the pair proposes no
        # matches rather than an arbitrary gate.
        if np.linalg.norm(tab) < 1e-9:
            return None
        tx = np.array([[0, -tab[2], tab[1]], [tab[2], 0, -tab[0]], [-tab[1], tab[0], 0]])
        out: np.ndarray = self.kinv[b].T @ tx @ rab @ self.kinv[a]
        return out


def _midpoints(
    ca: np.ndarray, da: np.ndarray, cb: np.ndarray, db: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Closest point of two ray batches (n,3 each) and a validity mask (both depths positive)."""
    w0 = ca - cb
    a = np.einsum("ij,ij->i", da, da)
    b = np.einsum("ij,ij->i", da, db)
    c = np.einsum("ij,ij->i", db, db)
    d = np.einsum("ij,ij->i", da, w0)
    e = np.einsum("ij,ij->i", db, w0)
    den = a * c - b * b
    ok = den > 1e-12
    den = np.where(ok, den, 1.0)
    s = (b * e - c * d) / den
    t = (a * e - b * d) / den
    p = 0.5 * ((ca + s[:, None] * da) + (cb + t[:, None] * db))
    return p, ok & (s > 0) & (t > 0)


class _UF:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i


@dataclass
class _Track:
    members: list[int]
    x: np.ndarray | None = None  # normalised triangulated point
    err: float = 0.0
    dead: bool = False
    views: set[int] = field(default_factory=set)


class V4Associator:
    """Triangulated cross-view matcher. Implements the ``Associator`` protocol."""

    name = "v4"

    def __init__(
        self,
        config: V4Config | None = None,
        extractor: FeatureExtractor | None = None,
        frame_to_view: Mapping[int, int] | None = None,
    ):
        self.config = config or V4Config()
        self.extractor = extractor
        self.frame_to_view = frame_to_view
        # depth pre-gate counters of the last ``associate`` call (empty when the gate is off)
        self.last_pregate: dict[str, int] = {}
        # centre source counts of the last ``associate`` call (``centre: mask`` only)
        self.last_centre: dict[str, int] = {"mask": 0, "box": 0}
        self._pregate_pts: np.ndarray | None = None
        self._pregate_obj: np.ndarray | None = None
        self._pregate_z: np.ndarray | None = None

    # ------------------------------------------------------------------ triangulation
    def _solve(self, cams: _Cams, rows_views: list[_Det]) -> tuple[np.ndarray | None, list[float]]:
        """DLT (one depth-reweighted refinement) -> (normalised point, per-box err / box size)."""
        if len(rows_views) < 2:
            return None, []
        x = None
        weights = [1.0] * len(rows_views)
        for _ in range(2):
            rows = []
            for wgt, d in zip(weights, rows_views, strict=True):
                xn = cams.kinv[d.view] @ np.array([d.uv[0], d.uv[1], 1.0])
                p = np.hstack([cams.r[d.view], cams.t[d.view][:, None]])
                rows.append(wgt * (xn[0] * p[2] - p[0]))
                rows.append(wgt * (xn[1] * p[2] - p[1]))
            _, _, vt = np.linalg.svd(np.stack(rows))
            h = vt[-1]
            if abs(h[3]) < 1e-12:
                return None, []
            x = h[:3] / h[3]
            zs = [float(cams.r[d.view][2] @ x + cams.t[d.view][2]) for d in rows_views]
            if min(zs) <= 1e-9:
                return None, []
            weights = [1.0 / z for z in zs]
        assert x is not None
        errs = []
        for d in rows_views:
            uv, z = cams.project(x[None], d.view)
            if z[0] <= 1e-9:
                return None, []
            errs.append(float(np.linalg.norm(uv[0] - d.uv)) / max(d.size, 1e-9))
        return x, errs

    def _triangulate(
        self, cams: _Cams, dets: list[_Det], idx: Sequence[int]
    ) -> tuple[np.ndarray | None, float]:
        """Triangulate -> (normalised point, max err / box size over the boxes that are kept)."""
        rows_views = [dets[i] for i in idx]
        x, errs = self._solve(cams, rows_views)
        if x is None:
            return None, np.inf
        n_drop = int(len(rows_views) * self.config.trim_frac) if len(rows_views) >= 4 else 0
        if n_drop > 0 and max(errs) > self.config.reproj_thr:
            order = sorted(range(len(errs)), key=lambda i: (errs[i], i))
            kept = [rows_views[i] for i in order[: len(order) - n_drop]]
            x2, errs2 = self._solve(cams, kept)
            if x2 is None:
                return None, np.inf
            return x2, max(errs2)
        return x, max(errs)

    # ------------------------------------------------------------------ main
    def associate(
        self,
        lifted: Sequence[LiftedDetection],
        recon: Recon | None = None,
        frames: Mapping[int, Frame] | None = None,
    ) -> ClusterResult:
        if recon is None:
            raise ValueError("V4Associator needs the Recon for triangulation")
        cfg = self.config
        res = ClusterResult(instances=[])
        if not lifted:
            return res
        geo = _Views(recon, frames, self.frame_to_view)
        cams = _Cams(recon)
        self.last_centre = {"mask": 0, "box": 0}
        feats: dict[str, np.ndarray] = {}
        if cfg.use_appearance:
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
                if cfg.centre == "mask":
                    mc = mask_centroid(ld.det, frames.get(fid) if frames is not None else None)
                    if mc is not None:
                        centre = mc
                    self.last_centre["mask" if mc is not None else "box"] += 1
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
        self._depth_lift(recon, frames, dets)

        edges = self._pair_edges(cams, dets)
        refused: set[int] = set()
        tracks = self._join(cams, dets, edges, res, refused)
        self._merge_tracks(cams, dets, tracks)
        if cfg.absorb:
            self._absorb(cams, dets, tracks)
        self._build(cams, dets, tracks, res, refused)
        return res

    # ------------------------------------------------------------------ depth pre-gate
    def _depth_lift(
        self, recon: Recon, frames: Mapping[int, Frame] | None, dets: list[_Det]
    ) -> None:
        """Robust median box depth per detection (only when the depth pre-gate is on)."""
        self.last_pregate = {}
        if not self.config.depth_pregate:
            return
        geo = _Views(recon, frames, self.frame_to_view)
        for d in dets:
            box = det_box_recon(d.ld.det, geo.affine(d.frame_id))
            if box is None:  # a bare point: a square of the default box size
                half = d.size / 2
                box = np.array([d.uv[0] - half, d.uv[1] - half, d.uv[0] + half, d.uv[1] + half])
            d.depth_z = box_median_depth(recon.depth[d.view], box)
        self.last_pregate = {
            "lifted": sum(d.depth_z is not None for d in dets),
            "pairs_checked": 0,
            "pairs_rejected": 0,
        }

    def _pregate_points(self, cams: _Cams, dets: list[_Det]) -> None:
        """Lifted points, object sizes and depths in the current normalised cameras."""
        n = len(dets)
        pts = np.full((n, 3), np.nan)
        obj = np.full(n, np.nan)
        zs = np.full(n, np.nan)
        for i, d in enumerate(dets):
            if d.depth_z is None:
                continue
            zn = d.depth_z / cams.s
            dz = float(cams.r[d.view][2] @ d.ray)  # camera-z component of the unit ray
            if dz <= 1e-9:
                continue
            pts[i] = cams.centre[d.view] + d.ray * (zn / dz)
            obj[i] = d.size * zn / float(cams.k[d.view][0, 0])
            zs[i] = zn
        self._pregate_pts, self._pregate_obj, self._pregate_z = pts, obj, zs

    def _pregate_mask(self, ia: list[int], ib: list[int]) -> np.ndarray:
        """True where the pair may match: lifted points close enough, or depth unknown."""
        assert self._pregate_pts is not None
        assert self._pregate_obj is not None and self._pregate_z is not None
        cfg = self.config
        pa, pb = self._pregate_pts[ia], self._pregate_pts[ib]
        dist = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2)
        obj = 0.5 * (self._pregate_obj[ia][:, None] + self._pregate_obj[ib][None, :])
        z = 0.5 * (self._pregate_z[ia][:, None] + self._pregate_z[ib][None, :])
        tol = np.maximum(cfg.pregate_radius * obj, cfg.pregate_rel_depth * z)
        with np.errstate(invalid="ignore"):
            out: np.ndarray = ~np.isfinite(dist) | (dist <= tol)
        return out

    # ------------------------------------------------------------------ pair matching
    def _pair_edges(
        self, cams: _Cams, dets: list[_Det]
    ) -> list[tuple[float, int, int, float, float, float]]:
        """Hungarian-matched (cost, i, j, epi_px, sim, dn) edges over every view pair."""
        if self.config.depth_pregate:
            self._pregate_points(cams, dets)
        per_view: dict[int, list[int]] = {}
        for i, d in enumerate(dets):
            per_view.setdefault(d.view, []).append(i)
        views = sorted(per_view)
        trees: dict[int, Any] = {
            v: cKDTree(np.stack([dets[i].uv for i in per_view[v]])) for v in views
        }
        edges: list[tuple[float, int, int, float, float, float]] = []
        for ai, a in enumerate(views):
            for b in views[ai + 1 :]:
                edges.extend(self._match_pair(cams, dets, per_view, trees, a, b))
        return edges

    def _match_pair(
        self,
        cams: _Cams,
        dets: list[_Det],
        per_view: dict[int, list[int]],
        trees: dict[int, cKDTree],
        a: int,
        b: int,
    ) -> list[tuple[float, int, int, float, float, float]]:
        cfg = self.config
        fmat = cams.fundamental(a, b)
        if fmat is None:
            return []
        ia, ib = per_view[a], per_view[b]
        xa = np.array([[dets[i].uv[0], dets[i].uv[1], 1.0] for i in ia])
        xb = np.array([[dets[j].uv[0], dets[j].uv[1], 1.0] for j in ib])
        la = xa @ fmat.T  # epipolar lines in b
        lb = xb @ fmat  # epipolar lines in a
        num = np.abs(la @ xb.T)
        d_b = num / np.maximum(np.hypot(la[:, 0], la[:, 1]), 1e-12)[:, None]
        d_a = num / np.maximum(np.hypot(lb[:, 0], lb[:, 1]), 1e-12)[None, :]
        sa = np.array([dets[i].size for i in ia])
        sb = np.array([dets[j].size for j in ib])
        epi_px = 0.5 * (d_a + d_b)
        dn = epi_px / (0.5 * (sa[:, None] + sb[None, :]))
        mask = dn <= cfg.epi_thr
        if cfg.depth_pregate and self._pregate_pts is not None:
            allowed = self._pregate_mask(ia, ib)
            if self.last_pregate:
                self.last_pregate["pairs_checked"] += int(mask.sum())
                self.last_pregate["pairs_rejected"] += int((mask & ~allowed).sum())
            mask &= allowed
        m = cfg.max_cands
        if mask.any() and (len(ia) > m or len(ib) > m):
            rank_r = np.argsort(np.argsort(dn, axis=1, kind="stable"), axis=1, kind="stable")
            rank_c = np.argsort(np.argsort(dn, axis=0, kind="stable"), axis=0, kind="stable")
            mask &= (rank_r < m) | (rank_c < m)
        sim = np.zeros_like(dn)
        have = np.zeros(dn.shape, bool)
        if cfg.use_appearance:
            fa = [dets[i].feat for i in ia]
            fb = [dets[j].feat for j in ib]
            for r, f1 in enumerate(fa):
                if f1 is None or not np.linalg.norm(f1):
                    continue
                for c, f2 in enumerate(fb):
                    if f2 is None or not np.linalg.norm(f2):
                        continue
                    sim[r, c] = float(f1 @ f2 / (np.linalg.norm(f1) * np.linalg.norm(f2)))
                    have[r, c] = True
            mask &= ~(have & (sim < cfg.min_sim))
        rr, cc = np.nonzero(mask)
        if rr.size == 0:
            return []
        supp = self._support(
            cams, dets, trees, per_view, a, b, [ia[r] for r in rr], [ib[c] for c in cc]
        )
        valid = supp >= 0
        cost = np.full(dn.shape, _BIG)
        cost[rr[valid], cc[valid]] = (
            dn[rr[valid], cc[valid]]
            + np.where(
                have[rr[valid], cc[valid]],
                cfg.sim_weight * (1 - sim[rr[valid], cc[valid]]) / 2,
                0.0,
            )
            + cfg.support_weight * (1.0 - supp[valid])
        )
        rows, cols = linear_sum_assignment(cost)
        out = []
        for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
            if cost[r, c] < _BIG:
                out.append(
                    (
                        float(cost[r, c]),
                        ia[r],
                        ib[c],
                        float(epi_px[r, c]),
                        float(sim[r, c]),
                        float(dn[r, c]),
                    )
                )
        return out

    def _support(
        self,
        cams: _Cams,
        dets: list[_Det],
        trees: dict[int, cKDTree],
        per_view: dict[int, list[int]],
        a: int,
        b: int,
        cand_a: list[int],
        cand_b: list[int],
    ) -> np.ndarray:
        """Fraction of other views (where the point is in frame) with a box at its projection.

        -1 marks a candidate whose two rays do not meet in front of both cameras."""
        da = np.stack([dets[i].ray for i in cand_a])
        db = np.stack([dets[j].ray for j in cand_b])
        pts, ok = _midpoints(
            np.tile(cams.centre[a], (len(cand_a), 1)),
            da,
            np.tile(cams.centre[b], (len(cand_b), 1)),
            db,
        )
        hits = np.zeros(len(cand_a))
        seen = np.zeros(len(cand_a))
        for v, tree in trees.items():
            if v in (a, b):
                continue
            uv, z = cams.project(pts, v)
            inside = (
                ok
                & (z > 1e-9)
                & (uv[:, 0] >= 0)
                & (uv[:, 0] < cams.w)
                & (uv[:, 1] >= 0)
                & (uv[:, 1] < cams.h)
            )
            if not inside.any():
                continue
            dist, nn = tree.query(np.where(inside[:, None], uv, 0.0))
            near_size = np.array([dets[per_view[v][k]].size for k in np.asarray(nn).tolist()])
            seen += inside
            hits += inside & (dist <= self.config.support_thr * near_size)
        out = np.where(seen > 0, hits / np.maximum(seen, 1), 0.5)
        return np.where(ok, out, -1.0)

    # ------------------------------------------------------------------ tracks
    def _join(
        self,
        cams: _Cams,
        dets: list[_Det],
        edges: list[tuple[float, int, int, float, float, float]],
        res: ClusterResult,
        refused: set[int],
    ) -> list[_Track]:
        cfg = self.config
        uf = _UF(len(dets))
        comp: dict[int, _Track] = {
            i: _Track(members=[i], views={d.view}) for i, d in enumerate(dets)
        }
        ids = [d.ld.det.id for d in dets]
        for cost, i, j, epi_px, sim, _dn in sorted(
            edges, key=lambda e: (e[0], ids[e[1]], ids[e[2]])
        ):
            ri, rj = uf.find(i), uf.find(j)
            if ri == rj:
                continue
            ti, tj = comp[ri], comp[rj]
            reason = "matched"
            x: np.ndarray | None = None
            err = 0.0
            if cfg.cannot_link and ti.views & tj.views:
                reason = "same_frame_cannot_link"
            else:
                x, err = self._triangulate(cams, dets, ti.members + tj.members)
                if x is None or err > cfg.reproj_thr:
                    reason = "reproj_reject"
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
            if not merged:
                continue
            uf.parent[rj] = ri
            ti.members = sorted(ti.members + tj.members)
            ti.views |= tj.views
            ti.x, ti.err = x, err
            del comp[rj]
        return [comp[r] for r in sorted(comp, key=lambda r: min(ids[m] for m in comp[r].members))]

    def _track_size(self, cams: _Cams, dets: list[_Det], tr: _Track) -> float:
        """Mean object size in normalised world units (box px x depth / focal)."""
        assert tr.x is not None
        vals = []
        for m in tr.members:
            d = dets[m]
            _, z = cams.project(tr.x[None], d.view)
            vals.append(d.size * float(z[0]) / float(cams.k[d.view][0, 0]))
        return float(np.mean(vals))

    def _merge_tracks(self, cams: _Cams, dets: list[_Det], tracks: list[_Track]) -> None:
        cfg = self.config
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
                x, err = self._triangulate(cams, dets, ti.members + tj.members)
                if x is None or err > cfg.reproj_thr:
                    continue
                ti.members = sorted(ti.members + tj.members)
                ti.views |= tj.views
                ti.x, ti.err = x, err
                tj.dead = True
                changed = True
            tracks[:] = [t for t in tracks if not t.dead]
            if not changed:
                return

    def _absorb(self, cams: _Cams, dets: list[_Det], tracks: list[_Track]) -> None:
        cfg = self.config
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
                if e <= cfg.reproj_thr:
                    cand.append((e, dets[s.members[0]].ld.det.id, ti, si))
        for _, _, ti, si in sorted(cand):
            tr, s = multi[ti], singles[si]
            if s.dead or dets[s.members[0]].view in tr.views:
                continue
            x, err = self._triangulate(cams, dets, tr.members + s.members)
            if x is None or err > cfg.reproj_thr:
                continue
            tr.members = sorted(tr.members + s.members)
            tr.views |= s.views
            tr.x, tr.err = x, err
            s.dead = True
        tracks[:] = [t for t in tracks if not t.dead]

    # ------------------------------------------------------------------ output
    def _build(
        self,
        cams: _Cams,
        dets: list[_Det],
        tracks: list[_Track],
        res: ClusterResult,
        refused: set[int],
    ) -> None:
        cfg = self.config
        ids = [d.ld.det.id for d in dets]
        groups: list[tuple[_Track, bool]] = []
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
            members = [dets[m] for m in tr.members]
            moving = any(m.ld.possibly_moving for m in members)
            if tri:
                moving = moving or tr.err >= cfg.moving_resid
            if cfg.flag_refused and not tr.dead and refused.intersection(tr.members):
                moving = True
            if tri:
                assert tr.x is not None
                xyz = cams.c0 + cams.s * tr.x
                size = cams.s * self._track_size(cams, dets, tr)
                n = len(members)
                conf = float(
                    np.clip(np.mean([m.ld.det.score for m in members]) * (1.0 - 0.5**n), 0, 1)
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
            best = max(members, key=lambda m: (m.ld.det.score, m.ld.det.id))
            for m in members:
                res.detection_status[m.ld.det.id] = "new" if m is best else "duplicate"


def _lift_dist(a: _Det, b: _Det) -> float:
    if a.ld.xyz is None or b.ld.xyz is None:
        return 0.0
    sa = a.ld.size if a.ld.size else 1.0
    sb = b.ld.size if b.ld.size else 1.0
    return float(np.linalg.norm(np.asarray(a.ld.xyz) - np.asarray(b.ld.xyz)) / ((sa + sb) / 2))
