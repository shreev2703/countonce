"""``assoc: learned``: v4 with its pair cost replaced by a learned pair probability.

Only step 1 of v4 (countonce/merge/triangulate.py) changes. Candidate pairs are v4's: boxes from
two different views whose centres pass the epipolar gate (and the depth pre-gate when it is on),
capped at ``max_cands`` per row / column. Instead of v4's epipolar + appearance + support cost,
every candidate of the call is scored in one batch by ``score_pairs`` (countonce/merge/learned/
score.py); pairs at or above the threshold are solved one-to-one per view pair with cost
``1 - p``. Everything after that is v4 unchanged: union-find joining (most probable first), one
box per photo (``cannot_link``), the triangulation check, track merging, absorbing and the
single-view fallback.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from countonce.merge.base import ClusterResult
from countonce.merge.learned.score import CandidatePair
from countonce.merge.triangulate import _BIG, V4Associator, V4Config, _Cams, _Det
from countonce.types import Frame, LiftedDetection, Recon

PairScorer = Callable[[Sequence[CandidatePair]], np.ndarray]
_Edge = tuple[float, int, int, float, float, float]


class LearnedAssociator(V4Associator):
    """v4 with a pluggable pair scorer. Implements the ``Associator`` protocol."""

    name = "learned"

    def __init__(
        self,
        scorer: PairScorer,
        threshold: float = 0.5,
        config: V4Config | None = None,
        frame_to_view: Mapping[int, int] | None = None,
    ):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"learned_matcher threshold must be in [0, 1], got {threshold}")
        # the scorer replaces v4's appearance term, so v4 computes no crop features
        cfg = replace(config or V4Config(), use_appearance=False)
        super().__init__(cfg, None, frame_to_view)
        self.scorer = scorer
        self.threshold = float(threshold)
        # counts of the last ``associate`` call: candidates scored, at/above threshold
        self.last_scored: dict[str, int] = {}
        self._frames: Mapping[int, Frame] | None = None
        self._probs: dict[tuple[str, str], float] = {}

    def associate(
        self,
        lifted: Sequence[LiftedDetection],
        recon: Recon | None = None,
        frames: Mapping[int, Frame] | None = None,
    ) -> ClusterResult:
        self._frames, self._probs = frames, {}
        self.last_scored = {"candidates": 0, "above_threshold": 0}
        try:
            res = super().associate(lifted, recon, frames)
        finally:
            self._frames = None
        for ev in res.evidence:  # log the scorer's probability, not v4's cost-derived proxy
            p = self._probs.get((ev.det_a, ev.det_b))
            if p is not None:
                ev.match_prob = p
        return res

    # ------------------------------------------------------------------ pair matching
    def _pair_edges(self, cams: _Cams, dets: list[_Det]) -> list[_Edge]:
        if self.config.depth_pregate:
            self._pregate_points(cams, dets)
        per_view: dict[int, list[int]] = {}
        for i, d in enumerate(dets):
            per_view.setdefault(d.view, []).append(i)
        views = sorted(per_view)
        blocks: list[tuple[list[int], list[int], np.ndarray, np.ndarray, np.ndarray]] = []
        pairs: list[CandidatePair] = []
        frames = self._frames
        for ai, a in enumerate(views):
            for b in views[ai + 1 :]:
                cand = self._candidates(cams, dets, per_view, a, b)
                if cand is None:
                    continue
                rr, cc, epi_px, dn = cand
                ia, ib = per_view[a], per_view[b]
                for r, c in zip(rr.tolist(), cc.tolist(), strict=True):
                    da, db = dets[ia[r]], dets[ib[c]]
                    pairs.append(
                        CandidatePair(
                            a=da.ld,
                            b=db.ld,
                            frame_a=frames.get(da.frame_id) if frames is not None else None,
                            frame_b=frames.get(db.frame_id) if frames is not None else None,
                            view_a=a,
                            view_b=b,
                            epi_dist=float(dn[r, c]),
                        )
                    )
                blocks.append((ia, ib, np.stack([rr, cc]), epi_px, dn))
        if not pairs:
            return []
        probs = self._score(pairs)
        self.last_scored["candidates"] = len(pairs)
        self.last_scored["above_threshold"] = int((probs >= self.threshold).sum())

        ids = [d.ld.det.id for d in dets]
        edges: list[_Edge] = []
        off = 0
        for ia, ib, rc, epi_px, dn in blocks:
            rr, cc = rc
            p = probs[off : off + len(rr)]
            off += len(rr)
            for r, c, pk in zip(rr.tolist(), cc.tolist(), p.tolist(), strict=True):
                self._probs[(ids[ia[r]], ids[ib[c]])] = float(pk)
            keep = p >= self.threshold
            if not keep.any():
                continue
            cost = np.full(dn.shape, _BIG)
            cost[rr[keep], cc[keep]] = 1.0 - p[keep]
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
                if cost[r, c] < _BIG:
                    edges.append(
                        (float(cost[r, c]), ia[r], ib[c], float(epi_px[r, c]), 0.0, float(dn[r, c]))
                    )
        return edges

    def _candidates(
        self, cams: _Cams, dets: list[_Det], per_view: dict[int, list[int]], a: int, b: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """v4's candidate gate for views ``a < b`` -> (rows, cols, epi_px, epi / box size)."""
        cfg = self.config
        fmat = cams.fundamental(a, b)
        if fmat is None:
            return None
        ia, ib = per_view[a], per_view[b]
        xa = np.array([[dets[i].uv[0], dets[i].uv[1], 1.0] for i in ia])
        xb = np.array([[dets[j].uv[0], dets[j].uv[1], 1.0] for j in ib])
        la = xa @ fmat.T
        lb = xb @ fmat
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
        rr, cc = np.nonzero(mask)
        if rr.size == 0:
            return None
        return rr, cc, epi_px, dn

    def _score(self, pairs: list[CandidatePair]) -> np.ndarray:
        """Call the scorer once and check its output against the ``score_pairs`` contract."""
        raw: Any = self.scorer(pairs)
        probs = np.asarray(raw, dtype=float)
        if probs.shape != (len(pairs),):
            raise ValueError(f"score_pairs returned shape {probs.shape}, expected ({len(pairs)},)")
        if not np.all(np.isfinite(probs)) or probs.min() < 0.0 or probs.max() > 1.0:
            raise ValueError("score_pairs must return finite probabilities in [0, 1]")
        return probs
