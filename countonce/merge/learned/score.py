"""Learned pair scorer: the plug-in point for ``assoc: learned`` (v1.1, not implemented in v1.0).

v1.0 counts with geometric matching (``assoc: v4``, countonce/merge/triangulate.py). A learned
matcher is in progress; this module is where it plugs in. Only the contract lives here. The pair
dataset, feature extraction, model, training and evaluation are deliberately absent.

Contract
--------
``score_pairs(pairs, checkpoint)`` receives every candidate pair of one ``associate`` call in a
single batch and returns one match probability per pair:

* ``pairs`` is a sequence of :class:`CandidatePair`. Each pair joins two detections from two
  *different* photos (views) whose box centres pass v4's epipolar gate (``v4_epi_thr``, scaled
  with the sensitivity ``k``) and, when ``depth_pregate`` is on, v4's depth pre-gate. Pairs from
  one photo are never offered: one box per photo is enforced by the union-find downstream.
* The return value is a float array of shape ``(len(pairs),)``, in the same order as ``pairs``,
  each value a probability in ``[0, 1]`` that the two boxes show the same physical object.
  Anything else (wrong length, NaN, out of range) is rejected with ``ValueError`` by
  :class:`countonce.merge.learned.associator.LearnedAssociator`.
* It must be a pure function of its inputs (no dependence on the order of calls), so the count
  stays independent of photo and detection order.

What happens to the probabilities is fixed and unchanged from v4: per view pair, pairs at or
above ``learned_matcher.threshold`` are solved one-to-one (Hungarian, cost ``1 - p``); the
matches are joined into tracks by v4's union-find, most probable first, refusing a union that
would put two boxes of one photo in a track or that does not triangulate; then v4's track merge,
absorb and single-view fallback run as before.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from countonce.types import Frame, LiftedDetection


@dataclass(frozen=True)
class CandidatePair:
    """One cross-view candidate match, as offered to :func:`score_pairs`.

    ``a`` and ``b`` carry the full detections (``det.box_xyxy``, ``det.mask``, ``det.score``,
    ``det.feature`` when the detector set one, and the depth-lifted ``xyz`` / ``size``).
    ``frame_a`` / ``frame_b`` hold the photos (pixels and size) when the caller passed frames,
    else ``None``. ``view_a < view_b`` are reconstruction view indices. ``epi_dist`` is v4's
    gate quantity: mean symmetric epipolar distance of the two box centres divided by the mean
    box size, both in reconstruction pixels.
    """

    a: LiftedDetection
    b: LiftedDetection
    frame_a: Frame | None
    frame_b: Frame | None
    view_a: int
    view_b: int
    epi_dist: float


def require_checkpoint(path: Path | str | None) -> Path:
    """Resolve ``learned_matcher.checkpoint``, with a clear error when it is unset or missing."""
    if path is None:
        raise FileNotFoundError(
            "assoc: learned needs a matcher checkpoint; set learned_matcher.checkpoint"
        )
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"learned_matcher.checkpoint not found: {p}")
    return p


def score_pairs(pairs: Sequence[CandidatePair], checkpoint: Path) -> np.ndarray:
    """Match probability per candidate pair, shape ``(len(pairs),)`` in ``[0, 1]``.

    ``checkpoint`` is ``learned_matcher.checkpoint`` from the run config. Implementations should
    load it once and cache the model (keyed by the resolved path), since the sensitivity sweep
    calls this several times per run.

    Not implemented in v1.0: v1.0 uses geometric matching (``assoc: v4``); a learned matcher is
    in progress for v1.1.
    """
    raise NotImplementedError(
        "assoc: learned is a plug-in point only; v1.0 uses geometric matching (assoc: v4) and "
        "a learned matcher is in progress (implement countonce.merge.learned.score.score_pairs)"
    )
