"""Tiled (sliced) inference for any ``Detector``: tile, detect, map back, merge across seams.

Small objects shrink below a detector's useful size when a large frame is resized to the model
input. Cutting the frame into overlapping ``tile_size`` crops keeps them at native scale. Each
crop is run through the wrapped detector, boxes are shifted back to full-frame pixels, and the
union is merged so an object seen by several tiles is returned once.

Merging (``merge``):
  * ``"nms"`` (default): greedy score-ordered suppression. A box is dropped when IoU with a kept
    box exceeds ``merge_iou`` *or* it is mostly inside a kept box (intersection over the smaller
    area above ``contain_thr``), which removes the clipped copy of an object cut by a tile edge.
  * ``"wbf"``: weighted box fusion. Boxes with IoU above ``merge_iou`` are fused into one
    score-weighted average box (score = mean score of the cluster).
Before either, two clipped halves of one object that abut on a tile seam (both touching the same
interior seam line with matching extent along it) are joined into their union box.

``tile_size <= 0`` or ``tile_size >= max(width, height)`` of a frame is an exact pass-through to
the wrapped detector, so the untiled output is reproduced identically. ``include_full`` adds the
whole frame as one more "tile" so objects larger than a tile are still found. numpy + PIL only.
"""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from countonce.detect.base import Detector, Exemplar, _iou
from countonce.types import Detection, Frame

SEAM_TOL_PX = 2.0
MERGES = ("nms", "wbf")


def tile_origins(length: int, tile: int, overlap: float) -> list[int]:
    """Start offsets along one axis: stride ``tile * (1 - overlap)``, last tile flush to the end."""
    if tile >= length:
        return [0]
    stride = max(1, round(tile * (1.0 - overlap)))
    xs = list(range(0, length - tile + 1, stride))
    if xs[-1] != length - tile:
        xs.append(length - tile)
    return xs


def tile_windows(
    width: int, height: int, tile_size: int, overlap: float
) -> list[tuple[int, int, int, int]]:
    """Tile windows as (x0, y0, x1, y1) pixel boxes covering the frame."""
    if tile_size <= 0 or tile_size >= max(width, height):
        return [(0, 0, width, height)]
    tw, th = min(tile_size, width), min(tile_size, height)
    return [
        (x, y, x + tw, y + th)
        for y in tile_origins(height, th, overlap)
        for x in tile_origins(width, tw, overlap)
    ]


def _ioma(a: np.ndarray, b: np.ndarray) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return float(iw * ih / small) if small > 0 else 0.0


def _span_iou(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = min(a1, b1) - max(a0, b0)
    union = max(a1, b1) - min(a0, b0)
    return inter / union if inter > 0 and union > 0 else 0.0


def _join_seam_halves(
    boxes: list[np.ndarray],
    scores: list[float],
    rights: tuple[Sequence[float], Sequence[float]],
    lefts: tuple[Sequence[float], Sequence[float]],
    span_iou: float = 0.6,
) -> tuple[list[np.ndarray], list[float]]:
    """Union the two clipped halves of an object cut by a tile edge.

    ``rights[axis]`` / ``lefts[axis]`` are the interior far / near tile edges along x (0) and
    y (1). A box ending on a far edge and a box starting on a near edge, touching or overlapping
    along that axis and lined up along the other, are one object.
    """
    boxes, scores = list(boxes), list(scores)
    for axis in (0, 1):
        o = 1 - axis
        changed = True
        while changed:
            changed = False
            best: tuple[float, int, int] | None = None
            for i, bi in enumerate(boxes):
                if not any(abs(bi[axis + 2] - e) <= SEAM_TOL_PX for e in rights[axis]):
                    continue
                for j, bj in enumerate(boxes):
                    if i == j or bj[axis] > bi[axis + 2] + SEAM_TOL_PX or bj[axis + 2] <= bi[axis]:
                        continue
                    if not any(abs(bj[axis] - e) <= SEAM_TOL_PX for e in lefts[axis]):
                        continue
                    v = _span_iou(bi[o], bi[o + 2], bj[o], bj[o + 2])
                    if v >= span_iou and (best is None or v > best[0]):
                        best = (v, i, j)
            if best is not None:
                _, i, j = best
                u = np.concatenate([np.minimum(boxes[i], boxes[j])[:2],
                                    np.maximum(boxes[i], boxes[j])[2:]])  # fmt: skip
                sc = max(scores[i], scores[j])
                for k in sorted((i, j), reverse=True):
                    del boxes[k], scores[k]
                boxes.append(u)
                scores.append(sc)
                changed = True
    return boxes, scores


def nms_merge(
    boxes: Sequence[np.ndarray],
    scores: Sequence[float],
    merge_iou: float = 0.5,
    contain_thr: float = 0.8,
) -> list[int]:
    """Indices kept by score-ordered NMS using IoU and containment (IoMA)."""
    kept: list[int] = []
    for i in sorted(range(len(boxes)), key=lambda k: (-scores[k], k)):
        if any(
            _iou(boxes[i], boxes[j]) > merge_iou or _ioma(boxes[i], boxes[j]) > contain_thr
            for j in kept
        ):
            continue
        kept.append(i)
    return sorted(kept)


def wbf_merge(
    boxes: Sequence[np.ndarray], scores: Sequence[float], merge_iou: float = 0.5
) -> tuple[list[np.ndarray], list[float]]:
    """Weighted box fusion of overlapping boxes (cluster seeds taken in descending score)."""
    clusters: list[list[int]] = []
    fused: list[np.ndarray] = []
    for i in sorted(range(len(boxes)), key=lambda k: (-scores[k], k)):
        for c, f in zip(clusters, fused, strict=True):
            if _iou(boxes[i], f) > merge_iou:
                c.append(i)
                w = np.array([scores[k] for k in c])
                f[:] = (np.stack([boxes[k] for k in c]) * w[:, None]).sum(0) / w.sum()
                break
        else:
            clusters.append([i])
            fused.append(np.asarray(boxes[i], dtype=np.float64).copy())
    return fused, [float(np.mean([scores[k] for k in c])) for c in clusters]


class TiledDetector:
    """Wrap ``inner`` so each frame is detected tile by tile (see module docstring)."""

    supports_negatives = False

    def __init__(
        self,
        inner: Detector,
        tile_size: int = 640,
        tile_overlap: float = 0.2,
        merge: str = "nms",
        merge_iou: float = 0.5,
        include_full: bool = True,
        work_dir: Path | None = None,
    ) -> None:
        if merge not in MERGES:
            raise ValueError(f"merge must be one of {MERGES}, got {merge!r}")
        if not 0.0 <= tile_overlap < 1.0:
            raise ValueError("tile_overlap must be in [0, 1)")
        self.inner = inner
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.merge = merge
        self.merge_iou = merge_iou
        self.include_full = include_full
        self.work_dir = work_dir
        self.name = inner.name
        self.supports_negatives = bool(getattr(inner, "supports_negatives", False))

    @property
    def version(self) -> str:
        return self.inner.version

    def config(self) -> dict[str, object]:
        cfg = dict(self.inner.config())
        cfg["tiling"] = {
            "tile_size": self.tile_size, "overlap": self.tile_overlap, "merge": self.merge,
            "merge_iou": self.merge_iou, "include_full": self.include_full,
        }  # fmt: skip
        return cfg

    def _untiled(self, f: Frame) -> bool:
        return self.tile_size <= 0 or self.tile_size >= max(f.width, f.height)

    def detect(
        self,
        frames: Sequence[Frame],
        prompt: str,
        exemplars: Sequence[Exemplar] | None = None,
    ) -> list[Detection]:
        out: list[Detection] = []
        plain = [f for f in frames if self._untiled(f)]
        if plain:  # exact pass-through
            out.extend(self.inner.detect(plain, prompt, exemplars))
        todo = [f for f in frames if not self._untiled(f)]
        if todo:
            with tempfile.TemporaryDirectory(dir=self.work_dir) as tmp:
                for f in todo:
                    out.extend(self._detect_tiled(f, prompt, exemplars, Path(tmp)))
        order = {f.id: i for i, f in enumerate(frames)}
        out.sort(key=lambda d: order[d.frame_id])  # stable: keeps per-frame ordering
        return out

    def _detect_tiled(
        self, f: Frame, prompt: str, exemplars: Sequence[Exemplar] | None, tmp: Path
    ) -> list[Detection]:
        from PIL import Image

        wins = tile_windows(f.width, f.height, self.tile_size, self.tile_overlap)
        if self.include_full:
            wins = [(0, 0, f.width, f.height), *wins]
        tiles: list[Frame] = []
        with Image.open(f.path) as im:
            rgb = im.convert("RGB")
            for t, (x0, y0, x1, y1) in enumerate(wins):
                p = tmp / f"{f.id}_{t}.png"
                rgb.crop((x0, y0, x1, y1)).save(p)
                tiles.append(
                    Frame(t, p, x1 - x0, y1 - y0, hashlib.sha256(p.read_bytes()).hexdigest())
                )
        raw = self.inner.detect(tiles, prompt, None)  # exemplars are not tile-aligned
        boxes: list[np.ndarray] = []
        scores: list[float] = []
        for d in raw:
            if d.box_xyxy is None:
                continue
            x0, y0 = wins[d.frame_id][:2]
            boxes.append(np.asarray(d.box_xyxy, dtype=np.float64) + [x0, y0, x0, y0])
            scores.append(d.score)
        boxes, scores = merge_boxes(
            boxes, scores, wins, (f.width, f.height), self.merge, self.merge_iou
        )
        return [
            Detection(Detection.make_id(f.id, k), f.id, float(s), np.asarray(b, dtype=np.float64))
            for k, (b, s) in enumerate(zip(boxes, scores, strict=True))
        ]


def merge_boxes(
    boxes: Sequence[np.ndarray],
    scores: Sequence[float],
    wins: Sequence[tuple[int, int, int, int]],
    size: tuple[int, int],
    merge: str = "nms",
    merge_iou: float = 0.5,
) -> tuple[list[np.ndarray], list[float]]:
    """Merge full-frame boxes from several tiles into one set (seam join, then NMS or WBF)."""
    w, h = size
    rights = (
        sorted({win[2] for win in wins if win[2] < w}),
        sorted({win[3] for win in wins if win[3] < h}),
    )
    lefts = (
        sorted({win[0] for win in wins if win[0] > 0}),
        sorted({win[1] for win in wins if win[1] > 0}),
    )
    bs, ss = _join_seam_halves(list(boxes), list(scores), rights, lefts)
    if merge == "wbf":
        return wbf_merge(bs, ss, merge_iou)
    keep = nms_merge(bs, ss, merge_iou)
    return [bs[i] for i in keep], [ss[i] for i in keep]
