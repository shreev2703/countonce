"""CountGD++ detector (Amini-Naieni & Zisserman, CVPR 2026, arXiv 2512.23351).

Why: on SparseCount-Synth test the detector, not association, decides the score (countonce-v4
131% MAPE vs 126% with true cameras; ``bench/sparsecount/submissions/scores.csv``), and on the
G7 smoke run oracle detections remove most of the error. CountGD++ adds what our GroundingDINO
path lacks: **negative** text and **negative visual exemplars** ("count apples, not leaves",
plus boxes of what not to count), and exemplars taken from a different image than the query.

Written against the Hugging Face release ``nikigoli/CountGDPlusPlus`` (MIT code and weights,
not gated; ``model.safetensors`` + bundled inference code). Its wrapper, verified 2026-12-12::

    from countgdpp import CountGDPlusPlus, count
    model = CountGDPlusPlus.from_pretrained("nikigoli/CountGDPlusPlus").to("cuda").eval()
    count(model, image, text, exemplar_boxes=None, exemplar_image=None, negative_texts=None,
          negative_exemplar_boxes=None, negative_exemplar_images=None, conf_thresh=0.23)
    # -> {"count": int, "boxes": (N,4) normalized cx,cy,w,h, "scores": (N,)}

Exemplar boxes are xyxy pixels on their own image. Only text before the first "." is the
positive caption in CountGD++, so several positive phrases are joined with ", ". The wrapper
already drops queries whose best negative-token score beats the positive one; boxes above
``floor`` are kept and ``filter_by_score`` sweeps the rest, as for every detector here.

Negatives come from two places and are merged: the prompt itself ("apples, not leaves",
parsed here so the detection cache, which keys on the prompt, stays correct) and
``detector_options`` (``negative_texts``, ``negative_exemplars: [{path, box}]``), which are part
of :meth:`config` and therefore of the cache key. Install (GPU env only, never into a running
job's venv): ``pip install "transformers<4.50" timm addict yapf==0.40.1 safetensors
huggingface_hub``; weights download on first use. Nothing heavy is imported at module import.

Gate G-A prompting hooks (all off by default; ``config()`` is unchanged while they are off, so
existing detection caches stay valid):

* ``negative_text_prompts``: alias of ``negative_texts`` (background distractors such as
  "leaves", "branches", "shadows"), merged in order, duplicates dropped.
* ``use_pseudo_exemplars``: two passes. Pass 1 detects with text only; the ``pseudo_exemplar_top_k``
  most confident boxes over *all* frames of the call (score >= ``pseudo_exemplar_min_score``)
  become visual exemplars for pass 2 on every frame, so each view is prompted with the same
  appearance. CountGD++ takes one exemplar image, so crops from several frames are pasted (with
  ``pseudo_exemplar_context`` of their surroundings, at native scale) side by side on one mosaic
  image; crops that all come from one frame use that frame directly. With no confident box the
  pass-1 output is returned unchanged. User exemplars take precedence: then pass 2 is skipped.
  The selection spans the frames of one ``detect`` call: all views when ``detector_batch_size``
  is 0 (the default), and only the cache misses when the detection cache is partly warm.
* ``tile_grid`` (2 = 2x2) or ``tile_size`` px, with ``tile_overlap``: overlapping crops are run
  in memory (no temp files), boxes mapped back and merged by seam join + NMS
  (``countonce.detect.tiling.merge_boxes``); ``tile_include_full`` adds the whole frame too.
  Use these instead of the generic ``Config.tile_size`` wrapper, never both.

``last_prompting`` describes what the last ``detect`` call did (tiles, exemplars chosen, fallback).
"""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from countonce.detect._grounding import ModelUnavailableError
from countonce.detect.base import Exemplar
from countonce.detect.prompts import parse_prompt
from countonce.detect.tiling import merge_boxes, tile_origins, tile_windows
from countonce.types import Detection, Frame

REPO_ID = "nikigoli/CountGDPlusPlus"

CountFn = Callable[..., Mapping[str, Any]]
Window = tuple[int, int, int, int]
# per frame: (boxes (n,4) xyxy frame pixels, scores (n,)), score-sorted descending
FrameBoxes = tuple[np.ndarray, np.ndarray]


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def grid_windows(width: int, height: int, grid: int, overlap: float) -> list[Window]:
    """``grid`` x ``grid`` overlapping windows covering the frame (adjacent ones share
    ``overlap`` of a window), as (x0, y0, x1, y1) pixels."""
    if grid <= 1:
        return [(0, 0, width, height)]
    tw = min(width, int(np.ceil(width / (grid - (grid - 1) * overlap))))
    th = min(height, int(np.ceil(height / (grid - (grid - 1) * overlap))))
    return [
        (x, y, x + tw, y + th)
        for y in tile_origins(height, th, overlap)
        for x in tile_origins(width, tw, overlap)
    ]


def cxcywh_to_xyxy(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """Normalized (cx, cy, w, h) -> pixel (x0, y0, x1, y1), clipped to the image."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    x0 = (b[:, 0] - b[:, 2] / 2) * width
    y0 = (b[:, 1] - b[:, 3] / 2) * height
    x1 = (b[:, 0] + b[:, 2] / 2) * width
    y1 = (b[:, 1] + b[:, 3] / 2) * height
    out = np.stack([x0, y0, x1, y1], axis=1)
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, width)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, height)
    return out


class CountGDPPDetector:
    """``Detector`` protocol over CountGD++ with native negative text and visual exemplars."""

    name = "countgdpp"
    version = "countgdpp-hf-2026.1"
    supports_negatives = True  # the pipeline keeps the negatives in the prompt for us
    native_negatives = True  # ...and must not run its own two-caption suppression

    def __init__(
        self,
        repo_id: str = REPO_ID,
        revision: str | None = None,
        device: str = "cuda",
        floor: float = 0.05,
        negative_texts: Sequence[str] = (),
        negative_exemplars: Sequence[Mapping[str, Any]] = (),
        model: Any = None,
        count_fn: CountFn | None = None,
        *,
        negative_text_prompts: Sequence[str] = (),
        use_pseudo_exemplars: bool = False,
        pseudo_exemplar_top_k: int = 3,
        pseudo_exemplar_min_score: float = 0.5,
        pseudo_exemplar_context: float = 0.25,
        tile_grid: int = 0,
        tile_size: int = 0,
        tile_overlap: float = 0.2,
        tile_nms_iou: float = 0.5,
        tile_include_full: bool = True,
    ) -> None:
        self.repo_id = repo_id
        self.revision = revision
        self.device = device
        self.floor = float(floor)
        self.negative_texts: list[str] = []
        for t in [*negative_texts, *negative_text_prompts]:
            t = str(t).strip()
            if t and t not in self.negative_texts:
                self.negative_texts.append(t)
        if pseudo_exemplar_top_k < 1:
            raise ValueError("pseudo_exemplar_top_k must be >= 1")
        if not 0.0 <= pseudo_exemplar_min_score <= 1.0 or pseudo_exemplar_context < 0:
            raise ValueError("pseudo_exemplar_min_score must be in [0, 1], context >= 0")
        if tile_grid < 0 or tile_size < 0 or not 0.0 <= tile_overlap < 1.0:
            raise ValueError("tile_grid / tile_size must be >= 0 and tile_overlap in [0, 1)")
        if tile_grid > 1 and tile_size > 0:
            raise ValueError("set tile_grid or tile_size, not both")
        self.use_pseudo_exemplars = bool(use_pseudo_exemplars)
        self.pseudo_exemplar_top_k = int(pseudo_exemplar_top_k)
        self.pseudo_exemplar_min_score = float(pseudo_exemplar_min_score)
        self.pseudo_exemplar_context = float(pseudo_exemplar_context)
        self.tile_grid = int(tile_grid)
        self.tile_size = int(tile_size)
        self.tile_overlap = float(tile_overlap)
        self.tile_nms_iou = float(tile_nms_iou)
        self.tile_include_full = bool(tile_include_full)
        self.last_prompting: dict[str, Any] = {}
        self.negative_exemplars: list[tuple[Path, list[float]]] = [
            (Path(e["path"]), [float(v) for v in e["box"]]) for e in negative_exemplars
        ]
        for _, box in self.negative_exemplars:
            if len(box) != 4 or not (0 <= box[0] < box[2] and 0 <= box[1] < box[3]):
                raise ValueError(f"negative exemplar box must be xyxy pixels, got {box}")
        self._model = model
        self._count = count_fn
        self.compile_mode = "off"  # optim.configure_inference sets it; no compile path yet

    def config(self) -> dict[str, object]:
        """Everything that changes the raw output; part of the detection cache key."""
        cfg: dict[str, object] = {
            "repo_id": self.repo_id,
            "revision": self.revision,
            "floor": self.floor,
            "negative_texts": sorted(self.negative_texts),
            "negative_exemplars": [[_file_sha(path), box] for path, box in self.negative_exemplars],
        }
        # only when switched on, so the cache key of the default detector does not change
        if self.use_pseudo_exemplars:
            cfg["pseudo_exemplars"] = {
                "top_k": self.pseudo_exemplar_top_k,
                "min_score": self.pseudo_exemplar_min_score,
                "context": self.pseudo_exemplar_context,
            }
        if self._tiled:
            cfg["tiling"] = {
                "grid": self.tile_grid,
                "size": self.tile_size,
                "overlap": self.tile_overlap,
                "nms_iou": self.tile_nms_iou,
                "include_full": self.tile_include_full,
            }
        return cfg

    @property
    def _tiled(self) -> bool:
        return self.tile_grid > 1 or self.tile_size > 0

    def windows(self, width: int, height: int) -> list[Window]:
        """Inference windows of one frame: the whole frame unless tiling is on."""
        if self.tile_grid > 1:
            wins = grid_windows(width, height, self.tile_grid, self.tile_overlap)
        elif self.tile_size > 0:
            wins = tile_windows(width, height, self.tile_size, self.tile_overlap)
        else:
            return [(0, 0, width, height)]
        if len(wins) > 1 and self.tile_include_full:
            wins = [(0, 0, width, height), *wins]
        return wins

    # ------------------------------------------------------------------ model
    def _load(self) -> tuple[Any, CountFn]:
        """Download (once) and build the model; heavy imports live only here."""
        if self._model is not None and self._count is not None:
            return self._model, self._count
        try:
            from huggingface_hub import snapshot_download
        except ImportError as e:  # pragma: no cover - environment dependent
            raise ModelUnavailableError("CountGD++ needs huggingface_hub (GPU env)") from e
        repo = snapshot_download(self.repo_id, revision=self.revision)
        if repo not in sys.path:
            sys.path.insert(0, repo)  # the HF repo bundles its inference code (countgdpp.py)
        try:
            from countgdpp import CountGDPlusPlus, count  # type: ignore[import-not-found]
        except ImportError as e:  # pragma: no cover - environment dependent
            raise ModelUnavailableError(f"CountGD++ code not importable from {repo}: {e}") from e
        pin = {} if self.revision is None else {"revision": self.revision}  # code and weights agree
        model = CountGDPlusPlus.from_pretrained(self.repo_id, **pin)
        model = model.to(self.device).eval()
        self._model, self._count = model, count
        return model, count

    # ------------------------------------------------------------------ prompts
    def _query(self, prompt: str) -> tuple[str, list[str]]:
        """Positive caption and negative texts from the prompt plus the configured negatives."""
        text, negs = "", []
        if prompt.strip():
            parsed = parse_prompt(prompt.strip().rstrip(" ."))
            text = ", ".join(p for p in parsed.positives if p)
            negs = list(parsed.negatives)
        for t in self.negative_texts:
            if t not in negs:
                negs.append(t)
        return text, negs

    def _negative_visuals(self) -> tuple[list[list[list[float]]], list[Any]]:
        """One (boxes, image) entry per negative-exemplar image, in first-seen order."""
        from PIL import Image

        groups: dict[Path, list[list[float]]] = {}
        for path, box in self.negative_exemplars:
            groups.setdefault(path, []).append(box)
        boxes, images = [], []
        for path, bxs in groups.items():
            with Image.open(path) as im:
                images.append(im.convert("RGB"))
            boxes.append(bxs)
        return boxes, images

    @staticmethod
    def _positive_visuals(
        exemplars: Sequence[Exemplar] | None,
    ) -> tuple[list[list[float]] | None, Any]:
        """CountGD++ takes one exemplar image; extra exemplars must share the first one's image."""
        if not exemplars:
            return None, None
        from PIL import Image

        first = exemplars[0]
        if first.path is None:
            raise ValueError("CountGD++ exemplars need Exemplar.path (the source image)")
        same = [e for e in exemplars if e.path == first.path]
        with Image.open(first.path) as im:
            image = im.convert("RGB")
        return [list(map(float, e.box_xyxy)) for e in same], image

    # ------------------------------------------------------------------ detect
    def _run_frame(self, image: Any, count: CountFn, model: Any, **kw: Any) -> FrameBoxes:
        """One frame, tile by tile when tiling is on -> score-sorted (boxes, scores)."""
        width, height = image.size
        wins = self.windows(width, height)
        boxes: list[np.ndarray] = []
        scores: list[float] = []
        for x0, y0, x1, y1 in wins:
            whole = (x0, y0, x1, y1) == (0, 0, width, height)
            crop = image if whole else image.crop((x0, y0, x1, y1))
            res = count(model, crop, conf_thresh=self.floor, **kw)
            b = cxcywh_to_xyxy(np.asarray(res.get("boxes", np.zeros((0, 4)))), x1 - x0, y1 - y0)
            sc = np.asarray(res.get("scores", np.zeros(0)), float).reshape(-1)
            for bi, si in zip(b, sc.tolist(), strict=True):
                if si >= self.floor:
                    boxes.append(bi + np.array([x0, y0, x0, y0], float))
                    scores.append(float(si))
        if len(wins) > 1 and boxes:
            size = (width, height)
            boxes, scores = merge_boxes(boxes, scores, wins, size, "nms", self.tile_nms_iou)
        if not boxes:
            return np.zeros((0, 4)), np.zeros(0)
        arr, sc_arr = np.stack(boxes), np.asarray(scores, float)
        order = np.argsort(-sc_arr, kind="stable")
        return arr[order], sc_arr[order]

    def _run_all(
        self, images: Sequence[Any], count: CountFn, model: Any, **kw: Any
    ) -> list[FrameBoxes]:
        return [self._run_frame(im, count, model, **kw) for im in images]

    def _pick_pseudo(
        self, frames: Sequence[Frame], raw: Sequence[FrameBoxes]
    ) -> list[tuple[int, np.ndarray, float]]:
        """Top-k confident boxes over all frames as (frame index, box, score), best first."""
        cands = []
        for fi, (boxes, scores) in enumerate(raw):
            for bi, (b, sc) in enumerate(zip(boxes, scores.tolist(), strict=True)):
                if sc >= self.pseudo_exemplar_min_score and b[2] - b[0] >= 2 and b[3] - b[1] >= 2:
                    cands.append((-sc, frames[fi].id, bi, fi, b))
        cands.sort(key=lambda c: c[:3])
        return [(fi, b, -neg) for neg, _, _, fi, b in cands[: self.pseudo_exemplar_top_k]]

    def _exemplar_image(
        self, images: Sequence[Any], picks: Sequence[tuple[int, np.ndarray, float]]
    ) -> tuple[Any, list[list[float]]]:
        """One exemplar image + its boxes: the source frame, or a mosaic of context crops."""
        from PIL import Image

        if len({fi for fi, _, _ in picks}) == 1:
            return images[picks[0][0]], [[float(v) for v in b] for _, b, _ in picks]
        pad = 8
        ctx = self.pseudo_exemplar_context
        crops, rel = [], []
        for fi, b, _ in picks:
            im = images[fi]
            cw, ch = (b[2] - b[0]) * ctx, (b[3] - b[1]) * ctx
            x0, y0 = max(int(np.floor(b[0] - cw)), 0), max(int(np.floor(b[1] - ch)), 0)
            x1 = min(int(np.ceil(b[2] + cw)), im.size[0])
            y1 = min(int(np.ceil(b[3] + ch)), im.size[1])
            crops.append(im.crop((x0, y0, x1, y1)))
            rel.append(np.asarray(b, float) - np.array([x0, y0, x0, y0], float))
        width = sum(c.size[0] for c in crops) + pad * (len(crops) + 1)
        height = max(c.size[1] for c in crops) + 2 * pad
        mosaic = Image.new("RGB", (width, height), (128, 128, 128))
        out_boxes: list[list[float]] = []
        x = pad
        for c, b in zip(crops, rel, strict=True):
            mosaic.paste(c, (x, pad))
            out_boxes.append([float(v) for v in b + np.array([x, pad, x, pad], float)])
            x += c.size[0] + pad
        return mosaic, out_boxes

    def detect(
        self,
        frames: Sequence[Frame],
        prompt: str,
        exemplars: Sequence[Exemplar] | None = None,
    ) -> list[Detection]:
        from PIL import Image

        text, negs = self._query(prompt)
        ex_boxes, ex_image = self._positive_visuals(exemplars)
        if not text and not ex_boxes:
            raise ValueError("CountGD++ needs a text prompt or an exemplar box")
        nv_boxes, nv_images = self._negative_visuals()
        # Text negatives first, then one text-less entry per negative-exemplar image (the
        # wrapper gives a negative without text the empty caption).
        neg_texts = negs + [""] * len(nv_boxes)
        neg_boxes: list[Any] = [None] * len(negs) + nv_boxes
        neg_images: list[Any] = [None] * len(negs) + nv_images
        neg_kw: dict[str, Any] = {
            "negative_texts": neg_texts or None,
            "negative_exemplar_boxes": neg_boxes if nv_boxes else None,
            "negative_exemplar_images": neg_images if nv_boxes else None,
        }
        model, count = self._load()
        label = text or "exemplar"
        images: list[Any] = []
        for f in frames:
            with Image.open(f.path) as im:
                images.append(im.convert("RGB"))
        info: dict[str, Any] = {"windows": [len(self.windows(*i.size)) for i in images]}
        prompt_kw: dict[str, Any] = {"text": text, **neg_kw}
        raw = self._run_all(
            images, count, model, exemplar_boxes=ex_boxes, exemplar_image=ex_image, **prompt_kw
        )
        if self.use_pseudo_exemplars:
            if ex_boxes:
                info["pseudo_exemplars"] = "skipped_user_exemplars"
            elif not (picks := self._pick_pseudo(frames, raw)):
                info["pseudo_exemplars"] = "fallback_no_confident_box"
            else:
                pimg, pboxes = self._exemplar_image(images, picks)
                info["pseudo_exemplars"] = "used"
                info["pseudo_exemplar_boxes"] = [
                    {"frame_id": frames[fi].id, "box": [float(v) for v in b], "score": sc}
                    for fi, b, sc in picks
                ]
                raw = self._run_all(
                    images, count, model, exemplar_boxes=pboxes, exemplar_image=pimg, **prompt_kw
                )
        self.last_prompting = info
        out: list[Detection] = []
        for f, img, (boxes, scores) in zip(frames, images, raw, strict=True):
            if img.size != (f.width, f.height):  # boxes in the frame's declared pixels
                sx, sy = f.width / img.size[0], f.height / img.size[1]
                boxes = boxes * np.array([sx, sy, sx, sy])
            for k, (b, sc) in enumerate(zip(boxes, scores.tolist(), strict=True)):
                out.append(
                    Detection(
                        id=Detection.make_id(f.id, k),
                        frame_id=f.id,
                        score=float(sc),
                        box_xyxy=np.asarray(b, float),
                        label=label,
                    )
                )
        return out
