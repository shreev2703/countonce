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
from countonce.types import Detection, Frame

REPO_ID = "nikigoli/CountGDPlusPlus"

CountFn = Callable[..., Mapping[str, Any]]


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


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
    ) -> None:
        self.repo_id = repo_id
        self.revision = revision
        self.device = device
        self.floor = float(floor)
        self.negative_texts = [str(t).strip() for t in negative_texts if str(t).strip()]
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
        return {
            "repo_id": self.repo_id,
            "revision": self.revision,
            "floor": self.floor,
            "negative_texts": sorted(self.negative_texts),
            "negative_exemplars": [[_file_sha(path), box] for path, box in self.negative_exemplars],
        }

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
        model, count = self._load()
        label = text or "exemplar"
        out: list[Detection] = []
        for f in frames:
            with Image.open(f.path) as im:
                image = im.convert("RGB")
            res = count(
                model,
                image,
                text,
                exemplar_boxes=ex_boxes,
                exemplar_image=ex_image,
                negative_texts=neg_texts or None,
                negative_exemplar_boxes=neg_boxes if nv_boxes else None,
                negative_exemplar_images=neg_images if nv_boxes else None,
                conf_thresh=self.floor,
            )
            boxes = cxcywh_to_xyxy(
                np.asarray(res.get("boxes", np.zeros((0, 4)))), f.width, f.height
            )
            scores = np.asarray(res.get("scores", np.zeros(0)), float).reshape(-1)
            order = np.argsort(-scores, kind="stable")
            for k, i in enumerate(order.tolist()):
                if scores[i] < self.floor:
                    continue
                out.append(
                    Detection(
                        id=Detection.make_id(f.id, k),
                        frame_id=f.id,
                        score=float(scores[i]),
                        box_xyxy=boxes[i].astype(float),
                        label=label,
                    )
                )
        return out
