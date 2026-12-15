"""Instance-mask producers for mask lifting (PLAN 8.2 optional ``masks.py``, 9.6 ablation).

``lift.py`` uses ``Detection.mask`` when ``Config.lift_region == "mask"``; this module fills it.
``BoxFillMaskProducer`` is deterministic and dependency-free (every pixel in the box). The SAM
adapter imports ``sam2`` lazily and needs a checkpoint path from config; without one, ``sam``
mode uses SAM 2.1 through Hugging Face ``transformers`` (``Sam2HfMaskProducer``); ``sam3`` mode
prompts SAM 3's box head with each box (``Sam3TrackerMaskProducer``) and stores the masks on a
downscaled grid (``mask_grid_shape``).
Masks are cached per frame, keyed by frame hash, detector, mask model, version and the boxes.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from countonce.errors import CountOnceError
from countonce.types import Detection, Frame


class MaskModelUnavailable(CountOnceError):
    """The mask model's package or weights are missing."""


@runtime_checkable
class MaskProducer(Protocol):
    name: str

    @property
    def version(self) -> str: ...

    def masks(self, image: np.ndarray, boxes: Sequence[Sequence[float]]) -> list[np.ndarray]:
        """One bool mask per xyxy pixel box, in order: HxW, or a uniformly downscaled grid of
        it (:func:`mask_grid_shape`), which consumers map back by the ratio of the shapes."""
        ...


def box_to_mask(box: Sequence[float], height: int, width: int) -> np.ndarray:
    x0, y0, x1, y1 = (float(v) for v in box)
    m = np.zeros((height, width), bool)
    xa, xb = max(int(np.floor(x0)), 0), min(int(np.ceil(x1)), width)
    ya, yb = max(int(np.floor(y0)), 0), min(int(np.ceil(y1)), height)
    if xb > xa and yb > ya:
        m[ya:yb, xa:xb] = True
    return m


class BoxFillMaskProducer:
    """Deterministic producer: the mask is the box rectangle. Used for tests and the ablation."""

    name = "box_fill"
    version = "1"

    def masks(self, image: np.ndarray, boxes: Sequence[Sequence[float]]) -> list[np.ndarray]:
        h, w = image.shape[:2]
        return [box_to_mask(b, h, w) for b in boxes]


class SamMaskProducer:
    """SAM 2 box-prompted masks. ``sam2`` and the checkpoint are required, loaded lazily."""

    name = "sam2"

    def __init__(self, checkpoint: Path | str | None, model_cfg: str = "sam2_hiera_s.yaml") -> None:
        self.checkpoint = None if checkpoint is None else Path(checkpoint)
        self.model_cfg = model_cfg
        self.version = model_cfg
        self._predictor: object | None = None

    def _load(self) -> object:
        if self._predictor is not None:
            return self._predictor
        if self.checkpoint is None or not self.checkpoint.is_file():
            raise MaskModelUnavailable(
                f"SAM weights not found at {self.checkpoint!r}; set Config.mask_checkpoint to a "
                "SAM 2 checkpoint such as sam2_hiera_small.pt (see docs/GATES.md)"
            )
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as e:
            raise MaskModelUnavailable("the 'sam2' package is not installed") from e
        self._predictor = SAM2ImagePredictor(build_sam2(self.model_cfg, str(self.checkpoint)))
        return self._predictor

    def masks(self, image: np.ndarray, boxes: Sequence[Sequence[float]]) -> list[np.ndarray]:
        if not len(boxes):
            return []
        pred = self._load()
        pred.set_image(image)  # type: ignore[attr-defined]
        out: list[np.ndarray] = []
        for b in boxes:
            m, _, _ = pred.predict(  # type: ignore[attr-defined]
                box=np.asarray(b, dtype=np.float32), multimask_output=False
            )
            out.append(np.asarray(m[0]).astype(bool))
        return out


class Sam2HfMaskProducer:
    """SAM 2.1 box-prompted masks through Hugging Face ``transformers`` (Apache-2.0, ungated).

    One batched box prompt per frame; of the three candidate masks per box the one with the best
    predicted IoU is kept, then clipped to its box. ``transformers`` and torch are imported lazily.
    """

    name = "sam2_hf"

    def __init__(
        self,
        model_id: str = "facebook/sam2.1-hiera-small",
        revision: str | None = None,
        device: str = "cuda",
        model: object | None = None,
        processor: object | None = None,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.device = device
        self._model = model
        self._processor = processor

    @property
    def version(self) -> str:
        rev = self.revision
        if rev is None:
            from countonce.detect.groundingdino import cached_revision

            rev = cached_revision(self.model_id)
        return f"hf:{self.model_id}@{rev or 'unresolved'}"

    def _load(self) -> tuple[object, object]:
        if self._model is not None and self._processor is not None:
            return self._model, self._processor
        try:
            import torch
            from transformers import Sam2Model, Sam2Processor
        except ImportError as e:
            raise MaskModelUnavailable(
                "SAM 2.1 via Hugging Face needs 'transformers' (>=4.56) and torch; "
                "install them, or set Config.mask_checkpoint to use the 'sam2' package"
            ) from e
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            self.device = "cpu"
        kw: dict[str, Any] = {} if self.revision is None else {"revision": self.revision}
        self._processor = Sam2Processor.from_pretrained(self.model_id, **kw)
        self._model = Sam2Model.from_pretrained(self.model_id, **kw).to(self.device).eval()  # type: ignore[arg-type]
        return self._model, self._processor

    def masks(self, image: np.ndarray, boxes: Sequence[Sequence[float]]) -> list[np.ndarray]:
        if not len(boxes):
            return []
        model, processor = self._load()
        import torch

        h, w = image.shape[:2]
        inputs = processor(  # type: ignore[operator]
            images=image,
            input_boxes=[[[float(v) for v in b] for b in boxes]],
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            out = model(**inputs, multimask_output=True)  # type: ignore[operator]
        # (1, n_boxes, 3, H, W) bool masks at the original size; scores (1, n_boxes, 3)
        post = processor.post_process_masks(  # type: ignore[attr-defined]
            out.pred_masks.cpu(), inputs["original_sizes"].cpu(), binarize=True
        )[0]
        best = out.iou_scores.float().cpu()[0].argmax(dim=-1)
        res: list[np.ndarray] = []
        for i, b in enumerate(boxes):
            m = post[i, int(best[i])].numpy().astype(bool)
            res.append(m & box_to_mask(b, h, w))
        return res


def mask_grid_shape(height: int, width: int, max_side: int | None) -> tuple[int, int]:
    """Shape of a mask stored on a uniformly downscaled grid of a ``height x width`` frame.

    ``max_side`` None (or at least the frame's long side) keeps the frame size. Consumers map a
    mask back to frame pixels by the ratio of the two shapes (``lift.py``, ``merge.match``)."""
    if max_side is None or max(height, width) <= max_side:
        return height, width
    s = max_side / max(height, width)
    return max(1, round(height * s)), max(1, round(width * s))


class Sam3TrackerMaskProducer:
    """SAM 3 box-prompted masks (``Sam3TrackerModel``, the SAM 2 style interactive head of
    ``facebook/sam3``; gated, SAM License, see ``docs/MODEL_CARD.md``).

    The image is encoded once; the boxes are decoded ``chunk`` at a time. Of the three candidate
    masks per box the one with the best predicted IoU is kept, then clipped to its box. Masks are
    returned on the grid of :func:`mask_grid_shape` (long side at most ``max_side``): SAM decodes
    masks at a quarter of its 1008 px input (288 px), and VGGT lifts on a 518 px grid, so a 512 px
    grid loses almost nothing, while a full-size 6000x4000 mask per detection (CountGD++ keeps
    about 190 raw boxes per photo) would not fit in memory at k = 20. ``transformers`` (>= 5) and
    torch are imported lazily.
    """

    name = "sam3_tracker"

    def __init__(
        self,
        model_id: str = "facebook/sam3",
        revision: str | None = None,
        device: str = "cuda",
        max_side: int | None = 512,
        chunk: int = 32,
        model: object | None = None,
        processor: object | None = None,
    ) -> None:
        if chunk < 1:
            raise ValueError("chunk must be >= 1")
        self.model_id = model_id
        self.revision = revision
        self.device = device
        self.max_side = max_side
        self.chunk = chunk
        self._model = model
        self._processor = processor
        self.last_seconds: float | None = None

    @property
    def version(self) -> str:
        rev = self.revision
        if rev is None:
            from countonce.detect.groundingdino import cached_revision

            rev = cached_revision(self.model_id)
        return f"hf:{self.model_id}@{rev or 'unresolved'}:max{self.max_side}"

    def _load(self) -> tuple[object, object]:
        if self._model is not None and self._processor is not None:
            return self._model, self._processor
        try:
            import torch
            from transformers import Sam3TrackerModel, Sam3TrackerProcessor
        except ImportError as e:
            raise MaskModelUnavailable(
                "SAM 3 box masks need 'transformers' (>= 5, Sam3TrackerModel) and torch"
            ) from e
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            self.device = "cpu"
        kw: dict[str, Any] = {} if self.revision is None else {"revision": self.revision}
        try:
            self._processor = Sam3TrackerProcessor.from_pretrained(self.model_id, **kw)
            model = Sam3TrackerModel.from_pretrained(self.model_id, **kw)
        except OSError as e:  # gated repo without access, or no network and no cache
            raise MaskModelUnavailable(f"cannot load {self.model_id}: {e}") from e
        self._model = model.to(self.device).eval()  # type: ignore[arg-type]
        return self._model, self._processor

    def masks(self, image: np.ndarray, boxes: Sequence[Sequence[float]]) -> list[np.ndarray]:
        if not len(boxes):
            return []
        import time

        import torch

        t0 = time.perf_counter()
        model, processor = self._load()
        h, w = image.shape[:2]
        mh, mw = mask_grid_shape(h, w, self.max_side)
        fy, fx = mh / h, mw / w
        inputs = processor(  # type: ignore[operator]
            images=image,
            input_boxes=[[[float(v) for v in b] for b in boxes]],
            return_tensors="pt",
        ).to(self.device)
        res: list[np.ndarray] = []
        with torch.inference_mode():
            emb = model.get_image_embeddings(inputs["pixel_values"])  # type: ignore[attr-defined]
            for i in range(0, len(boxes), self.chunk):
                out = model(  # type: ignore[operator]
                    image_embeddings=emb,
                    input_boxes=inputs["input_boxes"][:, i : i + self.chunk],
                    multimask_output=True,
                )
                # (1, n, 3, mh, mw) bool, upsampled straight to the storage grid
                post = processor.post_process_masks(  # type: ignore[attr-defined]
                    out.pred_masks.cpu(), [(mh, mw)], binarize=True
                )[0]
                best = out.iou_scores.float().cpu()[0].argmax(dim=-1)
                for j, b in enumerate(boxes[i : i + self.chunk]):
                    m = post[j, int(best[j])].numpy().astype(bool)
                    bb = (b[0] * fx, b[1] * fy, b[2] * fx, b[3] * fy)
                    res.append(m & box_to_mask(bb, mh, mw))
        self.last_seconds = time.perf_counter() - t0
        return res


def build_mask_producer(
    mode: str, checkpoint: Path | str | None = None, max_side: int | None = 512
) -> MaskProducer | None:
    if mode == "none":
        return None
    if mode == "box_fill":
        return BoxFillMaskProducer()
    if mode == "sam":
        if checkpoint is None:
            return Sam2HfMaskProducer()
        return SamMaskProducer(checkpoint)
    if mode == "sam3":
        return Sam3TrackerMaskProducer(max_side=max_side)
    raise ValueError(f"unknown masks mode {mode!r}")


def mask_cache_key(
    frame: Frame,
    detector: str,
    producer: MaskProducer,
    boxes: Sequence[Sequence[float]],
) -> str:
    payload = json.dumps(
        {
            "frame": frame.sha256,
            "detector": detector,
            "mask_model": producer.name,
            "mask_version": producer.version,
            "boxes": [[round(float(v), 3) for v in b] for b in boxes],
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


class MaskCache:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def path(self, key: str) -> Path:
        return self.root / f"{key}.npz"

    def get(self, key: str) -> list[np.ndarray] | None:
        try:
            with np.load(self.path(key)) as z:
                h, w = (int(v) for v in z["shape"])
                n = int(z["n"])
                bits = z["bits"]
                return [
                    np.unpackbits(bits[i], count=h * w).reshape(h, w).astype(bool) for i in range(n)
                ]
        except (OSError, ValueError, KeyError):
            return None

    def put(self, key: str, masks: Sequence[np.ndarray], shape: tuple[int, int]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        bits = np.stack([np.packbits(m.reshape(-1)) for m in masks]) if masks else np.zeros((0, 0))
        fd, tmp = tempfile.mkstemp(dir=self.root, suffix=".tmp")
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(fh, shape=np.array(shape), n=len(masks), bits=bits)
        os.replace(tmp, self.path(key))


def _load_rgb(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def attach_masks(
    detections: Sequence[Detection],
    frames: Sequence[Frame],
    producer: MaskProducer,
    detector: str,
    cache: MaskCache | None = None,
    stats: dict[str, int] | None = None,
) -> list[Detection]:
    """Return detections with ``mask`` set (boxed detections that lack one), order preserved."""
    by_frame = {f.id: f for f in frames}
    new: dict[str, np.ndarray] = {}
    groups: dict[int, list[Detection]] = {}
    for d in detections:
        if d.mask is None and d.box_xyxy is not None and d.frame_id in by_frame:
            groups.setdefault(d.frame_id, []).append(d)
    hits = misses = 0
    for fid, ds in groups.items():
        frame = by_frame[fid]
        boxes = [d.box_xyxy.tolist() for d in ds if d.box_xyxy is not None]
        key = mask_cache_key(frame, detector, producer, boxes)
        ms = cache.get(key) if cache is not None else None
        if ms is not None and len(ms) == len(ds):
            hits += 1
        else:
            misses += 1
            ms = producer.masks(_load_rgb(frame.path), boxes)
            if len(ms) != len(ds):
                raise ValueError(f"mask producer returned {len(ms)} masks for {len(ds)} boxes")
            if cache is not None:
                # masks may sit on a downscaled grid (mask_grid_shape): store their own shape
                shape = ms[0].shape if ms else (frame.height, frame.width)
                cache.put(key, ms, (int(shape[0]), int(shape[1])))
        for d, m in zip(ds, ms, strict=True):
            new[d.id] = m
    if stats is not None:
        stats["hits"] = stats.get("hits", 0) + hits
        stats["misses"] = stats.get("misses", 0) + misses
    return [replace(d, mask=new[d.id]) if d.id in new else d for d in detections]
