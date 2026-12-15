"""SAM 3 detector adapter (Meta, "Segment Anything with Concepts"; HF ``facebook/sam3``).

SAM 3 does promptable concept segmentation: given a short noun phrase and/or box prompts on the
image, it returns *every* matching instance as a box, a mask and a score. That is the detector
interface here, plus masks, so ``Detection.mask`` is filled directly and the separate SAM 2 mask
producer (``countonce.detect.masks``) is not needed for these detections.

Weights are gated under the SAM License (see ``docs/MODEL_CARD.md``): accept the terms on the
Hugging Face model page and authenticate (``hf auth login``) before first use. Loading goes
through ``transformers`` (``Sam3Processor`` + ``Sam3Model``, transformers >= 5); torch and
transformers are imported only inside :meth:`Sam3Detector._load` and :meth:`Sam3Detector._infer`.

Prompts:

* **Text.** One noun phrase per forward pass ("apple"). A GroundingDINO-style caption with several
  phrases ("apple . pear .") is split on ``.``; each phrase is run separately and the union is
  NMS-merged (``multi_phrase_nms_iou``). Text negatives ("apples, not leaves") are not
  phrase-scored, so ``supports_negatives`` is False and the pipeline warns and ignores them.
* **Positive exemplar boxes** (``exemplars``) and **negative exemplar boxes**
  (``negative_exemplars`` option, ``[{"box": [x0, y0, x1, y1], "frame_id": int}]`` or with
  ``"sha256"`` instead of ``"frame_id"``). SAM 3 box prompts are *in-image*: a box can only prompt
  the photo it was drawn on. A box is therefore applied to the frame it belongs to (matched by
  ``sha256`` when both sides have one, else by ``frame_id``); other frames run text only. A frame
  with neither a text prompt nor a positive in-frame box raises ``ValueError`` (an exemplar-only
  query is routed to OWLv2 by ``countonce.pipeline.build_exemplar_detector``).

Every instance with score >= ``floor`` is kept so thresholds can be swept later
(``filter_by_score``). Scores are SAM 3's instance scores (query score times the image-level
presence score). Masks are HxW bool at the frame's pixel size, upsampled ``mask_chunk``
instances at a time (see :func:`postprocess`); set ``return_masks=False`` to skip them.
Caveat: the detection cache (``countonce.detect.cache``) stores boxes and scores only, as for
every detector, so detections served from a warm cache carry no SAM 3 mask; with
``Config.masks != "none"`` the configured mask producer then fills them from the boxes.

``last_prompting`` describes what the last ``detect`` call did per frame (phrases, boxes used).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from countonce.detect._grounding import ModelUnavailableError
from countonce.detect.base import Exemplar, nms_per_frame
from countonce.detect.groundingdino import cached_revision
from countonce.types import Detection, Frame

SAM3_MODEL_ID = "facebook/sam3"
DTYPES = ("float32", "bfloat16", "float16")

Box = tuple[float, float, float, float]


def noun_phrases(prompt: str) -> list[str]:
    """Split a prompt into SAM 3 noun phrases: ``"Apple . pear ."`` -> ``["apple", "pear"]``."""
    return [p.strip().lower() for p in re.split(r"\s*\.\s*", prompt) if p.strip()]


def _parse_negatives(items: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for it in items or []:
        box = [float(v) for v in it["box"]]
        if len(box) != 4 or box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"negative exemplar box must be xyxy with positive area, got {box}")
        if it.get("frame_id") is None and it.get("sha256") is None:
            raise ValueError("a negative exemplar needs 'frame_id' or 'sha256' (its photo)")
        out.append(
            {
                "box": box,
                "frame_id": None if it.get("frame_id") is None else int(it["frame_id"]),
                "sha256": it.get("sha256"),
            }
        )
    return out


def _on_frame(frame: Frame, frame_id: int | None, sha256: str | None) -> bool:
    """Whether a box drawn on (frame_id, sha256) belongs to ``frame``: sha256 wins when both set."""
    if sha256 is not None and frame.sha256:
        return sha256 == frame.sha256
    return frame_id is not None and frame_id == frame.id


def postprocess(
    outputs: Any,
    height: int,
    width: int,
    floor: float,
    mask_threshold: float = 0.5,
    return_masks: bool = True,
    mask_chunk: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Raw ``Sam3Model`` outputs (batch 1) -> (scores (n,), xyxy px boxes (n,4), masks (n,H,W)).

    Same maths as ``Sam3Processor.post_process_instance_segmentation`` (score = sigmoid(query
    logit) x sigmoid(presence logit); boxes are normalized xyxy scaled to pixels; masks are the
    sigmoid upsampled bilinearly and thresholded), but the upsampling runs ``mask_chunk`` instances
    at a time and moves each chunk to the CPU as bool. The stock call upsamples every kept mask at
    once in float32 on the GPU: ~96 MB per instance on a 6000x4000 photo, on top of ~3.2 GB of
    fp32 weights, so an 8 GB card runs out at a few dozen instances (the Q2 smoke frame had 59
    above the 0.05 floor; ``results/sam3_smoke/smoke.json``).
    """
    import torch

    logits = outputs.pred_logits[0].float()
    scores = logits.sigmoid()
    presence = getattr(outputs, "presence_logits", None)
    if presence is not None:
        scores = scores * presence[0].float().sigmoid()
    keep = scores > floor
    scores_k = scores[keep]
    boxes = outputs.pred_boxes[0][keep].float()
    scale = torch.tensor([width, height, width, height], dtype=boxes.dtype, device=boxes.device)
    boxes = boxes * scale
    s_np = np.asarray(scores_k.cpu().numpy(), dtype=np.float64)
    b_np = np.asarray(boxes.cpu().numpy(), dtype=np.float64).reshape(-1, 4)
    if not return_masks:
        return s_np, b_np, None
    low = outputs.pred_masks[0][keep]  # (n, h, w) logits
    masks = np.zeros((len(s_np), height, width), dtype=bool)
    for i in range(0, len(s_np), mask_chunk):
        chunk = low[i : i + mask_chunk].float().sigmoid().unsqueeze(0)
        up = torch.nn.functional.interpolate(
            chunk, size=(height, width), mode="bilinear", align_corners=False
        )[0]
        masks[i : i + len(chunk[0])] = (up > mask_threshold).cpu().numpy()
        del up
    return s_np, b_np, masks


class Sam3Detector:
    name = "sam3"
    supports_negatives = False  # text negatives: no per-phrase scores (negative *boxes* are fine)
    supports_exemplars = True
    multi_phrase_nms_iou = 0.5

    def __init__(
        self,
        model_id: str = SAM3_MODEL_ID,
        revision: str | None = None,
        floor: float = 0.05,
        mask_threshold: float = 0.5,
        device: str = "cuda",
        dtype: str = "float32",
        return_masks: bool = True,
        mask_chunk: int = 4,
        negative_exemplars: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        if dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {DTYPES}, got {dtype!r}")
        if not 0.0 <= floor < 1.0:
            raise ValueError("floor must be in [0, 1)")
        self.model_id = model_id
        self.revision = revision
        self.floor = floor
        self.mask_threshold = mask_threshold
        self.device = device
        self.dtype = dtype
        self.return_masks = return_masks
        if mask_chunk < 1:
            raise ValueError("mask_chunk must be >= 1")
        self.mask_chunk = mask_chunk
        self.negative_exemplars = _parse_negatives(negative_exemplars)
        self._model: Any = None
        self._processor: Any = None
        self.last_prompting: list[dict[str, object]] = []

    @property
    def version(self) -> str:
        """Model id plus the pinned or locally cached revision (part of the cache key)."""
        rev = self.revision or cached_revision(self.model_id)
        if rev is None and self._model is not None:
            rev = getattr(getattr(self._model, "config", None), "_commit_hash", None)
        return f"hf:{self.model_id}@{rev or 'unresolved'}"

    def config(self) -> dict[str, object]:
        # mask_chunk and return_masks change memory use only; masks are not cached
        cfg: dict[str, object] = {
            "floor": self.floor,
            "mask_threshold": self.mask_threshold,
            "dtype": self.dtype,
        }
        if self.negative_exemplars:
            cfg["negative_exemplars"] = self.negative_exemplars
        return cfg

    def _load(self) -> Any:
        """Load processor and model once (needs the gated weights; not exercised in unit tests)."""
        if self._model is not None:
            return self._model
        import torch
        from transformers import Sam3Model, Sam3Processor

        if self.device.startswith("cuda") and not torch.cuda.is_available():
            self.device = "cpu"
        rev = self.revision or cached_revision(self.model_id)
        kw: dict[str, Any] = {} if rev is None else {"revision": rev}
        try:
            self._processor = Sam3Processor.from_pretrained(self.model_id, **kw)
            model = Sam3Model.from_pretrained(self.model_id, **kw)
        except OSError as e:  # gated repo without access, no auth, or no network and no cache
            raise ModelUnavailableError(
                f"cannot load {self.model_id}: {e}. Accept the SAM License on the model page and "
                "run `hf auth login`; see docs/MODEL_CARD.md"
            ) from e
        self._model = model.to(self.device, dtype=getattr(torch, self.dtype)).eval()  # type: ignore[arg-type]
        return self._model

    def _infer(
        self,
        frame: Frame,
        phrase: str | None,
        boxes: Sequence[Box],
        labels: Sequence[int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """One forward pass: (scores (n,), boxes xyxy px (n,4), masks (n,H,W) bool or None)."""
        import torch
        from PIL import Image

        model = self._load()
        with Image.open(frame.path) as im:
            image = im.convert("RGB")
        kw: dict[str, Any] = {"images": image, "return_tensors": "pt"}
        if phrase:
            kw["text"] = phrase
        if boxes:
            kw["input_boxes"] = [[list(b) for b in boxes]]
            kw["input_boxes_labels"] = [list(labels)]
        inputs = self._processor(**kw).to(self.device)
        if "pixel_values" in inputs and self.dtype != "float32":
            inputs["pixel_values"] = inputs["pixel_values"].to(getattr(torch, self.dtype))
        with torch.inference_mode():
            outputs = model(**inputs)
            return postprocess(
                outputs,
                image.height,
                image.width,
                self.floor,
                self.mask_threshold,
                self.return_masks,
                self.mask_chunk,
            )

    def _frame_boxes(
        self, frame: Frame, exemplars: Sequence[Exemplar] | None
    ) -> tuple[list[Box], list[int]]:
        boxes: list[Box] = []
        labels: list[int] = []
        for e in exemplars or []:
            if _on_frame(frame, e.frame_id, e.sha256):
                boxes.append(tuple(float(v) for v in e.box_xyxy))  # type: ignore[arg-type]
                labels.append(1)
        for n in self.negative_exemplars:
            if _on_frame(frame, n["frame_id"], n["sha256"]):
                boxes.append(tuple(n["box"]))
                labels.append(0)
        return boxes, labels

    def detect(
        self,
        frames: Sequence[Frame],
        prompt: str,
        exemplars: Sequence[Exemplar] | None = None,
    ) -> list[Detection]:
        phrases = noun_phrases(prompt)
        self.last_prompting = []
        out: list[Detection] = []
        for f in frames:
            boxes, labels = self._frame_boxes(f, exemplars)
            n_pos = sum(labels)
            if not phrases and n_pos == 0:
                raise ValueError(
                    f"sam3 needs a text prompt or a positive exemplar box on frame {f.id}; "
                    "box prompts only apply to the photo they were drawn on"
                )
            passes: list[str | None] = list(phrases) if phrases else [None]
            parts = [(p, *self._infer(f, p, boxes, labels)) for p in passes]
            dets: list[Detection] = []
            k = 0
            for phrase, scores, bx, masks in parts:
                w, h = f.width, f.height
                bx[:, [0, 2]] = bx[:, [0, 2]].clip(0, w)
                bx[:, [1, 3]] = bx[:, [1, 3]].clip(0, h)
                for i in range(len(scores)):
                    if scores[i] < self.floor or bx[i, 2] <= bx[i, 0] or bx[i, 3] <= bx[i, 1]:
                        continue
                    m = None if masks is None else masks[i]
                    if m is not None and m.shape != (h, w):
                        raise ValueError(f"mask shape {m.shape} != frame {(h, w)} on frame {f.id}")
                    dets.append(
                        Detection(
                            id=Detection.make_id(f.id, k),
                            frame_id=f.id,
                            score=float(scores[i]),
                            box_xyxy=bx[i].copy(),
                            mask=m,
                            label=phrase,
                        )
                    )
                    k += 1
            if len(parts) > 1:
                dets = nms_per_frame(dets, self.multi_phrase_nms_iou)
            self.last_prompting.append(
                {
                    "frame_id": f.id,
                    "phrases": phrases,
                    "positive_boxes": n_pos,
                    "negative_boxes": len(labels) - n_pos,
                    "detections": len(dets),
                }
            )
            out.extend(dets)
        return out
