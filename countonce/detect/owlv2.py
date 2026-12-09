"""OWLv2 open-vocabulary detector adapter (Hugging Face ``transformers``).

Default model ``google/owlv2-base-patch16-ensemble`` (Apache-2.0). OWLv2 pads each image to a
square before resizing, so predicted boxes are relative to the padded square; they are scaled by
``max(width, height)`` and clipped back to the real image. Every score >= ``floor`` is kept so
thresholds can be swept later. Exemplars are unsupported (text only).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from countonce.detect.base import Exemplar
from countonce.detect.groundingdino import cached_revision
from countonce.types import Detection, Frame

OWL_MODEL_ID = "google/owlv2-base-patch16-ensemble"


class Owlv2Detector:
    name = "owlv2"
    supports_negatives = False

    def __init__(
        self,
        model_id: str = OWL_MODEL_ID,
        floor: float = 0.05,
        device: str = "cuda",
        query_template: str = "a photo of an {}",
    ) -> None:
        self.model_id = model_id
        self.floor = floor
        self.device = device
        self.query_template = query_template
        self._model: Any = None
        self._processor: Any = None

    @property
    def version(self) -> str:
        return f"hf:{self.model_id}@{cached_revision(self.model_id) or 'unresolved'}"

    def config(self) -> dict[str, object]:
        return {"floor": self.floor, "query_template": self.query_template}

    def _load(self) -> Any:
        if self._model is None:
            import torch
            from transformers import Owlv2ForObjectDetection, Owlv2Processor

            if self.device.startswith("cuda") and not torch.cuda.is_available():
                self.device = "cpu"
            self._processor = Owlv2Processor.from_pretrained(self.model_id)
            self._model = (
                Owlv2ForObjectDetection.from_pretrained(self.model_id).to(self.device).eval()  # type: ignore[arg-type]
            )
        return self._model

    def _infer(self, frame: Frame, prompt: str) -> tuple[np.ndarray, np.ndarray]:
        import torch
        from PIL import Image

        model = self._load()
        with Image.open(frame.path) as im:
            image = im.convert("RGB")
        text = [self.query_template.format(prompt.strip().rstrip(".").lower())]
        inputs = self._processor(text=[text], images=image, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = model(**inputs)
        side = max(image.width, image.height)
        res = self._processor.post_process_object_detection(
            outputs, threshold=self.floor, target_sizes=[(side, side)]
        )[0]
        scores = res["scores"].detach().float().cpu().numpy().astype(np.float64)
        boxes = res["boxes"].detach().float().cpu().numpy().astype(np.float64).reshape(-1, 4)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, image.width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, image.height)
        ok = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        return scores[ok], boxes[ok]

    def detect(
        self,
        frames: Sequence[Frame],
        prompt: str,
        exemplars: Sequence[Exemplar] | None = None,
    ) -> list[Detection]:
        out: list[Detection] = []
        for f in frames:
            scores, boxes = self._infer(f, prompt)
            out.extend(
                Detection(Detection.make_id(f.id, k), f.id, float(s), boxes[k])
                for k, s in enumerate(scores)
            )
        return out
