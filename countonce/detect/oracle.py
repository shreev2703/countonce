"""Oracle detector: serves ground-truth boxes from a file (EVALUATION ONLY, never a product path).

Used by the oracle-detection check (``bench.oracle``, docs/REPORT.md "Pre-registration: Q4 oracle
check") to ask what the counting stage does when the detector is perfect. The boxes file is::

    {"format": "countonce-oracle-boxes-2", "boxes": {"<pixel key>": [[x0, y0, x1, y1], ...]}}

Boxes are keyed by ``pixel_key``: the SHA-256 of the decoded RGB pixels and the image size, not of
the file bytes, because the pipeline re-encodes every input without metadata before detection
(``countonce.ingest.sanitize``). Renamed, symlinked or losslessly re-encoded copies of a frame
resolve to the same truth. A frame missing from the file raises: an empty list would silently
count zero. Nothing here imports torch.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from countonce.detect.base import Exemplar
from countonce.types import Detection, Frame

FORMAT = "countonce-oracle-boxes-2"


def pixel_key(path: Path | str) -> str:
    """SHA-256 of an image's RGB pixels and size (stable under lossless re-encoding)."""
    from PIL import Image

    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    h = hashlib.sha256(f"{rgb.shape[1]}x{rgb.shape[0]}:".encode())
    h.update(np.ascontiguousarray(rgb).tobytes())
    return h.hexdigest()


def write_boxes_file(path: Path, boxes: dict[str, list[list[float]]]) -> Path:
    """Write ``{pixel_key: [[x0, y0, x1, y1], ...]}`` in the oracle format (atomic rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    doc = {"format": FORMAT, "boxes": {k: boxes[k] for k in sorted(boxes)}}
    tmp.write_text(json.dumps(doc, separators=(",", ":")))
    tmp.replace(path)
    return path


class OracleDetector:
    name = "oracle"
    version = "1"

    def __init__(self, boxes_file: str | Path, score: float = 1.0):
        self.boxes_file = Path(boxes_file)
        raw = self.boxes_file.read_bytes()
        doc = json.loads(raw)
        if doc.get("format") != FORMAT:
            raise ValueError(f"{self.boxes_file}: not a {FORMAT} file")
        self.boxes: dict[str, list[list[float]]] = doc["boxes"]
        self.score = float(score)
        self._digest = hashlib.sha256(raw).hexdigest()

    def config(self) -> dict[str, object]:
        # the file's content hash, not its path: new truth never reuses a stale cache entry
        return {"boxes_sha256": self._digest, "score": self.score}

    def detect(
        self,
        frames: Sequence[Frame],
        prompt: str,
        exemplars: Sequence[Exemplar] | None = None,
    ) -> list[Detection]:
        out: list[Detection] = []
        for f in frames:
            key = pixel_key(f.path)
            if key not in self.boxes:
                raise KeyError(f"oracle boxes file {self.boxes_file} has no entry for {f.path}")
            for k, b in enumerate(self.boxes[key]):
                out.append(
                    Detection(
                        id=Detection.make_id(f.id, k),
                        frame_id=f.id,
                        score=self.score,
                        box_xyxy=np.asarray(b, dtype=np.float64),
                    )
                )
        return out
