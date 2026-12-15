"""One real frame through the SAM 3 detector (Q2 smoke): detections, timing and peak VRAM.

Not an accuracy result (Q3 compares detectors). It checks that ``facebook/sam3`` loads under
the SAM License gate, runs on the 8 GB RTX 5070 Laptop at a photo's native resolution, and
returns boxes, masks and scores. The frame is run twice: the first call includes CUDA warm-up,
the second is the steady-state sec/frame. Peak VRAM is ``torch.cuda.max_memory_allocated``
(tensors) and ``max_memory_reserved`` (allocator pool, closer to what ``nvidia-smi`` shows).

Run under the GPU lock::

    .venv/bin/python -m countonce.gpu_lock run --wait --label q2-sam3-smoke -- \\
        .venv/bin/python -m bench.sam3_smoke --out results/sam3_smoke/smoke.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from countonce.detect.base import filter_by_score
from countonce.detect.sam3 import Sam3Detector
from countonce.types import Frame

DEFAULT_IMAGE = Path("data/fruitnerf/FruitNeRF_Dataset/tree_01/images/frame_00001.JPG")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(image: Path, prompt: str, floor: float, dtype: str, device: str) -> dict[str, object]:
    import torch
    from PIL import Image

    with Image.open(image) as im:
        width, height = im.size
    frame = Frame(id=0, path=image, width=width, height=height, sha256=_sha256(image))
    det = Sam3Detector(floor=floor, dtype=dtype, device=device)
    cuda = torch.cuda.is_available() and device.startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    det._load()
    load_s = time.perf_counter() - t0
    weights_mb = torch.cuda.memory_allocated() / 2**20 if cuda else 0.0
    times = []
    dets = []
    for _ in range(2):
        if cuda:
            torch.cuda.synchronize()
        t = time.perf_counter()
        dets = det.detect([frame], prompt)
        if cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    masks = [d.mask for d in dets if d.mask is not None]
    areas = [int(m.sum()) for m in masks]
    return {
        "task": "Q2 SAM 3 smoke (one real frame; not an accuracy result)",
        "detector": det.name,
        "version": det.version,
        "config": det.config(),
        "image": str(image),
        "image_sha256": frame.sha256,
        "image_wh": [width, height],
        "prompt": prompt,
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
        "torch": torch.__version__,
        "python": platform.python_version(),
        "load_s": round(load_s, 2),
        "sec_per_frame_first": round(times[0], 3),
        "sec_per_frame_warm": round(times[1], 3),
        "vram_weights_mb": round(weights_mb),
        "peak_vram_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20) if cuda else 0,
        "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20) if cuda else 0,
        "n_detections_floor": len(dets),
        "n_detections_ge_0_3": len(filter_by_score(dets, 0.3)),
        "n_detections_ge_0_5": len(filter_by_score(dets, 0.5)),
        "n_with_mask": len(masks),
        "mask_area_px_median": float(np.median(areas)) if areas else None,
        "score_max": max((d.score for d in dets), default=None),
        "last_prompting": det.last_prompting,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    ap.add_argument("--prompt", default="apple")
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=Path("results/sam3_smoke/smoke.json"))
    a = ap.parse_args()
    res = run(a.image, a.prompt, a.floor, a.dtype, a.device)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
