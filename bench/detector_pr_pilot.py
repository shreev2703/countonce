"""Per-domain detector P/R on the SparseCount-Synth pilot (A3, D3).

    PYTHONPATH=. .venv/bin/python -m bench.detector_pr_pilot [--device cpu]

Frozen settings, nothing tuned: score threshold 0.3 and exemplar size band (0.5, 2.0) are the
``Config`` defaults; GDINO-tiny and OWLv2-base are the repo's stock checkpoints. Settings:
``prompt`` (GDINO-tiny text), ``owlv2-prompt``, ``exemplar`` (OWLv2 image-guided), ``both``
(OWLv2 text + guided, NMS 0.5, as ``Owlv2Detector.detect`` does). The exemplar is the median-area
visible target of view 0 (GT box); view 0 is not scored in any setting, so the modes see the same
frames. GT = bbox of each visible target instance (>= 4 px). Match: IoU >= 0.5, greedy by score.
Each row is also given at the model floor (0.05) as a descriptive upper bound on recall.
Images are rendered at 96 px and upscaled 4x for the detectors.
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from countonce.detect.base import Exemplar, filter_by_exemplar_size, nms_per_frame
from countonce.types import Detection, Frame

PILOT = Path("data/sparsecount_pilot")
MANIFEST = Path("configs/sparsecount/manifest.csv")
SCALE = 4
THRESH = 0.3
FLOOR = 0.05
BAND = (0.5, 2.0)
MIN_PX = 4
IOU = 0.5
SETTINGS = ("prompt", "owlv2-prompt", "exemplar", "both")


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def gt_boxes(ids: np.ndarray, targets: set[int]) -> list[np.ndarray]:
    out = []
    for i in sorted(targets):
        ys, xs = np.nonzero(ids == i)
        if len(xs) >= MIN_PX:
            out.append(np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float))
    return out


def match(dets: list[Detection], gt: list[np.ndarray], thr: float) -> tuple[int, int]:
    """Returns (n_det kept, tp)."""
    kept = sorted((d for d in dets if d.score >= thr), key=lambda d: -d.score)
    used: set[int] = set()
    tp = 0
    for d in kept:
        best, bj = IOU, -1
        for j, g in enumerate(gt):
            if j not in used and (v := _iou(d.box_xyxy / SCALE, g)) >= best:  # type: ignore[operator]
                best, bj = v, j
        if bj >= 0:
            used.add(bj)
            tp += 1
    return len(kept), tp


def _scenes() -> list[tuple[str, str, str]]:
    with MANIFEST.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["pilot"] == "1"]
    test = [(r["domain"], r["scene_id"], "test") for r in rows if r["split"] == "test"]
    have = {d for d, _, _ in test}
    # a domain with no pilot test scene is reported from val (never train, never tuned on)
    val = [(r["domain"], r["scene_id"], "val") for r in rows
           if r["split"] == "val" and r["domain"] not in have]  # fmt: skip
    return sorted(test + val)


def run_scene(scene: str, owl, gdino, tmp: Path) -> dict[str, list[list[Detection]]]:  # type: ignore[no-untyped-def]
    from PIL import Image

    z = np.load(PILOT / f"{scene}.npz", allow_pickle=True)
    meta = json.loads(str(z["metadata"]))
    prompt = meta["prompt"]
    targets = {int(t) for t in json.loads(meta["target_ids"])} if isinstance(
        meta["target_ids"], str) else {int(t) for t in meta["target_ids"]}  # fmt: skip
    imgs, ids = z["images"], z["ids"]
    frames = []
    for v in range(len(imgs)):
        p = tmp / f"{scene}_{v}.png"
        Image.fromarray(imgs[v]).resize((96 * SCALE,) * 2, Image.BICUBIC).save(p)
        frames.append(Frame(v, p, 96 * SCALE, 96 * SCALE, f"{scene}{v}"))
    g0 = gt_boxes(ids[0], targets)
    if not g0:
        return {}
    area = [(b[2] - b[0]) * (b[3] - b[1]) for b in g0]
    ex_box = g0[int(np.argsort(area)[len(area) // 2])] * SCALE
    ex = Exemplar(0, tuple(float(x) for x in ex_box), frames[0].path)  # type: ignore[arg-type]
    rest = frames[1:]
    out: dict[str, list[list[Detection]]] = {}
    raw = {
        "prompt": gdino.detect(rest, prompt),
        "owlv2-prompt": owl.detect(rest, prompt),
        "exemplar": owl.detect(rest, "", [ex]),
        "both": owl.detect(rest, prompt, [ex]),
    }
    for k, dets in raw.items():
        if k in ("exemplar", "both"):
            dets = filter_by_exemplar_size(dets, ex.box_xyxy, BAND)
            if k == "both":
                dets = [
                    d
                    for f in rest
                    for d in nms_per_frame([x for x in dets if x.frame_id == f.id], 0.5)
                ]
        out[k] = [[d for d in dets if d.frame_id == f.id] for f in rest]
    out["_gt"] = [gt_boxes(ids[f.id], targets) for f in rest]  # type: ignore[list-item]
    return out


def pilot_rows(device: str = "cpu") -> list[dict[str, object]]:
    from countonce.detect.groundingdino import GroundingDinoDetector
    from countonce.detect.owlv2 import Owlv2Detector

    owl = Owlv2Detector(device=device)
    gdino = GroundingDinoDetector(device=device)
    agg: dict[tuple[str, str, str, float], dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    split_of: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as td:
        for domain, scene, split in _scenes():
            split_of[domain] = split
            res = run_scene(scene, owl, gdino, Path(td))
            print(domain, scene, flush=True)
            if not res:
                continue
            gts = res.pop("_gt")
            for mode, per_frame in res.items():
                for thr in (THRESH, FLOOR):
                    a = agg[(domain, scene, mode, thr)]
                    for dets, gt in zip(per_frame, gts, strict=True):
                        n, tp = match(dets, gt, thr)  # type: ignore[arg-type]
                        a["n"] += 1
                        a["n_det"] += n
                        a["tp"] += tp
                        a["n_gt"] += len(gt)  # type: ignore[arg-type]
    rows = []
    for (domain, scene, mode, thr), a in sorted(agg.items()):
        p = a["tp"] / a["n_det"] if a["n_det"] else 0.0
        r = a["tp"] / a["n_gt"] if a["n_gt"] else 0.0
        det = "gdino-tiny" if mode == "prompt" else "owlv2-base"
        rows.append({
            "domain": f"SparseCount-Synth: {domain}", "scene": scene, "detector": det,
            "prompt": mode, "threshold": thr, "tiling": "off", "n_frames": int(a["n"]),
            "n_det": int(a["n_det"]), "n_gt": int(a["n_gt"]), "tp": int(a["tp"]),
            "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "gt_basis": "visible-instance bbox, IoU>=0.5, views 1-5", "split": split_of[domain],
        })  # fmt: skip
    return rows


if __name__ == "__main__":
    dev = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"
    for r in pilot_rows(dev):
        print(r)
