# ruff: noqa: E501
"""SC6: detector-limited scenes. Per-frame detections vs true visible fruit, prompt variants, tiling.

    PYTHONPATH=. .venv/bin/python -m bench.detector_limited rule      # SC7 rule on all 9 scenes
    PYTHONPATH=. .venv/bin/python -m bench.detector_limited variants  # prompts + R3 tiling, flagged scenes only

True visible fruit per frame = connected components (area >= MIN_AREA px) of the FruitNeRF synthetic
semantic mask (white = fruit). Touching fruit merge into one component, so n_true is a lower bound.
A detection is correct when its box centre lies on an unmatched component (one-to-one, greedy by
score); a second detection on a matched component is a duplicate, not a hit. Real trees have no
per-frame masks, so their rule value is an upper bound: min(Max predicted count, GT) / GT.
The sweep config (configs/pivot_a.yaml, threshold 0.3, untiled) is never changed. Note the sweep prompts each
scene with its own fruit name; this module's "fruit" probe prompt is a different detector input (X4 audit).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from countonce.ingest.frames import sample_frames

SYN = Path("data/fruitnerf/FruitNeRF_Synthetic")
DS = Path("results/pivot_a/datasets/fruitnerf")
OUT = Path("results/detector_limited")
RAW = OUT / "raw"
THR = 0.3  # main-config score threshold
FLOOR = 0.1
MIN_AREA = 20
THRESHOLD_RECALL = 0.20  # SC7
KS = (3, 5, 10, 20)
SAMPLES: tuple[int | None, ...] = (0, 1, 2, None)  # random0-2 (seed base*1000+i, base 0) + even
COLOUR = {
    "mango": "green",
    "apple": "red",
    "lemon": "yellow",
    "plum": "purple",
}  # task names "green fruit" for mango; others by analogy
TILE = 640
MAIN_PROMPT = "fruit"


def scene_dir(scene: str) -> Path:
    key = scene.removeprefix("fruitnerf_synth_")
    return next(
        p for p in sorted(SYN.iterdir()) if f"_{key}_tree" in p.name and "SAM" not in p.name
    )


def synth_scenes() -> list[str]:
    return sorted(p.name for p in DS.iterdir() if p.name.startswith("fruitnerf_synth_"))


def gt_count(scene: str) -> int:
    return int(json.loads((DS / scene / "gt.json").read_text())["count"])


def components(mask_path: Path) -> list[np.ndarray]:
    m = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    fg = (m[..., :3].max(axis=-1) > 127).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    return [lab == i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA]


def score_frame(dets: list[dict[str, Any]], comps: list[np.ndarray], thr: float) -> dict[str, int]:
    kept = sorted((d for d in dets if d["score"] >= thr), key=lambda d: -d["score"])
    matched: set[int] = set()
    tp = dup = fp = 0
    for d in kept:
        x0, y0, x1, y1 = d["box"]
        cx, cy = int(round((x0 + x1) / 2)), int(round((y0 + y1) / 2))
        hit = next((i for i, c in enumerate(comps) if _on(c, cx, cy)), None)
        if hit is None:
            fp += 1
        elif hit in matched:
            dup += 1
        else:
            matched.add(hit)
            tp += 1
    return {"n_det": len(kept), "n_true": len(comps), "tp": tp, "dup": dup, "fp": fp}


def _on(comp: np.ndarray, cx: int, cy: int, r: int = 3) -> bool:
    h, w = comp.shape
    return bool(
        comp[max(cy - r, 0) : min(cy + r + 1, h), max(cx - r, 0) : min(cx + r + 1, w)].any()
    )


def detect_all(scene: str, prompt: str, tile: int) -> dict[str, list[dict[str, Any]]]:
    """Raw detections (score >= FLOOR) per image name, cached as JSON."""
    tag = f"{scene}__{prompt.replace(' ', '_')}__t{tile}"
    f = RAW / f"{tag}.json"
    if f.exists():
        cached: dict[str, list[dict[str, Any]]] = json.loads(f.read_text())
        return cached
    from PIL import Image

    from countonce.detect.groundingdino import GroundingDinoDetector
    from countonce.types import Frame

    det = GroundingDinoDetector(floor=FLOOR)
    if tile:
        from countonce.detect.tiling import TiledDetector

        det = TiledDetector(det, tile_size=tile, tile_overlap=0.2)  # type: ignore[assignment]
    out: dict[str, list[dict[str, Any]]] = {}
    for i, p in enumerate(sorted((scene_dir(scene) / "images").glob("*.png"))):
        with Image.open(p) as im:
            w, h = im.size
        fr = Frame(id=i, path=p, width=w, height=h, sha256=p.name)
        ds = det.detect([fr], prompt)
        out[p.name] = [
            {"score": float(d.score), "box": [float(v) for v in d.box_xyxy]}
            for d in ds
            if d.box_xyxy is not None
        ]
    RAW.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out))
    return out


def frame_rows(scene: str, prompt: str, tile: int) -> list[dict[str, Any]]:
    raw = detect_all(scene, prompt, tile)
    rows = []
    for name, dets in sorted(raw.items()):
        s = score_frame(dets, components(scene_dir(scene) / "semantics" / name), THR)
        rows.append({"scene": scene, "prompt": prompt, "tile": tile, "frame": name, **s})
    return rows


def max_recall(rows: list[dict[str, Any]], gt: int) -> float:
    """SC7: Max over the k sampled photos of correct detections / GT, mean over k and samples."""
    names = sorted(r["frame"] for r in rows)
    tp = {r["frame"]: r["tp"] for r in rows}
    vals = [
        max(
            tp[p.name] for p in sample_frames([Path(n) for n in names], k, None if s is None else s)
        )
        / gt
        for k in KS
        for s in SAMPLES
    ]
    return float(np.mean(vals))


def real_upper_bound(scene: str) -> float:
    with open("results/pivot_a/sweep.csv", newline="") as fh:
        rows = [
            r
            for r in csv.DictReader(fh)
            if r["scene_id"] == scene and r["method"] == "max" and r["status"] == "ok"
        ]
    gt = float(rows[0]["gt"])
    return float(np.mean([min(float(r["pred"]), gt) / gt for r in rows]))


def write(path: Path, rows: list[dict[str, Any]]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def cmd_rule() -> None:
    out, frames = [], []
    for sc in synth_scenes():
        rows = frame_rows(sc, MAIN_PROMPT, 0)
        frames += rows
        gt = gt_count(sc)
        out.append(
            {
                "scene": sc,
                "domain": "synthetic",
                "gt": gt,
                "basis": "exact (masks)",
                "max_recall": round(max_recall(rows, gt), 4),
                "mean_det_per_frame": round(np.mean([r["n_det"] for r in rows]), 2),
                "mean_true_visible_per_frame": round(np.mean([r["n_true"] for r in rows]), 2),
                "mean_frame_recall": round(
                    sum(r["tp"] for r in rows) / max(sum(r["n_true"] for r in rows), 1), 4
                ),
                "mean_frame_precision": round(
                    sum(r["tp"] for r in rows) / max(sum(r["n_det"] for r in rows), 1), 4
                ),
            }
        )
    for sc in sorted(p.name for p in DS.iterdir() if "real" in p.name):
        out.append(
            {
                "scene": sc,
                "domain": "real",
                "gt": gt_count(sc),
                "basis": "upper bound (no masks)",
                "max_recall": round(real_upper_bound(sc), 4),
            }
        )
    for r in out:
        r["detector_limited"] = r["max_recall"] < THRESHOLD_RECALL
    keys = sorted({k for r in out for k in r})
    for r in out:
        for k in keys:
            r.setdefault(k, "")
    write(OUT / "recall_rule.csv", out)
    write(OUT / "frames_main.csv", frames)
    for r in out:
        print(r["scene"], r["gt"], r["max_recall"], r["detector_limited"])


def cmd_variants() -> None:
    with (OUT / "recall_rule.csv").open(newline="") as fh:
        rule = list(csv.DictReader(fh))
    flagged = [
        r["scene"] for r in rule if r["detector_limited"] == "True" and r["domain"] == "synthetic"
    ]
    res, frames = [], []
    for sc in flagged:
        fruit = sc.removeprefix("fruitnerf_synth_")
        prompts = [fruit, f"{fruit} fruit", f"{COLOUR.get(fruit, 'green')} fruit"]
        gt = gt_count(sc)
        for prompt, tile in (
            [(MAIN_PROMPT, 0)]
            + [(p, 0) for p in prompts]
            + [(MAIN_PROMPT, TILE)]
            + [(prompts[0], TILE)]
        ):
            rows = frame_rows(sc, prompt, tile)
            frames += rows
            tp, nt, nd = (sum(r[k] for r in rows) for k in ("tp", "n_true", "n_det"))
            res.append(
                {
                    "scene": sc,
                    "prompt": prompt,
                    "tile": tile,
                    "gt": gt,
                    "max_recall": round(max_recall(rows, gt), 4),
                    "frame_recall": round(tp / nt, 4),
                    "frame_precision": round(tp / max(nd, 1), 4),
                    "mean_det_per_frame": round(nd / len(rows), 2),
                    "mean_true_per_frame": round(nt / len(rows), 2),
                }
            )
            print(res[-1], flush=True)
    write(OUT / "variants.csv", res)
    write(OUT / "frames_variants.csv", frames)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rule", "variants"])
    {"rule": cmd_rule, "variants": cmd_variants}[ap.parse_args().cmd]()
