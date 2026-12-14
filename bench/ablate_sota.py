"""Pre-registered GPU ablations for CountGD++ and MapAnything (docs/ABLATIONS_V6.md).

    python -m bench.ablate_sota smoke            # first real forward pass of both models
    python -m bench.ablate_sota countgdpp-pr     # SparseCount-Synth VAL: pooled box P/R/F1
    python -m bench.ablate_sota countgdpp-count  # VAL: counts with known cameras (detector-only)
    python -m bench.ablate_sota mapanything      # FruitNeRF: MapAnything vs VGGT under v4

Run with the SOTA venv (``scripts/setup_sota_env.sh``) and under the GPU lock
(``scripts/queue_gpu_ablations.sh`` does both). Every stage writes to ``results/ablate_sota/``,
is resumable, and refuses the SparseCount-Synth **test** split: nothing here may be tuned on
test, and the test split is read once per adopted method by ``bench.sparsecount_synth``.

Pre-registered (committed before any run, 2026-12-12):

* **countgdpp-pr.** The question is the detector-recall ceiling the G2/G7 evidence points at
  (on the 70 Synth test scenes v4 is 140.1%, 125.6% with true cameras, still above Max 97.3%;
  bench/sparsecount/submissions/synth_only_pooled.csv). Same protocol as the frozen
  GroundingDINO threshold (``configs/sparsecount/detector_frozen.yaml``): pooled box F1 at IoU
  0.5 over every val frame, on the same grid plus CountGD++'s own 0.23. Arms: ``text`` (the
  domain prompt) and ``text_neg`` (plus one distractor per domain fixed below, chosen before any
  output). Adopt CountGD++ for the next test read only if its best val F1 beats GroundingDINO's
  0.3242 by >= 0.10 absolute, with recall not lower.
* **countgdpp-count.** Known-camera v4 (``co_v4_knowncam``, the detector-limited arm) at k=5 on
  val, each detector at its own val-best threshold, against Sum/Max/Median with the same
  detector. Reported, never used to pick anything.
* **mapanything.** FruitNeRF, 9 trees, k in {3, 5, 10} (the 8 GB laptop GPU caps k), even sample,
  v4 at the single modal LOSO cell of ``configs/v4.yaml`` for every tree, backbone ``vggt`` vs
  ``mapanything`` (Apache checkpoint).
  Outcomes: MAPE per k, and metric sanity (median triangulated object size in metres; real
  fruit is 0.04-0.10 m). Success: median size inside [0.03, 0.15] m on >= 7 of 9 trees and
  MAPE at every k no more than 5 points above VGGT's. MapAnything is not adopted on counts alone.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "ablate_sota"
COUNTGDPP_THR = 0.23  # the authors' demo/eval threshold, not tuned
# One distractor per SparseCount domain, fixed before any CountGD++ output was seen.
DISTRACTORS = {
    "retail_shelf": "price tag",
    "warehouse_boxes": "pallet",
    "nursery_pots": "leaf",
    "fruit_tree": "leaf",
    "chairs_room": "table",
    "bike_rack": "metal rack",
    "small_parts": "washer",
}


def _val_only(split: str) -> str:
    if split != "val":
        raise SystemExit("ablations run on the val split only; test is read once per method")
    return split


_MODEL: list[Any] = []  # one CountGD++ load, shared by every arm and domain


def _detector(arm: str, domain: str) -> Any:
    from bench.sparsecount_synth import CACHE
    from countonce.detect.cache import CachedDetector, DetectionCache
    from countonce.detect.countgdpp import CountGDPPDetector

    negs = [DISTRACTORS[domain]] if arm == "text_neg" else []
    det = CountGDPPDetector(floor=0.05, negative_texts=negs)
    if not _MODEL:
        _MODEL.extend(det._load())
    det._model, det._count = _MODEL
    return CachedDetector(det, DetectionCache(CACHE / "detect"))


def countgdpp_pr(split: str = "val") -> int:
    from bench.sparsecount_synth import FULL, GRID, _gt_boxes, _tp, materialize
    from countonce.ingest.frames import list_images
    from countonce.pipeline import make_frames

    _val_only(split)
    scenes = materialize(split)
    grid = sorted({*GRID, COUNTGDPP_THR})
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[list[Any]] = []
    for arm in ("text", "text_neg"):
        acc: defaultdict[float, defaultdict[str, list[int]]] = defaultdict(
            lambda: defaultdict(lambda: [0, 0, 0])
        )
        for i, s in enumerate(scenes):
            dom = s["gt"]["domain"]
            frames = make_frames(list_images(s["dir"]))
            dets = _detector(arm, dom).detect(frames, s["gt"]["prompt"])
            z = np.load(FULL / f"{s['id']}.npz", allow_pickle=True)
            meta = json.loads(str(z["metadata"]))
            t = meta["target_ids"]
            targets = {int(x) for x in (json.loads(t) if isinstance(t, str) else t)}
            for f in frames:
                gt = _gt_boxes(z["ids"][f.id], targets)
                dl = [d for d in dets if d.frame_id == f.id]
                for thr in grid:
                    nd, hit = _tp(dl, gt, thr)
                    a = acc[thr][dom]
                    a[0], a[1], a[2] = a[0] + nd, a[1] + hit, a[2] + len(gt)
            print(f"[{arm}] {i + 1}/{len(scenes)} {s['id']}", flush=True)
        for thr in grid:
            for dom in [*sorted(acc[thr]), "ALL"]:
                parts = acc[thr].values() if dom == "ALL" else [acc[thr][dom]]
                nd, hit, ng = (sum(p[j] for p in parts) for j in range(3))
                p, r = hit / max(nd, 1), hit / max(ng, 1)
                f1 = 2 * p * r / max(p + r, 1e-9)
                rows.append([arm, dom, thr, nd, hit, ng, round(p, 4), round(r, 4), round(f1, 4)])
    from countonce.io_atomic import atomic_write_csv

    head = ["arm", "domain", "threshold", "n_det", "tp", "n_gt", "precision", "recall", "f1"]
    atomic_write_csv(OUT / "countgdpp_val_pr.csv", [head, *rows])
    best = max((r for r in rows if r[1] == "ALL"), key=lambda r: (r[8], r[2]))
    print("best val F1 (ALL):", dict(zip(head, best, strict=True)))
    return 0


def _best_threshold() -> tuple[str, float]:
    with (OUT / "countgdpp_val_pr.csv").open() as fh:
        rows = [r for r in csv.DictReader(fh) if r["domain"] == "ALL"]
    best = max(rows, key=lambda r: (float(r["f1"]), float(r["threshold"])))
    return best["arm"], float(best["threshold"])


def countgdpp_count(split: str = "val") -> int:
    from bench.sparsecount_synth import CACHE, _frozen, materialize
    from bench.sweep import BenchConfig, run_bench

    _val_only(split)
    frozen = _frozen()
    arm, thr = _best_threshold()
    scenes = materialize(split)
    csv_path = OUT / "countgdpp_val_runs.csv"
    v4 = {k: v for k, v in frozen["v4_settings"].items() if k != "source"}
    for i, s in enumerate(scenes):
        negs = [DISTRACTORS[s["gt"]["domain"]]] if arm == "text_neg" else []
        dets = {
            "gdino": {"score_threshold": frozen["score_threshold"]},
            "countgdpp": {
                "score_threshold": thr,
                "detector": "countgdpp",
                "detector_options": {"floor": 0.05, "negative_texts": negs},
            },
        }
        methods = []
        for dname, dcfg in dets.items():
            methods += [
                {"name": f"{b}_{dname}", "kind": "baseline", "baseline": b, "config": dcfg}
                for b in ("sum", "max", "median")
            ]
            methods.append(
                {
                    "name": f"co_v4_knowncam_{dname}",
                    "kind": "countonce",
                    "config": {
                        **dcfg,
                        "dedup_threshold": frozen["dedup_threshold"],
                        "assoc": "v4",
                        "backbone": "fixture",
                        "appearance_model": "dinov2_vits14",
                        "v4_reproj_thr": 0.5,
                        "v4_merge_radius": 0.5,
                        **v4,
                        "static_check": "warn",
                        "backbone_options": {"scene": str(s["dir"] / "scene.json")},
                    },
                }
            )
        cfg = BenchConfig.model_validate(
            {
                "scenes_dir": str(s["dir"].parent),
                "csv": str(csv_path),
                "cache_dir": str(CACHE),
                "prompt": "object",
                "split": split,
                "views": [5],
                "random_samples": 3,
                "even_sample": True,
                "seed": 0,
                "order": ["ordered"],
                "spread": ["all"],
                "methods": methods,
                "runs_dir": str(OUT / "countgdpp_runs"),
            }
        )
        print(f"count {i + 1}/{len(scenes)} {s['id']}", run_bench(cfg, [s]), flush=True)
    return 0


def mapanything() -> int:
    import yaml

    from bench.sweep import BenchConfig, dataset_scenes, run_bench

    folds = yaml.safe_load((ROOT / "configs" / "v4.yaml").read_text())["folds"]
    cells = [f["cell"] for f in folds.values()]
    mode = max(set(cells), key=cells.count)
    v4 = next(f["settings"] for f in folds.values() if f["cell"] == mode)
    common = {
        "assoc": "v4",
        "appearance_model": "dinov2_vits14",
        "v4_reproj_thr": 0.5,
        "v4_merge_radius": 0.5,
        **v4,
        "static_check": "warn",
    }
    methods = [
        {"name": "co_v4_vggt", "kind": "countonce", "config": {**common, "backbone": "vggt"}},
        {
            "name": "co_v4_mapanything",
            "kind": "countonce",
            "config": {**common, "backbone": "mapanything"},
        },
    ]
    cfg = BenchConfig.model_validate(
        {
            "scenes_dir": "data/fruitnerf",
            "csv": str(OUT / "mapanything_runs.csv"),
            "cache_dir": "results/cache",
            "prompt": "fruit",
            "split": "test",
            "datasets": [{"name": "fruitnerf", "root": "data/fruitnerf", "enabled": True}],
            "views": [3, 5, 10],
            "random_samples": 0,
            "even_sample": True,
            "seed": 0,
            "order": ["ordered"],
            "spread": ["all"],
            "methods": methods,
            "runs_dir": str(OUT / "mapanything_runs"),
        }
    )
    print(run_bench(cfg, dataset_scenes(cfg)))
    return 0


def smoke() -> int:
    """One forward pass of each model on real inputs; writes shapes, timings and peak VRAM."""
    import torch

    from bench.sparsecount_synth import materialize
    from countonce.detect.countgdpp import CountGDPPDetector
    from countonce.ingest.frames import list_images
    from countonce.pipeline import make_frames
    from countonce.recon.mapanything import MapAnythingMethod

    report: dict[str, Any] = {"cuda": torch.cuda.get_device_name(0)}
    s = materialize("val")[0]
    frames = make_frames(list_images(s["dir"]))[:2]
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    dets = CountGDPPDetector(negative_texts=["leaf"]).detect(frames, s["gt"]["prompt"])
    report["countgdpp"] = {
        "n_det": len(dets),
        "max_score": max((d.score for d in dets), default=None),
        "s": round(time.perf_counter() - t0, 2),
        "peak_mb": round(torch.cuda.max_memory_allocated() / 2**20),
    }
    torch.cuda.empty_cache()
    tree = ROOT / "data/fruitnerf/FruitNeRF_Dataset/tree_01/images"
    imgs = sorted(p for p in tree.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:3]
    if len(imgs) < 3:
        raise SystemExit(f"smoke needs 3 images under {tree}, found {len(imgs)}")
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    rec = MapAnythingMethod().reconstruct(imgs)
    report["mapanything"] = {
        "failed": bool(getattr(rec, "failed", False)),
        "image_hw": rec.image_hw,
        "extrinsics": None if rec.extrinsics is None else list(rec.extrinsics.shape),
        "metric_scaling_factor": rec.extra.get("metric_scaling_factor"),
        "s": round(time.perf_counter() - t0, 2),
        "peak_mb": round(torch.cuda.max_memory_allocated() / 2**20),
    }
    from countonce.io_atomic import atomic_write_json

    atomic_write_json(OUT / "smoke.json", report)
    print(json.dumps(report, indent=2))
    ok = report["countgdpp"]["n_det"] > 0 and not report["mapanything"]["failed"]
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.ablate_sota", description=__doc__)
    ap.add_argument("stage", choices=["smoke", "countgdpp-pr", "countgdpp-count", "mapanything"])
    ap.add_argument("--split", default="val")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "smoke":
        return smoke()
    if a.stage == "countgdpp-pr":
        return countgdpp_pr(a.split)
    if a.stage == "countgdpp-count":
        return countgdpp_count(a.split)
    return mapanything()


if __name__ == "__main__":
    sys.exit(main())
