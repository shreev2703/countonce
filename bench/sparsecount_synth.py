"""E4: every method on the SparseCount-Synth test split (detached, resumable).

    python -m bench.sparsecount_synth materialize --split val|test
    python -m bench.sparsecount_synth freeze        # val only: threshold -> detector_frozen.yaml
    python -m bench.sparsecount_synth detect        # test: cache raw detections for every frame
    python -m bench.sparsecount_synth run           # test: all methods, VGGT + known-camera arm
    python -m bench.sparsecount_synth submit        # CSV -> bench.sparsecount submissions + report
    python -m bench.sparsecount_synth run-v3        # test: frozen CountOnce-Match v3 (v002), G4

Protocol (frozen before the test split is touched: ``configs/sparsecount/detector_frozen.yaml``):
the detector prompt per domain is ``synth.sparsecount.PROMPTS``; the score threshold is the
F1-maximising value of a fixed grid on the **val** split; v4 uses one fixed setting from the
FruitNeRF folds (never tuned on Synth). Scenes have 6 views, so k is {3, 5, 6}; k=10/20 cannot
be run without re-rendering. Views per run: three seeded random samples plus the even sample,
as Pivot A. The known-camera arm serves the rendered cameras and depth through the ``fixture``
backbone (an oracle reconstruction) and is labelled separately; it is never mixed with VGGT rows.
Images are rendered at 96 px and upscaled 4x for the detectors (as ``bench.detector_pr_pilot``).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from countonce.run_marker import running_marker

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "data" / "sparsecount_full"
SCENES = ROOT / "data" / "sparsecount_scenes"
MANIFEST = ROOT / "configs" / "sparsecount" / "manifest.csv"
FROZEN = ROOT / "configs" / "sparsecount" / "detector_frozen.yaml"
OUT = ROOT / "results" / "sparsecount_synth"
CACHE = ROOT / "results" / "cache"
SCALE = 4
GRID = (0.05, 0.07, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)
VIEWS = (3, 5, 6)
HEADLINE_K = 5
IOU = 0.5
MIN_PX = 4


def manifest(split: str) -> list[dict[str, str]]:
    with MANIFEST.open(newline="") as fh:
        return [r for r in csv.DictReader(fh) if r["split"] == split]


def materialize(split: str) -> list[dict[str, Any]]:
    """``data/sparsecount_scenes/<split>/<id>/`` with images/, gt.json and scene.json (fixture)."""
    from PIL import Image

    out_scenes = []
    for r in manifest(split):
        sid = r["scene_id"]
        d = SCENES / split / sid
        z = np.load(FULL / f"{sid}.npz", allow_pickle=True)
        meta = json.loads(str(z["metadata"]))
        n = len(z["images"])
        (d / "images").mkdir(parents=True, exist_ok=True)
        size = 96 * SCALE
        views = []
        centers = []
        for v in range(n):
            name = f"{v:05d}.png"
            p = d / "images" / name
            if not p.exists():
                Image.fromarray(z["images"][v]).resize((size, size), Image.Resampling.BICUBIC).save(
                    p
                )
            k = z["K"][v].astype(float).copy()
            k[:2] *= SCALE  # fx, fy, cx, cy scale with the upscale
            ext = np.concatenate([z["R"][v], z["t"][v][:, None]], axis=1).astype(float)
            depth = np.kron(z["depth"][v], np.ones((SCALE, SCALE), np.float32))
            views.append(
                {
                    "image": name,
                    "intrinsics": k.tolist(),
                    "extrinsics": np.round(ext, 6).tolist(),
                    "depth": np.round(depth, 3).tolist(),
                }
            )
            centers.append((-z["R"][v].T @ z["t"][v]).tolist())
        targets = meta["target_ids"]
        targets = json.loads(targets) if isinstance(targets, str) else targets
        gt = {
            "count": len(targets),
            "prompt": meta["prompt"],
            "domain": meta["domain"],
            "tier": "",
            "camera_centers": centers,
        }
        (d / "gt.json").write_text(json.dumps(gt, indent=1))
        sj = d / "scene.json"
        if not sj.exists():
            sj.write_text(
                json.dumps(
                    {
                        "format": "countonce-tiny-scene-1",
                        "image_size": [size, size],
                        "gt_count": len(targets),
                        "views": views,
                    },
                    separators=(",", ":"),
                )
            )
        out_scenes.append({"id": sid, "dir": d, "tier": "", "gt": gt})
    return out_scenes


# --- detector threshold, val only ---------------------------------------------------------------


def _gt_boxes(ids: np.ndarray, targets: set[int]) -> list[np.ndarray]:
    out = []
    for i in sorted(targets):
        ys, xs = np.nonzero(ids == i)
        if len(xs) >= MIN_PX:
            out.append(np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float) * SCALE)
    return out


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def _tp(dets: list[Any], gt: list[np.ndarray], thr: float) -> tuple[int, int]:
    kept = sorted((d for d in dets if d.score >= thr), key=lambda d: -d.score)
    used: set[int] = set()
    tp = 0
    for d in kept:
        best, bj = IOU, -1
        for j, g in enumerate(gt):
            if j not in used and (v := _iou(np.asarray(d.box_xyxy), g)) >= best:
                best, bj = v, j
        if bj >= 0:
            used.add(bj)
            tp += 1
    return len(kept), tp


def detector_conf(threshold: float = 0.3, **extra: Any) -> Any:
    from countonce.config import Config

    return Config(cache_dir=CACHE, score_threshold=threshold, **extra)


def cache_detections(scenes: list[dict[str, Any]]) -> dict[str, dict[int, list[Any]]]:
    """Raw detections (cached) for every frame of every scene; returns ``{scene: {view: dets}}``."""
    from countonce.detect.cache import CachedDetector, DetectionCache
    from countonce.ingest.frames import list_images
    from countonce.pipeline import build_detector, make_frames

    conf = detector_conf()
    det = CachedDetector(build_detector(conf), DetectionCache(CACHE / "detect"))
    res: dict[str, dict[int, list[Any]]] = {}
    for i, s in enumerate(scenes):
        frames = make_frames(list_images(s["dir"]))
        dets = det.detect(frames, s["gt"]["prompt"])
        res[s["id"]] = {f.id: [d for d in dets if d.frame_id == f.id] for f in frames}
        print(f"detect {i + 1}/{len(scenes)} {s['id']}", flush=True)
    return res


def freeze() -> int:
    """Threshold from val only; writes and prints the frozen config. Never reads the test split."""
    scenes = materialize("val")
    dets = cache_detections(scenes)
    tp: defaultdict[Any, Any] = defaultdict(
        lambda: defaultdict(lambda: [0, 0, 0])
    )  # thr -> domain -> [n_det, tp, n_gt]
    for s in scenes:
        z = np.load(FULL / f"{s['id']}.npz", allow_pickle=True)
        meta = json.loads(str(z["metadata"]))
        t = meta["target_ids"]
        targets = {int(x) for x in (json.loads(t) if isinstance(t, str) else t)}
        for v, dl in dets[s["id"]].items():
            gt = _gt_boxes(z["ids"][v], targets)
            for thr in GRID:
                nd, hit = _tp(dl, gt, thr)
                a = tp[thr][s["gt"]["domain"]]
                a[0] += nd
                a[1] += hit
                a[2] += len(gt)
    rows = []
    for thr in GRID:
        nd = sum(a[0] for a in tp[thr].values())
        hit = sum(a[1] for a in tp[thr].values())
        ng = sum(a[2] for a in tp[thr].values())
        p, r = hit / max(nd, 1), hit / max(ng, 1)
        rows.append({"threshold": thr, "precision": round(p, 4), "recall": round(r, 4),
                     "f1": round(2 * p * r / max(p + r, 1e-9), 4)})  # fmt: skip
    best = max(rows, key=lambda x: (x["f1"], x["threshold"]))
    from synth.sparsecount import PROMPTS

    v4 = yaml.safe_load((ROOT / "configs" / "v4.yaml").read_text())
    cells = [f["cell"] for f in v4["folds"].values()]
    mode = max(set(cells), key=cells.count)
    settings = next(f["settings"] for f in v4["folds"].values() if f["cell"] == mode)
    doc = {
        "protocol": "sparsecount_synth_e4",
        "frozen_before_test": True,
        "detector": "gdino",
        "prompts": dict(PROMPTS),
        "score_threshold": best["threshold"],
        "threshold_selection": {
            "split": "val",
            "n_scenes": len(scenes),
            "criterion": "pooled box F1 at IoU 0.5 over all val frames, ties to the higher value",
            "grid": rows,
        },
        "v4_settings": {
            "source": f"modal LOSO fold cell {mode!r} of configs/v4.yaml (FruitNeRF); no tuning "
            "on SparseCount-Synth",
            **settings,
        },
        "views": list(VIEWS),
        "headline_k": HEADLINE_K,
        "samples": "three seeded random + even (as Pivot A)",
    }
    FROZEN.write_text(yaml.safe_dump(doc, sort_keys=False))
    print(yaml.safe_dump(doc, sort_keys=False))
    return 0


# --- test split ----------------------------------------------------------------------------------


def _frozen() -> dict[str, Any]:
    if not FROZEN.exists():
        raise SystemExit(f"{FROZEN} is missing: run `freeze` (val only) and commit it first")
    frozen: dict[str, Any] = yaml.safe_load(FROZEN.read_text())
    return frozen


METHODS = ("sum", "max", "median", "tracking", "co_v2_vggt", "co_v4_vggt")
KNOWNCAM = ("co_v2_knowncam", "co_v4_knowncam")
CSV_OUT = OUT / "runs.csv"


def _cfg(frozen: dict[str, Any], scene: dict[str, Any], csv_path: Path) -> Any:
    from bench.sweep import BenchConfig

    thr = frozen["score_threshold"]
    v4 = {k: v for k, v in frozen["v4_settings"].items() if k != "source"}
    fix = {"score_threshold": thr}
    co = {**fix, "dedup_threshold": frozen["dedup_threshold"]}
    methods = [
        {"name": n, "kind": "baseline", "baseline": n, "config": fix}
        for n in ("sum", "max", "median", "tracking")
    ]
    methods += [
        {"name": "co_v2_vggt", "kind": "countonce",
         "config": {**co, "assoc": "v2", "backbone": "vggt"}},
        {"name": "co_v4_vggt", "kind": "countonce",
         "config": {**co, "assoc": "v4", "backbone": "vggt", "appearance_model": "dinov2_vits14",
                    "v4_reproj_thr": 0.5, "v4_merge_radius": 0.5, **v4, "static_check": "warn"}},
        {"name": "co_v2_knowncam", "kind": "countonce",
         "config": {**co, "assoc": "v2", "backbone": "fixture",
                    "backbone_options": {"scene": str(scene["dir"] / "scene.json")}}},
        {"name": "co_v4_knowncam", "kind": "countonce",
         "config": {**co, "assoc": "v4", "backbone": "fixture",
                    "appearance_model": "dinov2_vits14",
                    "v4_reproj_thr": 0.5, "v4_merge_radius": 0.5, **v4, "static_check": "warn",
                    "backbone_options": {"scene": str(scene["dir"] / "scene.json")}}},
    ]  # fmt: skip
    return BenchConfig.model_validate(
        {
            "scenes_dir": str(SCENES / "test"),
            "csv": str(csv_path),
            "cache_dir": str(CACHE),
            "prompt": "object",
            "split": "test",
            "views": list(frozen["views"]),
            "random_samples": 3,
            "even_sample": True,
            "seed": 0,
            "order": ["ordered"],
            "spread": ["all"],
            "methods": methods,
            "runs_dir": str(OUT / "runs"),
        }
    )


V3_CSV = OUT / "v3_runs.csv"
V3_CKPT = "models/checkpoints/v002.pt"


def _v3_cfg(frozen: dict[str, Any], scene: dict[str, Any], csv_path: Path) -> Any:
    """E4's frozen inputs (threshold, dedup, cache, view samples) with the v3 associator only.

    Checkpoint v002 is frozen (E7, trained on Synth train, threshold 0.5 fixed on val)."""
    cfg = _cfg(frozen, scene, csv_path)
    co = {k: frozen[k] for k in ("score_threshold", "dedup_threshold")}
    cfg.methods = [
        type(cfg.methods[0]).model_validate(
            {"name": "co_v3_vggt", "kind": "countonce",
             "config": {**co, "assoc": "v3", "backbone": "vggt",
                        "appearance_model": "dinov2_vits14", "v3_checkpoint": V3_CKPT}}
        )
    ]  # fmt: skip
    return cfg


def run_v3() -> int:
    """G4/F7: v002 once on the 70 Synth test scenes (resumable, same cache as E4)."""
    from bench.sweep import run_bench

    frozen = _frozen()
    scenes = materialize("test")
    partial = Path(str(V3_CSV) + ".partial")
    if V3_CSV.exists() and not partial.exists():
        print(f"{V3_CSV} is complete; move it aside to redo")
        return 0
    totals = [0, 0, 0]
    with running_marker(OUT):
        for i, s in enumerate(scenes):
            res = run_bench(_v3_cfg(frozen, s, partial), [s])
            print(f"v3 {i + 1}/{len(scenes)} {s['id']} ran/skipped/errored={res}", flush=True)
            totals = [a + b for a, b in zip(totals, res, strict=True)]
        if totals[2]:
            print(f"{totals[2]} runs errored; partial kept for a resume", file=sys.stderr)
            return 1
        os.replace(partial, V3_CSV)
    print("done", totals)
    return 0


def run() -> int:
    from bench.sweep import run_bench

    frozen = _frozen()
    scenes = materialize("test")
    OUT.mkdir(parents=True, exist_ok=True)
    partial = Path(str(CSV_OUT) + ".partial")
    if CSV_OUT.exists() and not partial.exists():
        print(f"{CSV_OUT} is complete; move it aside to redo")
        return 0
    totals = [0, 0, 0]
    with running_marker(OUT):
        cache_detections(scenes)
        for i, s in enumerate(scenes):
            res = run_bench(_cfg(frozen, s, partial), [s])
            print(f"run {i + 1}/{len(scenes)} {s['id']} ran/skipped/errored={res}", flush=True)
            totals = [a + b for a, b in zip(totals, res, strict=True)]
        if totals[2]:
            print(f"{totals[2]} runs errored; partial kept for a resume", file=sys.stderr)
            return 1
        os.replace(partial, CSV_OUT)
    print("done", totals)
    return 0


def submit() -> int:
    """Finished ``runs.csv`` -> SparseCount submissions + ``scores.csv`` at k=5 (CPU only).

    Delegates to ``bench.sparsecount.baselines`` (FruitNeRF rows from the Pivot A sweep, Synth
    test rows from ``runs.csv``, known-camera arm labelled). Refuses a partial run.
    """
    from bench.sparsecount import baselines

    if not CSV_OUT.exists() or Path(str(CSV_OUT) + ".partial").exists():
        print(f"{CSV_OUT} is not complete; finish `run` first", file=sys.stderr)
        return 1
    return baselines.main([])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.sparsecount_synth", description=__doc__)
    ap.add_argument("stage", choices=["materialize", "freeze", "detect", "run", "submit", "run-v3"])
    ap.add_argument("--split", default="test")
    a = ap.parse_args(argv)
    if a.stage == "materialize":
        print(len(materialize(a.split)), "scenes")
        return 0
    if a.stage == "freeze":
        return freeze()
    if a.stage == "detect":
        _frozen()
        cache_detections(materialize("test"))
        return 0
    if a.stage == "submit":
        return submit()
    if a.stage == "run-v3":
        return run_v3()
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
