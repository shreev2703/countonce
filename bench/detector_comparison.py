"""Q3: GroundingDINO-tiny vs CountGD++ vs SAM 3 on identical cached frames (frozen inference only).

Pre-registered in docs/REPORT.md "Pre-registration: Q3 detector comparison"; protocol parameters in
``configs/detector_comparison.yaml``. Stages (GPU stages under ``countonce.gpu_lock``, each one
resumable and bounded by ``--budget-min`` so no call outlives a foreground shell)::

    <venv>/bin/python -m bench.detector_comparison detect --detector sam3 --dataset sc_val
    <venv>/bin/python -m bench.detector_comparison timing --detector sam3
    .venv/bin/python -m bench.detector_comparison score            # CPU, cache only
    .venv/bin/python -m bench.detector_comparison v4 --detector sam3
    .venv/bin/python -m bench.detector_comparison report           # CPU

CountGD++ needs ``.venv-sota`` (transformers < 4.50); GroundingDINO and SAM 3 run in ``.venv``.
Real-tree photos are the pipeline's sanitized copies (see :func:`sanitized`).
``detect`` fills the shared detection cache (``results/cache/detect``, keyed by frame hash, prompt,
detector name, version and config), one photo per call, so every later stage reads the same raw
detections whatever venv it runs in. SAM 3 fills the cache with masks off: its boxes and scores do
not depend on the masks and the cache stores neither masks nor the switch. ``score`` refuses to run
a model: a cache miss there is an error.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "detector_comparison.yaml"
OUT = ROOT / "results" / "detector_comparison"
CACHE = ROOT / "results" / "cache"
PIVOT = ROOT / "results" / "pivot_a" / "datasets" / "fruitnerf"
PIVOT_V4 = ROOT / "results" / "pivot_a_v4" / "v4_runs.csv"
V4_CFG = ROOT / "configs" / "v4.yaml"
DATASETS = ("sc_val", "fn_synth", "real")
REAL_CSV = OUT / "real_v4_runs.csv"
PIVOT_THR = 0.3  # Pivot A GroundingDINO threshold (Config default), the reused reference rows


def spec() -> dict[str, Any]:
    return dict(yaml.safe_load(CFG.read_text()))


# --- frames and truth ---------------------------------------------------------------------------


def scenes(dataset: str) -> list[dict[str, Any]]:
    """``[{id, prompt, images: [Path], truth}]`` in a fixed order (truth: dataset-specific)."""
    from countonce.ingest.frames import list_images

    if dataset == "sc_val":
        from bench.sparsecount_synth import materialize

        return [
            {
                "id": s["id"],
                "prompt": s["gt"]["prompt"],
                "images": list_images(s["dir"]),
                "domain": s["gt"]["domain"],
            }
            for s in materialize("val")
        ]
    if dataset == "fn_synth":
        from bench.detector_limited import scene_dir, synth_scenes

        out = []
        for sid in synth_scenes():
            gt = json.loads((PIVOT / sid / "gt.json").read_text())
            # the Pivot A frames are symlinks to these files (same bytes, same cache keys)
            out.append(
                {
                    "id": sid,
                    "prompt": gt["prompt"],
                    "images": list_images(scene_dir(sid)),
                    "semantics": scene_dir(sid) / "semantics",
                    "gt_count": int(gt["count"]),
                }
            )
        return out
    if dataset == "real":
        out = []
        for sid in spec()["datasets"]["real"]["scenes"]:
            gt = json.loads((PIVOT / sid / "gt.json").read_text())
            out.append(
                {
                    "id": sid,
                    "prompt": gt["prompt"],
                    "images": sanitized(sid, list_images(PIVOT / sid)),
                    "gt_count": int(gt["count"]),
                }
            )
        return out
    raise ValueError(f"unknown dataset {dataset!r}")


def sanitized(sid: str, paths: Sequence[Path]) -> list[Path]:
    """The exact bytes the pipeline detects on: ``bench.sweep`` runs ``pipeline.collect_paths``,
    which re-writes every photo without EXIF (JPEG quality 95) before detection, so real-tree
    cache keys (frame sha256) are those of the sanitized copies. Deterministic and idempotent."""
    from countonce.ingest.sanitize import sanitize_image

    out_dir = OUT / "sanitized" / sid
    return [q if (q := out_dir / p.name).exists() else sanitize_image(p, out_dir) for p in paths]


def frames_of(paths: Sequence[Path]) -> list[Any]:
    from countonce.pipeline import make_frames

    return make_frames(list(paths))


# --- detectors ----------------------------------------------------------------------------------


def base_detector(name: str, *, masks: bool = False) -> Any:
    """The configured detector (no cache). SAM 3 masks only for timing (cache key unaffected)."""
    from countonce.config import Config
    from countonce.pipeline import build_detector

    d = spec()["detectors"][name]
    opts = dict(d["detector_options"])
    if d["detector"] == "sam3":
        opts["return_masks"] = masks
    return build_detector(Config(detector=d["detector"], detector_options=opts))


class _CacheOnly:
    """Same name/version/config as the real detector, but never runs a model."""

    def __init__(self, inner: Any) -> None:
        self.name, self.version, self._cfg = inner.name, inner.version, inner.config()

    def config(self) -> dict[str, object]:
        return dict(self._cfg)

    def detect(self, frames: Sequence[Any], prompt: str, exemplars: Any = None) -> list[Any]:
        ids = [f.path.name for f in frames]
        raise RuntimeError(f"{self.name}: cache miss for {ids} ({prompt!r}); run `detect` first")


def cached(name: str, *, cache_only: bool) -> Any:
    from countonce.detect.cache import CachedDetector, DetectionCache

    inner = base_detector(name)
    if cache_only:
        inner = _CacheOnly(inner)
    return CachedDetector(inner, DetectionCache(CACHE / "detect"))


def cmd_detect(name: str, dataset: str, budget_min: float) -> int:
    """Fill the cache for every photo of ``dataset``; returns 3 if the budget ran out first."""
    det = cached(name, cache_only=False)
    deadline = time.monotonic() + 60 * budget_min
    sc = scenes(dataset)
    total = sum(len(s["images"]) for s in sc)
    for i, s in enumerate(sc):
        for f in frames_of(s["images"]):
            if time.monotonic() > deadline:
                print(f"budget spent: {det.hits + det.misses}/{total} photos seen", flush=True)
                return 3
            det.detect([f], s["prompt"])  # one photo per call bounds host memory
        print(
            f"{name} {dataset} {i + 1}/{len(sc)} {s['id']} hits={det.hits} misses={det.misses}",
            flush=True,
        )
    print(f"{name} {dataset}: complete, {det.hits} cached + {det.misses} new photos")
    return 0


def cmd_timing(name: str) -> int:
    """sec/frame and peak VRAM, uncached, on the first 5 photos of each dataset's first scene."""
    import torch

    n = int(spec()["timing"]["frames_per_dataset"])
    det = base_detector(name, masks=bool(spec()["timing"]["sam3_masks"]))
    rows = []
    for ds in DATASETS:
        s = scenes(ds)[0]
        frames = frames_of(s["images"][: n + 1])
        torch.cuda.reset_peak_memory_stats()
        det.detect([frames[0]], s["prompt"])  # warm-up (and model load on the first dataset)
        torch.cuda.synchronize()
        secs = []
        for f in frames[1:]:
            t0 = time.perf_counter()
            det.detect([f], s["prompt"])
            torch.cuda.synchronize()
            secs.append(time.perf_counter() - t0)
        rows.append(
            {
                "detector": name,
                "dataset": ds,
                "scene": s["id"],
                "image_wh": f"{frames[1].width}x{frames[1].height}",
                "n_timed": len(secs),
                "sec_per_frame_median": round(float(np.median(secs)), 3),
                "sec_per_frame_mean": round(float(np.mean(secs)), 3),
                "peak_vram_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20),
                "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20),
                "device": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
            }
        )
        print(rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"timing_{name}.json").write_text(json.dumps(rows, indent=1) + "\n")
    return 0


# --- scoring (CPU, cache only) ------------------------------------------------------------------


def _sc_truth(sid: str) -> list[list[np.ndarray]]:
    from bench.sparsecount_synth import FULL, _gt_boxes

    z = np.load(FULL / f"{sid}.npz", allow_pickle=True)
    meta = json.loads(str(z["metadata"]))
    t = meta["target_ids"]
    targets = {int(x) for x in (json.loads(t) if isinstance(t, str) else t)}
    return [_gt_boxes(z["ids"][v], targets) for v in range(len(z["ids"]))]


def _photo_counts(
    dataset: str, s: dict[str, Any], dets: list[Any], thr: float, truth: Any, idx: int
) -> tuple[int, int, int]:
    """(n_det, n_gt, tp) for one photo at ``thr``."""
    if dataset == "sc_val":
        from bench.sparsecount_synth import _tp

        nd, tp = _tp(dets, truth[idx], thr)
        return nd, len(truth[idx]), tp
    from bench.detector_limited import score_frame

    raw = [{"score": d.score, "box": [float(v) for v in d.box_xyxy]} for d in dets]
    r = score_frame(raw, truth[idx], thr)
    return r["n_det"], r["n_true"], r["tp"]


def _prf(nd: int, ng: int, tp: int) -> tuple[float, float, float]:
    p = tp / nd if nd else float("nan")
    r = tp / ng if ng else float("nan")
    f = 2 * tp / (nd + ng) if nd + ng else float("nan")
    return p, r, f


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    from countonce.io_atomic import atomic_write_csv

    path.parent.mkdir(parents=True, exist_ok=True)
    head = list(rows[0])
    atomic_write_csv(path, [head, *[[r[h] for h in head] for r in rows]])


def _r4(x: float) -> float | str:
    return "" if x != x else round(float(x), 4)


def cmd_score() -> int:
    from bench.detector_limited import components

    sp = spec()
    grid = [float(t) for t in sp["threshold_grid"]]
    names = list(sp["detectors"])
    grid_rows: list[dict[str, Any]] = []
    real_raw: dict[tuple[str, str, str], list[Any]] = {}
    for ds in ("sc_val", "fn_synth"):
        for s in scenes(ds):
            frames = frames_of(s["images"])
            if ds == "sc_val":
                truth: Any = _sc_truth(s["id"])
            else:
                truth = [components(s["semantics"] / p.name) for p in s["images"]]
            for name in names:
                dets = cached(name, cache_only=True).detect(frames, s["prompt"])
                for i, f in enumerate(frames):
                    dl = [d for d in dets if d.frame_id == f.id]
                    for thr in grid:
                        nd, ng, tp = _photo_counts(ds, s, dl, thr, truth, i)
                        grid_rows.append(
                            {
                                "dataset": ds,
                                "scene": s["id"],
                                "photo": f.path.name,
                                "detector": name,
                                "threshold": thr,
                                "n_det": nd,
                                "n_gt": ng,
                                "tp": tp,
                            }
                        )
            print(f"score {ds} {s['id']}", flush=True)
    for s in scenes("real"):
        frames = frames_of(s["images"])
        for name in names:
            dets = cached(name, cache_only=True).detect(frames, s["prompt"])
            for f in frames:
                real_raw[(s["id"], f.path.name, name)] = [d for d in dets if d.frame_id == f.id]
    _write(OUT / "per_photo_grid.csv", grid_rows)

    # LOSO thresholds: for each held-out scene, argmax pooled F1 over the other scenes
    pooled: dict[tuple[str, str, str, float], list[int]] = defaultdict(lambda: [0, 0, 0])
    for r in grid_rows:
        a = pooled[(r["dataset"], r["detector"], r["scene"], r["threshold"])]
        a[0], a[1], a[2] = a[0] + r["n_det"], a[1] + r["n_gt"], a[2] + r["tp"]

    def best_thr(ds: str, name: str, scene_ids: list[str]) -> tuple[float, float]:
        best = (-1.0, -1.0)
        for thr in grid:
            nd = sum(pooled[(ds, name, s, thr)][0] for s in scene_ids)
            ng = sum(pooled[(ds, name, s, thr)][1] for s in scene_ids)
            tp = sum(pooled[(ds, name, s, thr)][2] for s in scene_ids)
            f = 2 * tp / (nd + ng) if nd + ng else 0.0
            if (f, thr) >= best:  # ties -> higher threshold
                best = (f, thr)
        return best[1], best[0]

    loso_rows, photo_rows = [], []
    for ds in ("sc_val", "fn_synth"):
        ids = sorted({r["scene"] for r in grid_rows if r["dataset"] == ds})
        for name in names:
            for held in ids:
                thr, f_train = best_thr(ds, name, [s for s in ids if s != held])
                loso_rows.append(
                    {
                        "dataset": ds,
                        "detector": name,
                        "heldout_scene": held,
                        "threshold": thr,
                        "train_pooled_f1": round(f_train, 4),
                    }
                )
                for r in grid_rows:
                    if (r["dataset"], r["detector"], r["scene"], r["threshold"]) == (
                        ds,
                        name,
                        held,
                        thr,
                    ):
                        p, rc, f = _prf(r["n_det"], r["n_gt"], r["tp"])
                        photo_rows.append(
                            {**r, "precision": _r4(p), "recall": _r4(rc), "f1": _r4(f)}
                        )
    _write(OUT / "loso_thresholds.csv", loso_rows)
    _write(OUT / "per_photo_synthetic.csv", photo_rows)

    # Real trees: one threshold per detector from all six synthetic trees (no real tree used)
    fn_ids = sorted({r["scene"] for r in grid_rows if r["dataset"] == "fn_synth"})
    real_thr = {n: best_thr(sp["real_threshold_source"], n, fn_ids)[0] for n in names}
    (OUT / "real_thresholds.json").write_text(
        json.dumps(
            {
                "source": "fn_synth pooled F1 over all six synthetic trees, ties -> higher",
                "thresholds": real_thr,
                "pivot_a_gdino_threshold": PIVOT_THR,
            },
            indent=1,
        )
        + "\n"
    )
    real_rows = []
    for (sid, photo, name), dl in sorted(real_raw.items()):
        thrs = {("selected", real_thr[name])}
        if name == "gdino":
            thrs.add(("pivot_a", PIVOT_THR))
        for tag, thr in sorted(thrs):
            real_rows.append(
                {
                    "scene": sid,
                    "photo": photo,
                    "detector": name,
                    "threshold_rule": tag,
                    "threshold": thr,
                    "count": sum(d.score >= thr for d in dl),
                }
            )
    _write(OUT / "real_per_photo_counts.csv", real_rows)
    print(
        f"score: {len(grid_rows)} grid rows, {len(photo_rows)} LOSO photo rows; real "
        f"thresholds {real_thr}"
    )
    return 0


# --- downstream v4 on the real trees ------------------------------------------------------------


def _method(name: str, thr: float) -> dict[str, Any]:
    sp = yaml.safe_load(V4_CFG.read_text())
    d = spec()["detectors"][name]
    cells = {f["cell"] for sid, f in sp["folds"].items() if sid.startswith("fruitnerf_real")}
    if len(cells) != 1:
        raise SystemExit(f"real-tree LOSO cells differ ({cells}); one method per cell needed")
    settings = next(
        f["settings"] for sid, f in sp["folds"].items() if sid.startswith("fruitnerf_real")
    )
    return {
        "name": f"co_v4_vggt__{name}__t{thr}",
        "kind": "countonce",
        "config": {
            **sp["fixed"],
            "static_check": "warn",  # refuse nothing, as Pivot A v4 and v5/v6 (DEVIATIONS)
            **settings,
            "detector": d["detector"],
            "detector_options": d["detector_options"],
            "score_threshold": thr,
        },
    }


def _bench_cfg(methods: list[dict[str, Any]], csv_path: Path) -> Any:
    from bench.sweep import BenchConfig

    rv = spec()["real_v4"]
    return BenchConfig.model_validate(
        {
            "scenes_dir": "data/fruitnerf",
            "csv": str(csv_path),
            "cache_dir": str(CACHE.relative_to(ROOT)),
            "prompt": "fruit",
            "split": "test",
            "datasets": [{"name": "fruitnerf", "root": "data/fruitnerf", "enabled": True}],
            "views": rv["views"],
            "random_samples": 3,
            "even_sample": True,
            "seed": 0,
            "order": ["ordered"],
            "spread": ["all"],
            "methods": methods,
            "runs_dir": str((OUT / "runs").relative_to(ROOT)),
        }
    )


def v4_methods() -> list[dict[str, Any]]:
    thr = json.loads((OUT / "real_thresholds.json").read_text())["thresholds"]
    out = []
    for name in spec()["detectors"]:
        if name == "gdino" and float(thr[name]) == PIVOT_THR:
            continue  # identical to the reused Pivot A rows
        out.append(_method(name, float(thr[name])))
    return out


def _ok_units(path: Path) -> set[tuple[str, str, int, str]]:
    """(method, scene, k, sample) with an ok row, whatever the run key. A run that finished with
    ``static_check: refuse`` gives the same count as with ``warn`` (the check runs after the count
    and only raises or warns), so it is not re-run after the switch to ``warn``."""
    if not path.exists():
        return set()
    return {
        (r["method"], r["scene_id"], int(r["n_views"]), r["sample"])
        for r in _read(path)
        if r["status"] == "ok"
    }


def cmd_v4(name: str, budget_min: float, max_runs: int | None) -> int:
    from bench.oracle import _OutOfTime, _point_counts_only, _Shared
    from bench.runner import run_jobs
    from bench.sweep import build_jobs, dataset_scenes, make_executor

    methods = [m for m in v4_methods() if m["name"].startswith(f"co_v4_vggt__{name}__")]
    if not methods:
        print(f"{name}: nothing to run (rows reused from {PIVOT_V4.relative_to(ROOT)})")
        return 0
    partial = REAL_CSV.with_suffix(".csv.partial")
    cfg = _bench_cfg(methods, partial)
    real = spec()["datasets"]["real"]["scenes"]
    sc = [s for s in dataset_scenes(cfg) if s["id"] in real]
    _point_counts_only()  # counts unchanged; skips the interval sweep (bench.oracle, d72a13e)
    deadline = time.monotonic() + 60 * budget_min
    started = [0]
    shared = _Shared()

    def unit(j: Any) -> tuple[str, str, int, str]:
        return (j.method, j.scene_id, int(j.n_views), j.sample)

    for s in sc:
        todo = [j for j in build_jobs(cfg, [s]) if unit(j) not in _ok_units(partial)]
        if not todo:
            continue
        fn = make_executor(cfg, [s], shared.detector, shared.reconstructor)

        def timed(job: Any, fn: Any = fn) -> Any:
            if time.monotonic() > deadline or (max_runs is not None and started[0] >= max_runs):
                raise _OutOfTime
            started[0] += 1
            return fn(job)

        try:
            print(s["id"], run_jobs(todo, timed, partial, cfg.model_dump(mode="json")), flush=True)
        except _OutOfTime:
            print(f"budget spent at {s['id']}", flush=True)
            break
    jobs = build_jobs(cfg, sc)
    done = _ok_units(partial)
    left = sum(unit(j) not in done for j in jobs)
    print(f"{name}: {len(jobs) - left}/{len(jobs)} runs ok")
    return 0 if left == 0 else 3


# --- report -------------------------------------------------------------------------------------


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def real_rows() -> list[dict[str, Any]]:
    """(detector, rule, scene, k, sample, pred, gt) for every real-tree v4 run, ok rows only."""
    thr = json.loads((OUT / "real_thresholds.json").read_text())["thresholds"]
    real = set(spec()["datasets"]["real"]["scenes"])
    out = []
    for r in _read(PIVOT_V4):
        if r["status"] == "ok" and r["scene_id"] in real and r["method"] == "co_v4_vggt":
            out.append({"detector": "gdino", "rule": "pivot_a", "threshold": PIVOT_THR, **_run(r)})
            if float(thr["gdino"]) == PIVOT_THR:
                out.append(
                    {"detector": "gdino", "rule": "selected", "threshold": PIVOT_THR, **_run(r)}
                )
    src = REAL_CSV if REAL_CSV.exists() else REAL_CSV.with_suffix(".csv.partial")
    for r in _read(src) if src.exists() else []:
        if r["status"] == "ok":
            _, name, t = r["method"].split("__")
            out.append({"detector": name, "rule": "selected", "threshold": float(t[1:]), **_run(r)})
    return out


def _run(r: dict[str, str]) -> dict[str, Any]:
    return {
        "scene": r["scene_id"],
        "k": int(r["n_views"]),
        "sample": r["sample"],
        "pred": float(r["pred"]),
        "gt": float(r["gt"]),
        "ape": 100 * abs(float(r["pred"]) - float(r["gt"])) / float(r["gt"]),
    }


def cmd_report() -> int:
    from bench.stats import paired_bootstrap

    sp = spec()
    bs = sp["bootstrap"]
    names = list(sp["detectors"])
    crit = sp["criteria"]
    photo = _read(OUT / "per_photo_synthetic.csv")
    timing = {}
    for name in names:
        tpath = OUT / f"timing_{name}.json"
        for t in json.loads(tpath.read_text()) if tpath.exists() else []:
            timing[(name, t["dataset"])] = t

    # synthetic summary (LOSO thresholds), per-scene F1 for the paired bootstrap
    summ, scene_f1 = [], {}
    for ds in ("sc_val", "fn_synth"):
        for name in names:
            rs = [r for r in photo if r["dataset"] == ds and r["detector"] == name]
            nd, ng, tp = (sum(int(r[c]) for r in rs) for c in ("n_det", "n_gt", "tp"))
            p, rc, f = _prf(nd, ng, tp)
            per: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
            for r in rs:
                acc = per[r["scene"]]
                acc[0], acc[1], acc[2] = (
                    acc[0] + int(r["n_det"]),
                    acc[1] + int(r["n_gt"]),
                    acc[2] + int(r["tp"]),
                )
            scene_f1[(ds, name)] = {s: _prf(*v)[2] for s, v in sorted(per.items())}
            pf = [float(r["f1"]) for r in rs if r["f1"] != ""]
            pp = [float(r["precision"]) for r in rs if r["precision"] != ""]
            pr = [float(r["recall"]) for r in rs if r["recall"] != ""]
            t = timing.get((name, ds), {})
            row = {
                "dataset": ds,
                "detector": name,
                "label": sp["detectors"][name]["label"],
                "n_scenes": len(per),
                "n_photos": len(rs),
                "n_det": nd,
                "n_gt": ng,
                "tp": tp,
                "pooled_precision": _r4(p),
                "pooled_recall": _r4(rc),
                "pooled_f1": _r4(f),
                "mean_photo_precision": _r4(np.mean(pp)) if pp else "",
                "mean_photo_recall": _r4(np.mean(pr)) if pr else "",
                "mean_photo_f1": _r4(np.mean(pf)) if pf else "",
                "f1_diff_vs_gdino": "",
                "ci_low": "",
                "ci_high": "",
                "sec_per_frame": t.get("sec_per_frame_median", ""),
                "peak_vram_allocated_mb": t.get("peak_vram_allocated_mb", ""),
                "peak_vram_reserved_mb": t.get("peak_vram_reserved_mb", ""),
            }
            if name != "gdino":
                fa = np.array(list(scene_f1[(ds, name)].values()))
                fb = np.array([scene_f1[(ds, "gdino")][s] for s in scene_f1[(ds, name)]])
                m, lo, hi, _ = paired_bootstrap(fa, fb, bs["n"], bs["level"], bs["seed"])
                row.update(f1_diff_vs_gdino=_r4(m), ci_low=_r4(lo), ci_high=_r4(hi))
            summ.append(row)
    _write(OUT / "synthetic_summary.csv", summ)

    # real trees: per-k MAPE, paired over (tree, sample) against the GroundingDINO selected row
    rr = real_rows()
    ks = [int(k) for k in sp["real_v4"]["views"]]
    arms = sorted(
        {(r["detector"], r["rule"], r["threshold"]) for r in rr},
        key=lambda a: (names.index(a[0]), a[1] != "pivot_a"),
    )
    key = {(r["detector"], r["rule"], r["scene"], r["k"], r["sample"]): r["ape"] for r in rr}
    units = sorted({(r["scene"], r["k"], r["sample"]) for r in rr if r["detector"] == "gdino"})
    real_summ = []
    for det, rule, thr in arms:
        for k in [*ks, 0]:
            us = [u for u in units if k in (0, u[1])]
            a = [key.get((det, rule, *u), np.nan) for u in us]
            b = [key.get(("gdino", "selected", *u), np.nan) for u in us]
            n_ok = int(np.sum(~np.isnan(a)))
            row = {
                "detector": det,
                "label": sp["detectors"][det]["label"],
                "threshold_rule": rule,
                "threshold": thr,
                "k": k or "mean",
                "n_runs": n_ok,
                "n_expected": len(us),
                "mape": _r4(np.nanmean(a)) if n_ok else "",
                "diff_vs_gdino": "",
                "ci_low": "",
                "ci_high": "",
            }
            if (det, rule) != ("gdino", "selected") and n_ok == len(us) and len(us):
                m, lo, hi, _ = paired_bootstrap(a, b, bs["n"], bs["level"], bs["seed"])
                row.update(diff_vs_gdino=_r4(m), ci_low=_r4(lo), ci_high=_r4(hi))
            real_summ.append(row)
    _write(OUT / "real_v4_summary.csv", real_summ)
    # Secondary, not part of the winner rule (added after the run): every arm against the Pivot A
    # GroundingDINO row at 0.3, the v4 baseline already in the report.
    ref_rows = []
    for det, rule, thr in arms:
        if (det, rule) == ("gdino", "pivot_a"):
            continue
        for k in [*ks, 0]:
            us = [u for u in units if k in (0, u[1])]
            a = [key.get((det, rule, *u), np.nan) for u in us]
            b = [key.get(("gdino", "pivot_a", *u), np.nan) for u in us]
            m, lo, hi, _ = paired_bootstrap(a, b, bs["n"], bs["level"], bs["seed"])
            ref_rows.append(
                {
                    "detector": det,
                    "threshold_rule": rule,
                    "threshold": thr,
                    "k": k or "mean",
                    "mape": _r4(np.nanmean(a)),
                    "pivot_a_gdino_mape": _r4(np.nanmean(b)),
                    "diff": _r4(m),
                    "ci_low": _r4(lo),
                    "ci_high": _r4(hi),
                }
            )
    _write(OUT / "real_v4_vs_pivot_a_gdino.csv", ref_rows)
    if rr:
        _write(OUT / "real_v4_runs_all.csv", rr)
    tim = [timing[k] for k in sorted(timing, key=lambda x: (names.index(x[0]), x[1]))]
    if tim:
        _write(OUT / "timing.csv", tim)

    # decision
    def sget(ds: str, name: str, col: str) -> float:
        r = next(r for r in summ if (r["dataset"], r["detector"]) == (ds, name))
        return float(r[col]) if r[col] != "" else float("nan")

    def rget(name: str, k: int | str, col: str = "diff_vs_gdino") -> float:
        r = next(
            (
                r
                for r in real_summ
                if (r["detector"], r["threshold_rule"], r["k"]) == (name, "selected", k)
            ),
            None,
        )
        return float(r[col]) if r and r[col] != "" else float("nan")

    verdicts = {}
    for name in names[1:]:
        w1 = (
            sget("sc_val", name, "f1_diff_vs_gdino") >= crit["W1_sc_f1_gain"]
            and sget("sc_val", name, "ci_low") > 0
        )
        w2 = sget("fn_synth", name, "pooled_f1") >= sget("fn_synth", "gdino", "pooled_f1")
        tol = crit["W3_real_mape_tolerance"]
        d = {k: rget(name, k) for k in (10, 20, "mean")}
        w3 = all(v == v and v <= tol for v in d.values())
        verdicts[name] = {
            "W1": bool(w1),
            "W2": bool(w2),
            "W3": bool(w3),
            "real_diff_points": d,
            "beats_gdino": bool(w1 and w2 and w3),
        }
    q = [n for n, v in verdicts.items() if v["beats_gdino"]]
    if not q:
        winner, outcome = "gdino", "no clear winner"
    elif len(q) == 1:
        winner, outcome = q[0], f"{sp['detectors'][q[0]]['label']} wins"
    else:
        q.sort(key=lambda n: rget(n, "mean", "mape"))
        best = q[0]
        if rget(q[1], "mean", "mape") - rget(best, "mean", "mape") <= crit["tie_points"]:
            best = max(q[:2], key=lambda n: sget("sc_val", n, "pooled_f1"))
        winner, outcome = best, f"{sp['detectors'][best]['label']} wins"
    complete = all(
        r["n_runs"] == r["n_expected"] for r in real_summ if r["threshold_rule"] == "selected"
    )
    finding = {
        "protocol": sp["protocol"],
        "outcome": outcome,
        "winner": winner,
        "complete": complete,
        "verdicts": verdicts,
        "real_thresholds": json.loads((OUT / "real_thresholds.json").read_text()),
    }
    (OUT / "finding.json").write_text(json.dumps(finding, indent=1) + "\n")
    print(json.dumps(finding, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.detector_comparison", description=__doc__)
    ap.add_argument("stage", choices=["detect", "timing", "score", "v4", "report"])
    ap.add_argument("--detector", choices=["gdino", "countgdpp", "sam3"])
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--budget-min", type=float, default=8.0)
    ap.add_argument("--max-runs", type=int, default=None)
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    if a.stage in ("detect", "timing", "v4") and not a.detector:
        ap.error(f"{a.stage} needs --detector")
    if a.stage == "detect":
        if not a.dataset:
            ap.error("detect needs --dataset")
        return cmd_detect(a.detector, a.dataset, a.budget_min)
    if a.stage == "timing":
        return cmd_timing(a.detector)
    if a.stage == "score":
        return cmd_score()
    if a.stage == "v4":
        return cmd_v4(a.detector, a.budget_min, a.max_runs)
    return cmd_report()


if __name__ == "__main__":
    sys.exit(main())
