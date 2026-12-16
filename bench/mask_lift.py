"""Q6: mask-based lifting for v4 with the Q3 winner (CountGD++ @ 0.1) on the nine Pivot A scenes.

Pre-registered in docs/REPORT.md "Pre-registration: Q6 mask-based lifting"; protocol parameters in
``configs/mask_lift.yaml``. One change between the arms: the mask arm lifts each detection from its
SAM 3 box-prompted mask and v4 triangulates the mask centroid; the box arm (the Q3 winner as
committed) lifts the central half of the box and triangulates the box centre. Stages (GPU stages
under ``countonce.gpu_lock``, each resumable and bounded by ``--budget-min``)::

    .venv-sota/bin/python -m bench.mask_lift detect    # CountGD++ on the sanitized frames
    .venv/bin/python -m bench.mask_lift masks          # SAM 3 masks for every raw detection
    .venv/bin/python -m bench.mask_lift run --arm box  # synthetic trees (real rows reused)
    .venv/bin/python -m bench.mask_lift run --arm mask
    .venv/bin/python -m bench.mask_lift report         # CPU

``masks`` fills the shared mask cache (``results/cache/masks``) with exactly the key the pipeline
computes (frame hash, detector name@version, producer version, raw boxes), from the cached CountGD++
detections; ``run`` then serves masks from that cache only (a miss is an error, so SAM 3 never
shares the GPU with VGGT). The box arm's real-tree rows are the Q3 CountGD++ rows (same config).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, cast

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "mask_lift.yaml"
V4_CFG = ROOT / "configs" / "v4.yaml"
OUT = ROOT / "results" / "mask_lift"
CACHE = ROOT / "results" / "cache"
PIVOT = ROOT / "results" / "pivot_a" / "datasets" / "fruitnerf"
RUNS_CSV = OUT / "runs.csv"
METHOD = "co_v4_vggt__{arm}"
# Rough upper run times (s) per k on the RTX 5070 laptop; DINOv2 crops run on the CPU, as in every
# committed v4 result. Only used to schedule work inside a call's time budget.
EST_RUN_S = {3: 70.0, 5: 110.0, 10: 150.0, 20: 470.0}


def spec() -> dict[str, Any]:
    return dict(yaml.safe_load(CFG.read_text()))


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# --- configs ------------------------------------------------------------------------------------


def arm_options(arm: str, scene_id: str) -> dict[str, Any]:
    """Pipeline Config options of one arm on one scene (its LOSO fold cell, no re-tuning)."""
    sp, v4 = spec(), yaml.safe_load(V4_CFG.read_text())
    return {
        **v4["fixed"],
        "static_check": sp["static_check"],
        **v4["folds"][scene_id]["settings"],
        **sp["detector"],
        **sp["arms"][arm],
    }


def scene_cfg(arm: str, scene_id: str, csv_path: Path) -> Any:
    from bench.sweep import BenchConfig

    sp = spec()
    return BenchConfig.model_validate(
        {
            "scenes_dir": "data/fruitnerf",
            "csv": str(csv_path),
            "cache_dir": str(CACHE.relative_to(ROOT)),
            "prompt": "fruit",
            "split": "test",
            "datasets": [{"name": "fruitnerf", "root": "data/fruitnerf", "enabled": True}],
            "views": sp["views"],
            "random_samples": 3,
            "even_sample": True,
            "seed": sp["seed"],
            "order": ["ordered"],
            "spread": ["all"],
            "methods": [
                {
                    "name": METHOD.format(arm=arm),
                    "kind": "countonce",
                    "config": arm_options(arm, scene_id),
                }
            ],
            "runs_dir": str((OUT / "runs").relative_to(ROOT)),
        }
    )


def _producer() -> Any:
    from countonce.config import Config
    from countonce.detect.masks import build_mask_producer

    c = Config(**{k: v for k, v in spec()["arms"]["mask"].items() if k.startswith("mask")})
    return build_mask_producer(c.masks, c.mask_checkpoint, c.mask_max_side)


class _CacheOnlyMasks:
    """Same name/version as the configured producer; never runs a model."""

    def __init__(self, inner: Any) -> None:
        self.name, self.version = inner.name, inner.version

    def masks(self, image: Any, boxes: Any) -> list[Any]:
        raise RuntimeError(f"mask cache miss ({len(boxes)} boxes); run `masks` first")


# --- stage: detect ------------------------------------------------------------------------------


def cmd_detect(budget_min: float) -> int:
    """CountGD++ (frozen, Q3 config) on the sanitized frames the pipeline sees, into the shared
    detection cache. Needs ``.venv-sota``. Q3 detected the raw synthetic PNGs; for four trees the
    sanitizer strips Blender metadata, so the bytes (and cache keys) differ though the pixels are
    identical. A frame already in the cache is not re-run."""
    import bench.detector_comparison as dc

    det = dc.cached("countgdpp", cache_only=False)
    probe = dc.cached("countgdpp", cache_only=True)
    deadline = time.monotonic() + 60 * budget_min
    ran = left = 0
    for sid in spec()["scenes"]:
        frames, prompt = _scene_frames(sid)
        for f in frames:
            try:
                probe.detect([f], prompt)
                continue
            except RuntimeError:
                pass
            if time.monotonic() > deadline:
                left += 1
                continue
            det.detect([f], prompt)
            ran += 1
        print(sid, "checked", flush=True)
    print(f"detect: {ran} frames run, {left} left")
    return 0 if left == 0 else 3


# --- stage: masks -------------------------------------------------------------------------------


def _scene_frames(scene_id: str) -> tuple[list[Any], str]:
    """The pipeline's own frames for all 25 Pivot A photos (sanitized copies) and the prompt."""
    from countonce.ingest.frames import list_images
    from countonce.ingest.sanitize import SanitizeReport
    from countonce.pipeline import collect_paths, make_frames

    gt = json.loads((PIVOT / scene_id / "gt.json").read_text())
    out = OUT / "sanitized" / scene_id
    paths = collect_paths(list_images(PIVOT / scene_id), out, 2.0, SanitizeReport())
    return make_frames(paths), str(gt["prompt"])


def _box_stats(scene_id: str, frame: Any, dets: list[Any]) -> list[dict[str, Any]]:
    """Per detection at the run threshold (after NMS, as the pipeline): mask vs box geometry."""
    from countonce.config import Config
    from countonce.detect.base import filter_by_score, nms_per_frame
    from countonce.lift import mask_centroid

    c = Config()
    kept = filter_by_score(
        nms_per_frame(dets, c.nms_iou), float(spec()["detector"]["score_threshold"])
    )
    rows = []
    for d in kept:
        b = np.asarray(d.box_xyxy, float)
        size = float(max(b[2] - b[0], b[3] - b[1]))
        mc = mask_centroid(d, frame)
        mask = cast("np.ndarray", d.mask)  # attach_masks gave every kept detection a mask
        sy, sx = frame.height / mask.shape[0], frame.width / mask.shape[1]
        area = float(mask.sum()) * sx * sy
        rows.append(
            {
                "scene": scene_id,
                "frame": frame.path.name,
                "det": d.id,
                "score": round(float(d.score), 4),
                "box_size_px": round(size, 2),
                "mask_empty": int(mc is None),
                "mask_box_area_ratio": round(area / max((b[2] - b[0]) * (b[3] - b[1]), 1e-9), 4),
                "centre_shift_over_size": ""
                if mc is None
                else round(float(np.linalg.norm(mc - (b[:2] + b[2:]) / 2)) / size, 4),
            }
        )
    return rows


def cmd_masks(budget_min: float) -> int:
    import torch

    import bench.detector_comparison as dc
    from countonce.detect.masks import MaskCache, attach_masks

    producer = _producer()
    cache = MaskCache(CACHE / "masks")
    det = dc.cached("countgdpp", cache_only=True)  # same name/version as the pipeline's detector
    deadline = time.monotonic() + 60 * budget_min
    timing_path, stats_path = OUT / "mask_timing.csv", OUT / "mask_stats.csv"
    timing: list[dict[str, Any]] = _read(timing_path) if timing_path.exists() else []
    stats = _read(stats_path) if stats_path.exists() else []
    done = {(r["scene"], r["frame"]) for r in timing}
    left = 0
    for sid in spec()["scenes"]:
        frames, prompt = _scene_frames(sid)
        for f in frames:
            if (sid, f.path.name) in done:
                continue
            if time.monotonic() > deadline:
                left += 1
                continue
            raw = det.detect([f], prompt)
            st: dict[str, int] = {}
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            producer.last_seconds = None
            got = attach_masks(raw, [f], producer, f"{det.name}@{det.version}", cache, st)
            timing.append(
                {
                    "scene": sid,
                    "frame": f.path.name,
                    "width": f.width,
                    "height": f.height,
                    "raw_boxes": len(raw),
                    "cache_hit": st.get("hits", 0),
                    "sam3_s": ""
                    if producer.last_seconds is None
                    else round(producer.last_seconds, 3),
                    "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1)
                    if torch.cuda.is_available()
                    else "",
                }
            )
            stats.extend(_box_stats(sid, f, got))
            _write(timing_path, timing)
            _write(stats_path, stats)
        print(sid, "frames done:", sum(r["scene"] == sid for r in timing), flush=True)
    print(f"masks: {len(timing)} frames done, {left} left")
    return 0 if left == 0 else 3


# --- stage: run ---------------------------------------------------------------------------------


def _ok_units(path: Path) -> set[tuple[str, str, int, str]]:
    if not path.exists():
        return set()
    return {
        (r["method"], r["scene_id"], int(r["n_views"]), r["sample"])
        for r in _read(path)
        if r["status"] == "ok"
    }


def _est_run_s(path: Path, scene_id: str, k: int) -> float:
    """1.15 x the slowest finished run of this scene and k (either arm), else ``EST_RUN_S``."""
    seen = [
        float(r["runtime_s"])
        for r in (_read(path) if path.exists() else [])
        if r["status"] == "ok" and r["scene_id"] == scene_id and int(r["n_views"]) == k
    ]
    return 1.15 * max(seen) if seen else EST_RUN_S.get(k, 0.0)


def _arm_scenes(arm: str) -> list[str]:
    real = {
        r["scene_id"]
        for r in _read(ROOT / spec()["reuse"]["box_real_rows"])
        if r["method"] == "co_v4_vggt__countgdpp__t0.1" and r["status"] == "ok"
    }
    return [s for s in spec()["scenes"] if not (arm == "box" and s in real)]


def cmd_run(arm: str, budget_min: float, max_runs: int | None, only_k: int | None = None) -> int:
    import countonce.pipeline as pipeline
    from bench.oracle import _OutOfTime, _point_counts_only, _Shared
    from bench.runner import run_jobs
    from bench.sweep import build_jobs, dataset_scenes, make_executor

    partial = RUNS_CSV.with_suffix(".csv.partial")
    _point_counts_only()  # counts unchanged; skips the interval sweep (bench.oracle, d72a13e)
    if arm == "mask":
        guard = _CacheOnlyMasks(_producer())
        setattr(pipeline, "build_mask_producer", lambda *a, **kw: guard)  # noqa: B010
    deadline = time.monotonic() + 60 * budget_min
    started = [0]
    shared = _Shared()
    total = left = 0
    for sid in _arm_scenes(arm):
        cfg = scene_cfg(arm, sid, partial)
        (s,) = [x for x in dataset_scenes(cfg) if x["id"] == sid]
        jobs = build_jobs(cfg, [s])

        def unit(j: Any) -> tuple[str, str, int, str]:
            return (j.method, j.scene_id, int(j.n_views), j.sample)

        todo = [
            j
            for j in jobs
            if unit(j) not in _ok_units(partial) and only_k in (None, int(cast(int, j.n_views)))
        ]
        total += len(jobs)
        if todo and time.monotonic() < deadline:
            fn = make_executor(cfg, [s], shared.detector, shared.reconstructor)

            def timed(job: Any, fn: Any = fn) -> Any:
                # do not start a run that would not finish inside the budget (foreground calls)
                need = _est_run_s(partial, job.scene_id, int(job.n_views))
                if time.monotonic() + need > deadline or (
                    max_runs is not None and started[0] >= max_runs
                ):
                    raise _OutOfTime
                started[0] += 1
                return fn(job)

            try:
                print(sid, run_jobs(todo, timed, partial, cfg.model_dump(mode="json")), flush=True)
            except _OutOfTime:
                print(f"budget spent at {sid}", flush=True)
        done = _ok_units(partial)
        left += sum(unit(j) not in done for j in jobs)
    print(f"{arm}: {total - left}/{total} runs ok")
    return 0 if left == 0 else 3


# --- stage: report ------------------------------------------------------------------------------


def _rows() -> list[dict[str, Any]]:
    """(arm, scene, k, sample, pred, gt, ape, runtime_s, peak_vram_mb) for every ok run."""
    sp = spec()
    out = []
    src = RUNS_CSV if RUNS_CSV.exists() else RUNS_CSV.with_suffix(".csv.partial")
    reuse = [
        {**r, "method": METHOD.format(arm="box")}
        for r in _read(ROOT / sp["reuse"]["box_real_rows"])
        if r["method"] == "co_v4_vggt__countgdpp__t0.1"
    ]
    for r in reuse + (_read(src) if src.exists() else []):
        if r["status"] != "ok" or r["scene_id"] not in sp["scenes"]:
            continue
        pred, gt = float(r["pred"]), float(r["gt"])
        out.append(
            {
                "arm": r["method"].split("__")[1],
                "scene": r["scene_id"],
                "k": int(r["n_views"]),
                "sample": r["sample"],
                "pred": pred,
                "gt": gt,
                "ape": 100 * abs(pred - gt) / gt,
                "signed": pred - gt,
                "runtime_s": float(r["runtime_s"] or "nan"),
                "peak_vram_mb": float(r["peak_vram_mb"] or "nan"),
            }
        )
    return out


def cmd_report() -> int:
    from bench.stats import paired_bootstrap

    sp = spec()
    bs = sp["bootstrap"]
    rows = _rows()
    cell: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        cell[(r["arm"], r["scene"], r["k"])].append(r)
    n_exp = len(sp["samples"])
    missing = [
        (a, s, k)
        for a in ("box", "mask")
        for s in sp["scenes"]
        for k in sp["views"]
        if len(cell[(a, s, k)]) != n_exp
    ]
    if missing:
        print(
            f"incomplete: {len(missing)} (arm, scene, k) cells lack {n_exp} ok runs: {missing[:6]}"
        )
        return 3

    def ape(a: str, s: str, k: int) -> float:
        return float(np.mean([r["ape"] for r in cell[(a, s, k)]]))

    per_tree: list[dict[str, Any]] = []
    before_after: list[dict[str, Any]] = []
    by_k: dict[int, dict[str, Any]] = {}
    for s in sp["scenes"]:
        gt = cell[("box", s, sp["views"][0])][0]["gt"]
        per_tree.append(
            {"scene": s, "gt": gt}
            | {f"box_k{k}": round(ape("box", s, k), 2) for k in sp["views"]}
            | {f"mask_k{k}": round(ape("mask", s, k), 2) for k in sp["views"]}
        )
    for k in sp["views"]:
        b = [ape("box", s, k) for s in sp["scenes"]]
        m = [ape("mask", s, k) for s in sp["scenes"]]
        mean, lo, hi, p = paired_bootstrap(b, m, bs["n"], bs["level"], bs["seed"])
        dom = {}
        for name, pre in (("synthetic", "fruitnerf_synth"), ("real", "fruitnerf_real")):
            idx = [i for i, s in enumerate(sp["scenes"]) if s.startswith(pre)]
            dom[name] = (float(np.mean([b[i] for i in idx])), float(np.mean([m[i] for i in idx])))
        signed = {
            a: float(np.mean([r["signed"] for s in sp["scenes"] for r in cell[(a, s, k)]]))
            for a in ("box", "mask")
        }
        cost = {
            a: (
                float(np.nanmean([r["runtime_s"] for s in sp["scenes"] for r in cell[(a, s, k)]])),
                float(
                    np.nanmax([r["peak_vram_mb"] for s in sp["scenes"] for r in cell[(a, s, k)]])
                ),
            )
            for a in ("box", "mask")
        }
        by_k[k] = {
            "mape_box": float(np.mean(b)),
            "mape_mask": float(np.mean(m)),
            "advantage_mask": mean,  # box - mask, points; positive = mask better
            "ci95": [lo, hi],
            "p": p,
            "scenes_mask_better": int(sum(mm < bb for bb, mm in zip(b, m, strict=True))),
            "domain_mape": {d: {"box": v[0], "mask": v[1]} for d, v in dom.items()},
            "mean_signed_error": signed,
            "runtime_s": {a: v[0] for a, v in cost.items()},
            "peak_vram_mb": {a: v[1] for a, v in cost.items()},
        }
        before_after.append(
            {
                "k": k,
                "mape_box": round(float(np.mean(b)), 2),
                "mape_mask": round(float(np.mean(m)), 2),
                "change_points": round(float(np.mean(m) - np.mean(b)), 2),
                "scenes_mask_better": by_k[k]["scenes_mask_better"],
                "ci_advantage_lo": round(lo, 2),
                "ci_advantage_hi": round(hi, 2),
                "synthetic_box": round(dom["synthetic"][0], 2),
                "synthetic_mask": round(dom["synthetic"][1], 2),
                "real_box": round(dom["real"][0], 2),
                "real_mask": round(dom["real"][1], 2),
                "runtime_s_box": round(cost["box"][0], 1),
                "runtime_s_mask": round(cost["mask"][0], 1),
            }
        )
    pooled = {
        a: float(np.mean([ape(a, s, k) for s in sp["scenes"] for k in sp["views"]]))
        for a in ("box", "mask")
    }
    adopt = all(by_k[k]["mape_mask"] < by_k[k]["mape_box"] for k in (10, 20))
    mech: dict[str, Any] = {}
    stats_path = OUT / "mask_stats.csv"
    if stats_path.exists():
        st = _read(stats_path)
        shift = [float(r["centre_shift_over_size"]) for r in st if r["centre_shift_over_size"]]
        mech = {
            "detections": len(st),
            "empty_mask_share": float(np.mean([int(r["mask_empty"]) for r in st])),
            "mask_box_area_ratio_median": float(
                np.median([float(r["mask_box_area_ratio"]) for r in st])
            ),
            "centre_shift_over_size_median": float(np.median(shift)),
            "centre_shift_over_size_p90": float(np.quantile(shift, 0.9)),
        }
        tm = _read(OUT / "mask_timing.csv")
        sec = [float(r["sam3_s"]) for r in tm if r["sam3_s"]]
        mech["sam3_s_per_frame_median"] = float(np.median(sec)) if sec else None
        mech["sam3_peak_alloc_mb_max"] = max(
            (float(r["peak_alloc_mb"]) for r in tm if r["peak_alloc_mb"]), default=None
        )
    finding = {
        "protocol": sp["protocol"],
        "rule": sp["rule"]["adopt_if"],
        "adopted": adopt,
        "decision": "adopted" if adopt else "not adopted",
        "by_k": {str(k): v for k, v in by_k.items()},
        "pooled_mape": pooled,
        "runs": {a: sum(r["arm"] == a for r in rows) for a in ("box", "mask")},
        "mechanism": mech,
    }
    _write(OUT / "per_tree.csv", per_tree)
    _write(OUT / "before_after.csv", before_after)
    (OUT / "finding.json").write_text(json.dumps(finding, indent=1) + "\n")
    _figure(by_k, sp["views"])
    print(json.dumps(finding, indent=1))
    return 0


def _figure(by_k: dict[int, dict[str, Any]], views: list[int]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(
        views,
        [by_k[k]["mape_box"] for k in views],
        "o-",
        color="#4a6fa5",
        label="box centre (Q3 winner)",
    )
    ax.plot(views, [by_k[k]["mape_mask"] for k in views], "s-", color="#c0504d", label="SAM 3 mask")
    ax.set_xlabel("photos (k)")
    ax.set_ylabel("MAPE over 9 scenes (%)")
    ax.set_xticks(views)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    ax.set_title("v4 with CountGD++ @ 0.1: lifting point")
    fig.tight_layout()
    fig.savefig(OUT / "mask_lift_error_vs_k.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.mask_lift", description=__doc__)
    ap.add_argument("stage", choices=["detect", "masks", "run", "report"])
    ap.add_argument("--arm", choices=["box", "mask"])
    ap.add_argument("--budget-min", type=float, default=8.0)
    ap.add_argument("--max-runs", type=int, default=None)
    ap.add_argument("--k", type=int, default=None, help="run only this number of photos")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    if a.stage == "detect":
        return cmd_detect(a.budget_min)
    if a.stage == "masks":
        return cmd_masks(a.budget_min)
    if a.stage == "run":
        if not a.arm:
            ap.error("run needs --arm")
        return cmd_run(a.arm, a.budget_min, a.max_runs, a.k)
    return cmd_report()


if __name__ == "__main__":
    sys.exit(main())
