"""Frozen run of every method on the owner's capture-day scenes (G-C).

    python -m bench.own_capture run      # GPU: frozen test split -> results/own_capture/runs.csv
    python -m bench.own_capture predict  # CPU: predictions.csv for ``capture_splits.py gate``

Runbook: docs/CAPTURE_DAY_RUNBOOK.md. Pre-registered 2026-12-12, before any capture exists.
Methods and settings are fixed here, not tuned on own data: GroundingDINO at the frozen
SparseCount threshold, Sum/Max/Median/tracking, and CountOnce v4 at the modal LOSO cell of
``configs/v4.yaml``. Each scene runs at k in {3, 5, 10, 20} capped by its photo count, even
sample + 2 random samples, seed 0. A scene's prediction is the mean over its samples at k = 10
(the Pivot A headline k), or at its largest k when it has fewer than 10 photos. Only scenes
whose frozen split is ``test`` run, and ``capture_splits.py verify`` must pass first, so a
scene added after the freeze cannot enter.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCENES = ROOT / "data" / "scenes"
OUT = ROOT / "results" / "own_capture"
VIEWS = (3, 5, 10, 20)
HEADLINE_K = 10


def test_scenes() -> list[dict[str, Any]]:
    from bench.sweep import discover_scenes

    rc = subprocess.run([sys.executable, str(ROOT / "scripts/capture_splits.py"), "verify"])
    if rc.returncode:
        raise SystemExit("capture_splits verify failed: freeze the splits before running")
    return [s for s in discover_scenes(SCENES) if s["gt"].get("split") == "test"]


def methods() -> list[dict[str, Any]]:
    frozen = yaml.safe_load((ROOT / "configs/sparsecount/detector_frozen.yaml").read_text())
    folds = yaml.safe_load((ROOT / "configs/v4.yaml").read_text())["folds"]
    cells = [f["cell"] for f in folds.values()]
    mode = max(sorted(set(cells)), key=cells.count)
    v4 = next(f["settings"] for f in folds.values() if f["cell"] == mode)
    det = {"score_threshold": frozen["score_threshold"]}
    out: list[dict[str, Any]] = [
        {"name": b, "kind": "baseline", "baseline": b, "config": det}
        for b in ("sum", "max", "median")
    ]
    out.append({"name": "tracking", "kind": "baseline", "baseline": "tracking", "config": det})
    out.append(
        {
            "name": "countonce_v4",
            "kind": "countonce",
            "config": {
                **det,
                "assoc": "v4",
                "backbone": "vggt",
                "appearance_model": "dinov2_vits14",
                "v4_reproj_thr": 0.5,
                "v4_merge_radius": 0.5,
                **v4,
                "static_check": "warn",
            },
        }
    )
    return out


def run() -> int:
    from bench.sweep import BenchConfig, run_bench

    scenes = test_scenes()
    if not scenes:
        print("no frozen test scenes under data/scenes; nothing to run")
        return 1
    totals = [0, 0, 0]
    for s in scenes:
        n = len(list((s["dir"] / "images").iterdir()))
        cfg = BenchConfig.model_validate(
            {
                "scenes_dir": str(SCENES),
                "csv": str(OUT / "runs.csv"),
                "cache_dir": "results/cache",
                "prompt": "object",
                "split": "test",
                "views": [k for k in VIEWS if k <= n] or [n],
                "random_samples": 2,
                "even_sample": True,
                "seed": 0,
                "order": ["ordered"],
                "spread": ["all"],
                "methods": methods(),
                "runs_dir": str(OUT / "runs"),
            }
        )
        res = run_bench(cfg, [s])
        totals = [a + b for a, b in zip(totals, res, strict=True)]
        print(s["id"], "ran/skipped/errored", res, flush=True)
    return 1 if totals[2] else 0


def predict() -> int:
    from countonce.io_atomic import atomic_write_csv

    with (OUT / "runs.csv").open() as fh:
        rows = [r for r in csv.DictReader(fh) if r["status"] == "ok"]
    by: defaultdict[tuple[str, str], dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in rows:
        by[(r["scene_id"], r["method"])][int(r["n_views"])].append(float(r["pred"]))
    out = []
    for (sid, m), ks in sorted(by.items()):
        k = HEADLINE_K if HEADLINE_K in ks else max(ks)  # a scene with < 10 photos uses its max k
        out.append(
            {"scene_id": sid, "method": m, "pred": round(statistics.fmean(ks[k]), 3), "k": k}
        )
    atomic_write_csv(OUT / "predictions.csv", out, fieldnames=["scene_id", "method", "pred", "k"])
    print(json.dumps({"scenes": len({r["scene_id"] for r in out}), "rows": len(out)}))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.own_capture", description=__doc__)
    ap.add_argument("stage", choices=["run", "predict"])
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    return run() if a.stage == "run" else predict()


if __name__ == "__main__":
    sys.exit(main())
