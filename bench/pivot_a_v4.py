"""A2: Pivot A rerun with CountOnce v4 vs v2, Sum, Max, Median, Tracking (protocol pivot_a_v4).

    python -m bench.pivot_a_v4 run      # v4 on every scene with its LOSO-fold setting (resumable)
    python -m bench.pivot_a_v4 merge    # results/pivot_a/sweep.csv rows + v4 rows -> sweep.csv

``--config`` / ``--out`` (defaults: configs/v4.yaml, results/pivot_a_v4) redirect both stages.

The five original methods are not re-run: their rows (same scenes, same k, same four view samples,
same prompts) are copied from ``results/pivot_a/sweep.csv`` so v2 and v4 are compared on identical
runs. v4 settings per scene come from ``configs/v4.yaml`` ``folds`` (tuned on the OTHER eight scenes
only, SC7 plan; written by ``python -m bench.v4_loso select``). The analysis plan is unchanged.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import yaml

from countonce.run_marker import running_marker

CFG = Path("configs/v4.yaml")
OUT = Path("results/pivot_a_v4")
V4_CSV = OUT / "v4_runs.csv"
SWEEP = OUT / "sweep.csv"
OLD_SWEEP = Path("results/pivot_a/sweep.csv")
METHOD = "co_v4_vggt"
PROTOCOL = "pivot_a_v4"


def point_at(cfg: Path, out: Path) -> None:
    """Redirect config and outputs (v5 rerun); the defaults are the committed v4 paths.

    The runs CSV is named after the protocol dir: ``pivot_a_v4`` -> ``v4_runs.csv``.
    """
    global CFG, OUT, V4_CSV, SWEEP
    CFG, OUT = cfg, out
    V4_CSV = out / f"{out.name.removeprefix('pivot_a_')}_runs.csv"
    SWEEP = out / "sweep.csv"


def scene_config(spec: dict[str, Any], fold: dict[str, Any]) -> Any:
    """BenchConfig for one scene: the fold's v4 setting, all of Pivot A's k and view samples."""
    from bench.sweep import BenchConfig

    return BenchConfig.model_validate(
        {
            "scenes_dir": "data/fruitnerf",
            "csv": str(V4_CSV),
            "cache_dir": "results/cache",
            "prompt": "fruit",
            "split": "test",
            "datasets": [{"name": "fruitnerf", "root": "data/fruitnerf", "enabled": True}],
            "views": spec["views"],
            "random_samples": 3,  # random0..2 + even, as configs/pivot_a.yaml
            "even_sample": True,
            "seed": spec["seed"],
            "order": ["ordered"],
            "spread": ["all"],
            "methods": [
                {
                    "name": METHOD,
                    "kind": "countonce",
                    "config": {**spec["fixed"], **fold["settings"]},
                }
            ],
            "runs_dir": str(OUT / "runs"),
        }
    )


def run(spec: dict[str, Any]) -> int:
    from bench.sweep import dataset_scenes, run_bench

    folds = spec.get("folds")
    if not folds:
        print(f"{CFG} has no folds: run bench.v4_loso run + select first", file=sys.stderr)
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    totals = [0, 0, 0]
    for scene_id, fold in folds.items():
        cfg = scene_config(spec, fold)
        scenes = [s for s in dataset_scenes(cfg) if s["id"] == scene_id]
        if not scenes:
            print(f"warning: scene {scene_id} not found", file=sys.stderr)
            continue
        res = run_bench(cfg, scenes)
        print(scene_id, fold["cell"], res, flush=True)
        totals = [a + b for a, b in zip(totals, res, strict=True)]
    print("ran/skipped/errored", totals)
    return 0


def merge() -> int:
    with OLD_SWEEP.open(newline="") as fh:
        old = list(csv.DictReader(fh))
    with V4_CSV.open(newline="") as fh:
        new = [r for r in csv.DictReader(fh) if r["method"] == METHOD]
    fields = list(old[0])
    for r in new:
        r["method"] = METHOD
    OUT.mkdir(parents=True, exist_ok=True)
    with SWEEP.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(old)
        w.writerows(new)
    print(f"{SWEEP}: {len(old)} original rows + {len(new)} v4 rows")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=["run", "merge"])
    p.add_argument("--config", type=Path, default=CFG, help="spec with the selected folds")
    p.add_argument("--out", type=Path, default=OUT, help="output dir (runs CSV, sweep.csv, runs/)")
    a = p.parse_args(argv)
    point_at(a.config, a.out)
    if a.stage == "merge":
        return merge()
    with running_marker(OUT):
        return run(yaml.safe_load(a.config.read_text()))


if __name__ == "__main__":
    sys.exit(main())
