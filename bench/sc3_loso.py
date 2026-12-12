"""SC3: leave-one-scene-out selection of the v2 fix settings (docs/REPORT.md, SC7 analysis plan).

    python -m bench.sc3_loso run     # sweep the declared grid over all 9 scenes (resumable)
    python -m bench.sc3_loso select  # per-fold choice -> configs/pivot_a_v2fix.yaml + fold CSVs

For each scene, the grid cell with the lowest mean MAPE over the OTHER 8 scenes (all k, both view
samples) is chosen; the held-out scene is reported with that cell. Ties -> earlier grid cell.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

CFG = Path("configs/pivot_a_v2fix.yaml")
OUT = Path("results/sc3")
GRID_CSV = OUT / "loso_grid.csv"


def bench_config(spec: dict[str, Any], csv_path: Path) -> Any:
    from bench.sweep import BenchConfig

    methods = []
    for cell in spec["grid"]:
        opts = {k: v for k, v in cell.items() if k != "name" and v is not None}
        methods.append(
            {"name": cell["name"], "kind": "countonce", "config": {**spec["fixed"], **opts}}
        )
    return BenchConfig.model_validate(
        {
            "scenes_dir": "data/fruitnerf",
            "csv": str(csv_path),
            "cache_dir": "results/cache",
            "prompt": "fruit",
            "split": "test",
            "datasets": [{"name": "fruitnerf", "root": "data/fruitnerf", "enabled": True}],
            "views": spec["views"],
            "random_samples": spec["random_samples"],
            "even_sample": spec["even_sample"],
            "seed": spec["seed"],
            "order": ["ordered"],
            "spread": ["all"],
            "methods": methods,
            "runs_dir": str(OUT / "loso_runs"),
        }
    )


def run(spec: dict[str, Any]) -> int:
    import countonce.pipeline as pl
    from bench.sweep import dataset_scenes, run_bench

    setattr(pl, "k_grid", lambda *_a, **_k: [])  # noqa: B010  # as in bench.sc3_explore
    setattr(pl, "threshold_grid", lambda *_a, **_k: [])  # noqa: B010
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = bench_config(spec, GRID_CSV)
    print(run_bench(cfg, dataset_scenes(cfg)))
    return 0


def fold_table(rows: list[dict[str, str]], order: list[str]) -> dict[str, Any]:
    """Per held-out scene: chosen cell, its training MAPE, and per-cell held-out MAPE."""
    ape: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        if r["status"] == "ok":
            gt = float(r["gt"])
            ape[(r["scene_id"], r["method"])].append(abs(float(r["pred"]) - gt) / gt)
    scenes = sorted({s for s, _ in ape})
    mean = {key: float(np.mean(v)) for key, v in ape.items()}
    out: dict[str, Any] = {}
    for held in scenes:
        train = [s for s in scenes if s != held]
        score = {c: float(np.mean([mean[(s, c)] for s in train])) for c in order}
        best = min(order, key=lambda c: (round(score[c], 12), order.index(c)))
        out[held] = {"chosen": best, "train_mape": score[best], "heldout_mape": mean[(held, best)]}
    return out


def select(spec: dict[str, Any]) -> int:
    with GRID_CSV.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    order = [c["name"] for c in spec["grid"]]
    folds = fold_table(rows, order)
    cells = {c["name"]: c for c in spec["grid"]}
    spec["folds"] = {
        s: {
            "cell": f["chosen"],
            "settings": {k: v for k, v in cells[f["chosen"]].items() if k != "name"},
            "train_mape": round(f["train_mape"], 4),
            "heldout_mape": round(f["heldout_mape"], 4),
        }
        for s, f in folds.items()
    }
    CFG.write_text(yaml.safe_dump(spec, sort_keys=False))
    with (OUT / "loso_folds.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scene_id", "chosen_cell", "train_mape", "heldout_mape"])
        for s, f in folds.items():
            w.writerow([s, f["chosen"], round(f["train_mape"], 4), round(f["heldout_mape"], 4)])
    print(yaml.safe_dump(spec["folds"], sort_keys=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["run", "select"])
    a = p.parse_args(argv)
    spec = yaml.safe_load(CFG.read_text())
    return run(spec) if a.stage == "run" else select(spec)


if __name__ == "__main__":
    sys.exit(main())
