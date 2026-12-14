"""F7: frozen CountOnce-Match v3 (registry v002) on the 9 FruitNeRF scenes, Pivot A protocol.

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m bench.match_v3_real run     # CPU, resumable
    .venv/bin/python -m bench.match_v3_real report                       # CSVs + REPORT table

Inputs are identical to v2/v4: same scenes, k in {3,5,10,20}, same three random samples + even
sample, same cached detections and VGGT reconstructions in ``results/cache``. No retraining; the
association threshold is the 0.5 default fixed in E7 (val only), never tuned on these scenes.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from bench.sweep import BenchConfig

OUT = Path("results/match_v3_real")
RUNS = OUT / "v3_runs.csv"
CKPT = "models/checkpoints/v002.pt"
METHOD = "co_v3_vggt"
V4_SWEEP = Path("results/pivot_a_v4/sweep.csv")


def bench_config() -> BenchConfig:
    from bench.sweep import BenchConfig

    return BenchConfig.model_validate(
        {
            "scenes_dir": "data/fruitnerf",
            "csv": str(RUNS),
            "cache_dir": "results/cache",
            "prompt": "fruit",
            "split": "test",
            "datasets": [{"name": "fruitnerf", "root": "data/fruitnerf", "enabled": True}],
            "views": [3, 5, 10, 20],
            "random_samples": 3,
            "even_sample": True,
            "seed": 0,
            "order": ["ordered"],
            "spread": ["all"],
            "methods": [
                {
                    "name": METHOD,
                    "kind": "countonce",
                    "config": {
                        "assoc": "v3",
                        "backbone": "vggt",
                        "appearance_model": "dinov2_vits14",
                        "v3_checkpoint": CKPT,
                    },
                }
            ],
            "runs_dir": str(OUT / "runs"),
        }
    )


def run() -> int:
    from bench.sweep import dataset_scenes, run_bench
    from countonce.run_marker import running_marker

    OUT.mkdir(parents=True, exist_ok=True)
    cfg = bench_config()
    with running_marker(OUT):
        res = run_bench(cfg, dataset_scenes(cfg))
    print("ran/skipped/errored", res)
    return 0 if res[2] == 0 else 1


def report() -> int:
    from bench.pivot_a_report import scene_bootstrap_ci
    from bench.pivot_a_v4_report import V2, V4, _ape, scene_mean

    with V4_SWEEP.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["method"] in (V2, V4)]
    with RUNS.open(newline="") as fh:
        rows += [r for r in csv.DictReader(fh) if r["method"] == METHOD and r["status"] == "ok"]
    out = []
    for k in (3, 5, 10, 20):
        per = {m: scene_mean(rows, m, k, _ape) for m in (V2, V4, METHOD)}
        scenes = sorted(set.intersection(*(set(v) for v in per.values())))
        row: dict[str, float] = {"k": k, "n_scenes": len(scenes)}
        for m, tag in ((V2, "v2"), (V4, "v4"), (METHOD, "v3")):
            vals = np.array([per[m][s] for s in scenes])
            lo, hi = scene_bootstrap_ci(vals.tolist())
            row[f"mape_{tag}"] = float(vals.mean())
            row[f"ci_lo_{tag}"], row[f"ci_hi_{tag}"] = lo, hi
        for m, tag in ((V2, "v2"), (V4, "v4")):
            d = np.array([per[METHOD][s] - per[m][s] for s in scenes])
            lo, hi = scene_bootstrap_ci(d.tolist())
            row[f"diff_v3_minus_{tag}"], row[f"diff_ci_lo_{tag}"], row[f"diff_ci_hi_{tag}"] = (
                float(d.mean()),
                lo,
                hi,
            )
        out.append(row)
    path = OUT / "v3_vs_v2_v4_by_k.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    ts = {}
    for r in out:
        print(r)
        ts[str(r["k"])] = {k: float(v) for k, v in r.items()}
    (OUT / "finding.json").write_text(json.dumps(ts, indent=2) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=["run", "report"])
    a = p.parse_args(argv)
    return run() if a.stage == "run" else report()


if __name__ == "__main__":
    sys.exit(main())
