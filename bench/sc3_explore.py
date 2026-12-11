"""SC3 fast evaluator: runs the real pipeline over cached recon/detections with the confidence
sensitivity grid reduced to the default cell, so only lift + associate are paid per setting.

    .venv/bin/python -m bench.sc3_explore --config results/sc3/explore.yaml --scenes apple --out ...
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    import countonce.pipeline as pl
    from bench.sweep import BenchConfig, dataset_scenes, run_bench

    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--scenes", nargs="*", default=[], help="substrings of scene ids; empty = all")
    p.add_argument("--csv", type=Path, required=True)
    a = p.parse_args(argv)
    pl.k_grid = lambda *_a, **_k: []  # type: ignore[assignment]
    pl.threshold_grid = lambda *_a, **_k: []  # type: ignore[assignment]
    cfg = BenchConfig.from_yaml(a.config).model_copy(update={"csv": a.csv})
    a.csv.parent.mkdir(parents=True, exist_ok=True)
    scenes = [s for s in dataset_scenes(cfg) if not a.scenes or any(x in s["id"] for x in a.scenes)]
    print(run_bench(cfg, scenes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
