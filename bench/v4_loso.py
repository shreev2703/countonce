"""A1: leave-one-scene-out tuning of the v4 epipolar threshold and similarity weight (SC7 plan).

    python -m bench.v4_loso run     # sweep configs/v4.yaml's grid over all scenes (resumable)
    python -m bench.v4_loso select  # per-fold choice -> `folds:` in configs/v4.yaml + fold CSV

``--config`` / ``--out`` (defaults: configs/v4.yaml, results/v4) point both stages elsewhere, e.g.
the v5 rerun; ``select`` writes ``folds:`` only into the named config.

Same protocol and code as bench.sc3_loso (per held-out scene, the grid cell with the lowest mean
MAPE over the OTHER scenes; ties go to the earlier cell); only the config and output paths differ.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from bench import sc3_loso

CFG = Path("configs/v4.yaml")
OUT = Path("results/v4")


def _point_at(cfg: Path, out: Path) -> None:
    sc3_loso.CFG, sc3_loso.OUT, sc3_loso.GRID_CSV = cfg, out, out / "loso_grid.csv"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["run", "select"])
    p.add_argument(
        "--config", type=Path, default=CFG, help="spec with grid; select writes folds: here"
    )
    p.add_argument(
        "--out", type=Path, default=OUT, help="output dir (loso_grid.csv, loso_folds.csv)"
    )
    a = p.parse_args(argv)
    _point_at(a.config, a.out)
    spec = yaml.safe_load(a.config.read_text())
    return sc3_loso.run(spec) if a.stage == "run" else sc3_loso.select(spec)


if __name__ == "__main__":
    sys.exit(main())
