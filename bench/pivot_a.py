"""Pivot A controlled sweep driver (P5): views x methods on FruitNeRF, plus the P4 oracle grid.

Called by ``scripts/run_pivot_a_sweeps.sh``. The sweep writes ``<out>.partial`` and renames it only
when finished; a stage whose final CSV exists is skipped, and the bench runner resumes from the
``.partial`` rows after an interruption. ``--dry-run`` prints the plan without touching the data
root, the GPU or any output file.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_CONFIG = Path("configs/pivot_a.yaml")
WALL_FIELDS = ["scene_id", "tier", "n_jobs", "wall_clock_s"]


def plan(cfg: Any) -> dict[str, Any]:
    """Grid description from the config alone (no scene loading)."""
    from bench.sweep import view_samples

    samples = len(view_samples(cfg))
    methods = [m.name for m in cfg.all_methods()]
    per_scene = len(cfg.views) * samples * len(methods) * len(cfg.order) * len(cfg.spread)
    return {
        "ks": list(cfg.views),
        "methods": methods,
        "data_root": str(next((d.root for d in cfg.datasets if d.enabled), "")),
        "jobs_per_scene": per_scene,
        "stages": ["sweep", "wall_clock", "oracle"],
    }


def wall_clock_rows(rows: list[dict[str, str]], tiers: dict[str, str]) -> list[dict[str, Any]]:
    """Sum ``runtime_s`` per scene over every finished row (seconds, wall clock)."""
    tot: dict[str, float] = defaultdict(float)
    n: dict[str, int] = defaultdict(int)
    for r in rows:
        try:
            t = float(r["runtime_s"])
        except (KeyError, ValueError):
            continue
        tot[r["scene_id"]] += t
        n[r["scene_id"]] += 1
    return [
        {"scene_id": s, "tier": tiers.get(s, ""), "n_jobs": n[s], "wall_clock_s": round(tot[s], 3)}
        for s in sorted(tot)
    ]


def _write(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def run_sweep(cfg: Any, out: Path) -> tuple[int, int, int]:
    from bench.runner import read_rows
    from bench.sweep import dataset_scenes, run_bench

    partial = out.with_suffix(out.suffix + ".partial")
    cfg = cfg.model_copy(update={"csv": partial})
    partial.parent.mkdir(parents=True, exist_ok=True)
    scenes = dataset_scenes(cfg)
    if not scenes:
        raise FileNotFoundError("no FruitNeRF scenes found (is data/fruitnerf populated?)")
    res = run_bench(cfg, scenes)
    tiers = {s["id"]: str(s.get("tier", "")) for s in scenes}
    _write(
        out.with_name(out.stem + "_wall_clock.csv"),
        wall_clock_rows(read_rows(partial), tiers),
        WALL_FIELDS,
    )
    partial.replace(out)
    return res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Pivot A controlled sweep (P5)")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--out-dir", type=Path, default=Path("results/pivot_a"))
    p.add_argument("--data-root", type=Path, help="override the FruitNeRF root")
    p.add_argument("--stage", choices=["sweep", "oracle", "all"], default="all")
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit; no I/O")
    a = p.parse_args(argv)

    from bench.sweep import BenchConfig

    cfg = BenchConfig.from_yaml(a.config)
    if a.data_root is not None:
        ds = [d.model_copy(update={"root": a.data_root}) for d in cfg.datasets]
        cfg = cfg.model_copy(update={"datasets": ds})
    sweep_csv = a.out_dir / "sweep.csv"
    oracle_csv = a.out_dir / "oracle_curve.csv"
    if a.dry_run:
        pl = plan(cfg)
        print(f"pivot_a plan: k={pl['ks']} methods={pl['methods']}")
        print(f"  data root: {pl['data_root']} (not read in dry-run)")
        print(f"  {pl['jobs_per_scene']} jobs per scene; stages: {', '.join(pl['stages'])}")
        print(f"  outputs: {sweep_csv}, {a.out_dir / 'sweep_wall_clock.csv'}, {oracle_csv}")
        return 0

    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.stage in ("sweep", "all"):
        if sweep_csv.exists():
            print(f"sweep: {sweep_csv} exists, skipping")
        else:
            try:
                ran, skipped, errored = run_sweep(cfg, sweep_csv)
            except (FileNotFoundError, ValueError) as exc:
                print(f"pivot_a: error: {exc}", file=sys.stderr)
                return 2
            print(f"sweep: ran {ran}, skipped {skipped}, errored {errored} -> {sweep_csv}")
    if a.stage in ("oracle", "all"):
        if oracle_csv.exists():
            print(f"oracle: {oracle_csv} exists, skipping")
        else:
            from bench.oracle_curve import main as oracle_main

            oracle_main(["--out", str(oracle_csv)])  # write_csv is itself atomic (.partial)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
