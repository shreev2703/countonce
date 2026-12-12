"""Leave-one-scene-out coverage of sensitivity, split-conformal and Jackknife+ intervals (A8).

``python -m bench.calibration_coverage`` writes ``results/calibration/coverage.csv`` from
committed per-scene CSVs only (no GPU):

* real: FruitNeRF trees, ``results/pivot_a_v4/v4_runs.csv`` (v4 counts with sensitivity range,
  averaged over view samples per tree) at k = 3, 5, 10, 20. n = 9 trees, far below the 15 real
  scenes PLAN 8.8 requires, so the numbers are descriptive and carry no guarantee.
* synthetic: ``results/bench_synth_assoc_v3_capped.csv`` (100 DAG-v3 synthetic episodes). This
  is a method check on synthetic data, not SparseCount-Synth (no CountOnce predictions with
  ranges are committed for it). No range is available, so sigma is the constant floor.

For each scene i the intervals are built from the other n-1 scenes and scored on scene i.
Where n-1 is too small for a finite interval at the level the row says so (``n_valid`` = 0).
"""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from bench.calibration import TUNERS, CalibrationScene
from countonce.conformal import (
    SIGMA_FLOOR,
    CalibrationError,
    jackknife_plus_interval,
    leave_one_out,
    min_calibration_size,
    normalized_scores,
    sigma_hat,
    split_conformal_interval,
)

V4_RUNS = Path("results/pivot_a_v4/v4_runs.csv")
SYNTH_RUNS = Path("results/bench_synth_assoc_v3_capped.csv")
OUT = Path("results/calibration/coverage.csv")
LEVELS = (0.8, 0.9)
FIELDS = [
    "dataset", "kind", "pipeline_method", "k", "interval_method", "level", "n_scenes",
    "n_train", "n_valid", "coverage", "mean_width", "median_width", "min_n_for_level", "note",
]  # fmt: skip

REAL_NOTE = "real FruitNeRF trees; n too small for a guarantee (PLAN 8.8 needs >= 15); descriptive"
SYNTH_NOTE = (
    "synthetic DAG-v3 episodes, method check only (not SparseCount-Synth); "
    "no range available so sigma = floor"
)


def real_scenes(path: Path = V4_RUNS) -> dict[int, list[CalibrationScene]]:
    """Per k: one scene per tree, pred/low/high averaged over the view samples."""
    acc: dict[tuple[int, str], list[dict[str, str]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["status"] == "ok" and r["low"] and r["high"]:
                acc[(int(r["n_views"]), r["scene_id"])].append(r)
    out: dict[int, list[CalibrationScene]] = defaultdict(list)
    for (k, sid), rs in sorted(acc.items()):
        m = {c: statistics.fmean(float(r[c]) for r in rs) for c in ("pred", "gt", "low", "high")}
        out[k].append(CalibrationScene(sid, m["gt"], m["pred"], m["low"], m["high"], "real"))
    return dict(out)


def synth_scenes(path: Path = SYNTH_RUNS, method: str = "v3") -> list[CalibrationScene]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "ok" and r["method"] == method]
    return [
        # no sensitivity range: zero width so sigma_hat falls to the floor
        CalibrationScene(r["scene_id"], float(r["gt"]), float(r["pred"]),
                         float(r["pred"]), float(r["pred"]), "synthetic")
        for r in rows
    ]  # fmt: skip


def loso_intervals(
    scenes: Sequence[CalibrationScene], method: str, level: float
) -> list[tuple[float, float] | None]:
    """Interval for each scene from the other scenes (``None`` where n-1 is too small)."""
    out: list[tuple[float, float] | None] = []
    for i, s in enumerate(scenes):
        train = [t for j, t in enumerate(scenes) if j != i]
        try:
            if method == "sensitivity":
                out.append((s.low, s.high))
            elif method == "split_conformal":
                sig = [sigma_hat(t.low, t.high) for t in train]
                scores = normalized_scores([t.y for t in train], [t.count for t in train], sig)
                out.append(
                    split_conformal_interval(s.count, sigma_hat(s.low, s.high), list(scores), level)
                )
            else:  # jackknife_plus with the global-scale tuned parameter
                fit, predict = TUNERS["scale"]
                thetas, resid = leave_one_out(train, lambda t: t.y, fit, predict)
                mus = [theta * s.count for theta in thetas]
                out.append(jackknife_plus_interval(mus, resid, level))
        except CalibrationError:
            out.append(None)
    return out


def _row(
    dataset: str, kind: str, pm: str, k: int | None, method: str, level: float,
    scenes: Sequence[CalibrationScene], note: str,
) -> dict[str, object]:  # fmt: skip
    ivs = loso_intervals(scenes, method, level)
    ok = [(s, iv) for s, iv in zip(scenes, ivs, strict=True) if iv is not None]
    widths = [hi - lo for _, (lo, hi) in ok]
    cover = [lo <= s.y <= hi for s, (lo, hi) in ok]
    return {
        "dataset": dataset, "kind": kind, "pipeline_method": pm, "k": "" if k is None else k,
        "interval_method": method, "level": level or "", "n_scenes": len(scenes),
        "n_train": len(scenes) - 1, "n_valid": len(ok),
        "coverage": f"{sum(cover) / len(cover):.4f}" if ok else "",
        "mean_width": f"{statistics.fmean(widths):.2f}" if ok else "",
        "median_width": f"{statistics.median(widths):.2f}" if ok else "",
        "min_n_for_level": min_calibration_size(level) if method != "sensitivity" else "",
        "note": note if ok else note + "; n-1 calibration scenes too few for a finite interval",
    }  # fmt: skip


def build_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for k, sc in sorted(real_scenes().items()):
        for m in ("sensitivity", "split_conformal", "jackknife_plus"):
            for lv in LEVELS if m != "sensitivity" else (0.0,):
                rows.append(_row("fruitnerf_real", "real", "co_v4_vggt", k, m, lv, sc, REAL_NOTE))
    syn = synth_scenes()
    for m in ("split_conformal", "jackknife_plus"):
        for lv in LEVELS:
            rows.append(_row("dag_v3_synthetic", "synthetic", "v3", None, m, lv, syn, SYNTH_NOTE))
    return rows


def main() -> None:
    rows = build_rows()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT} (floor sigma {SIGMA_FLOOR})")


if __name__ == "__main__":
    main()
