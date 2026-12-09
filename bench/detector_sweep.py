"""Detector x tiling x threshold sweep on the Fuji-SfM TRAINING windows (R3).

    PYTHONPATH=. .venv/bin/python -m bench.detector_sweep

Wraps ``bench.detector_pr.run_harness`` for every (detector, tile size) and pools the per-frame
rows into one micro P/R/F1 row per (detector, tiling, threshold), plus wall-clock seconds per frame
spent in the model (cache misses only; timings persist in a sidecar JSON so reruns keep them).
Output: ``results/detector_sweep_fuji_train.csv``. Training trees only.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bench import detector_pr as dp

OUT = Path("results/detector_sweep_fuji_train.csv")
TIMING_JSON = Path("runs/fuji_core/cache/detector_sweep_timing.json")
DETECTOR_SET = ("gdino-tiny", "gdino-base", "owlv2")
THRESHOLDS = (0.1, 0.2, 0.3)
FIELDS = ("detector", "tiling", "threshold", "frames", "tp", "fp", "fn", "precision", "recall",
          "f1", "sec_per_frame", "timed_frames")  # fmt: skip


def _timing() -> dict[str, list[float]]:
    return json.loads(TIMING_JSON.read_text()) if TIMING_JSON.exists() else {}


def sweep(
    detectors: Sequence[str] = DETECTOR_SET,
    tilings: Sequence[str] = dp.TILINGS,
    thresholds: Sequence[float] = THRESHOLDS,
    ks: Sequence[int] = (10,),
    out: Path = OUT,
) -> list[dict[str, Any]]:
    out_rows: list[dict[str, Any]] = []
    for det in detectors:
        for tiling in tilings:
            rows = dp.run_harness(
                detector=det, thresholds=thresholds, tiling=tiling, ks=ks,
                out_csv=Path(f"runs/fuji_core/cache/detector_sweep_{det}_{tiling}.csv"),
            )  # fmt: skip
            new = dp.TIMING.pop((det, tiling), None)
            tm = _timing()
            if new:
                tm[f"{det}|{tiling}"] = new  # a fresh full computation replaces older timing
                TIMING_JSON.parent.mkdir(parents=True, exist_ok=True)
                TIMING_JSON.write_text(json.dumps(tm))
            secs, n = tm.get(f"{det}|{tiling}", [float("nan"), 0.0])
            for t in thresholds:
                s = dp.summarize([r for r in rows if float(r["threshold"]) == t])
                out_rows.append(
                    {"detector": det, "tiling": tiling, "threshold": t,
                     "frames": int(s["frames"]), "tp": s["tp"], "fp": s["fp"], "fn": s["fn"],
                     "precision": round(s["P"], 4), "recall": round(s["R"], 4),
                     "f1": round(s["F1"], 4),
                     "sec_per_frame": round(secs / n, 4) if n else float("nan"),
                     "timed_frames": int(n)}
                )  # fmt: skip
            _write(out_rows, out)  # partial results survive an interruption
            print(det, tiling, "done", flush=True)
    return out_rows


def _write(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--detectors", nargs="+", default=list(DETECTOR_SET))
    ap.add_argument("--tilings", nargs="+", default=list(dp.TILINGS))
    ap.add_argument("--thresholds", type=float, nargs="+", default=list(THRESHOLDS))
    ap.add_argument("--ks", type=int, nargs="+", default=[10])
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    sweep(a.detectors, a.tilings, a.thresholds, a.ks, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
