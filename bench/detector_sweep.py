"""Detector x tiling x threshold sweep on the Fuji-SfM TRAINING windows (R3).

    PYTHONPATH=. .venv/bin/python -m bench.detector_sweep            # sweep, then freeze
    PYTHONPATH=. .venv/bin/python -m bench.detector_sweep --freeze-only   # re-freeze from the CSV

Wraps ``bench.detector_pr.run_harness`` for every (detector, tile size) and pools the per-frame
rows into one micro P/R/F1 row per (detector, tiling, threshold), plus wall-clock seconds per frame
spent in the model (cache misses only; timings persist in a sidecar JSON so reruns keep them).
Output: ``results/detector_sweep_fuji_train.csv``. Training trees only.

Freeze rule (R3, fixed before the sweep): the baseline is untiled GDINO-tiny at the frozen
``configs/fuji_core.yaml`` score threshold. The best-F1 row replaces it only if it has higher
recall at equal or better precision; otherwise the baseline is kept and the file says so. The
choice is written to ``configs/fuji_core_tiled.yaml`` as ``Config`` keys plus ``merge_k``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bench import detector_pr as dp

OUT = Path("results/detector_sweep_fuji_train.csv")
BASE_CONFIG = Path("configs/fuji_core.yaml")
FROZEN = Path("configs/fuji_core_tiled.yaml")
BASELINE = ("gdino-tiny", "off")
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
    sides: Sequence[str] = ("east", "west"),
) -> list[dict[str, Any]]:
    out_rows: list[dict[str, Any]] = []
    for det in detectors:
        for tiling in tilings:
            rows = dp.run_harness(
                detector=det, thresholds=thresholds, tiling=tiling, ks=ks, sides=sides,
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


def choose(
    rows: Sequence[dict[str, Any]], baseline_threshold: float
) -> tuple[dict[str, Any], bool, str]:
    """(chosen row, kept_baseline, reason) under the module's freeze rule."""
    ok = [r for r in rows if math.isfinite(float(r["f1"]))]
    base = [r for r in ok if (r["detector"], str(r["tiling"])) == BASELINE
            and math.isclose(float(r["threshold"]), baseline_threshold)]  # fmt: skip
    if not base:
        raise ValueError(f"no {BASELINE} row at threshold {baseline_threshold} in the sweep")
    b = base[0]
    best = max(ok, key=lambda r: (float(r["f1"]), float(r["recall"])))
    if best is b:
        return b, True, "the baseline has the best F1"
    if float(best["recall"]) > float(b["recall"]) and float(best["precision"]) >= float(
        b["precision"]
    ):
        return (
            best,
            False,
            (
                f"best F1 {float(best['f1']):.4f} vs baseline {float(b['f1']):.4f}; recall "
                f"{float(best['recall']):.4f} > {float(b['recall']):.4f} at precision "
                f"{float(best['precision']):.4f} >= {float(b['precision']):.4f}"
            ),
        )
    return (
        b,
        True,
        (
            f"best-F1 row {best['detector']}/{best['tiling']}/{best['threshold']} (F1 "
            f"{float(best['f1']):.4f}) does not beat the baseline on recall at equal or better "
            "precision"
        ),
    )


def freeze(
    rows: Sequence[dict[str, Any]],
    path: Path = FROZEN,
    base_config: Path = BASE_CONFIG,
    tile_overlap: float = dp.TILE_OVERLAP,
    source: Path = OUT,
) -> dict[str, Any]:
    """Write the frozen tiled-detection config; returns the YAML mapping."""
    import yaml

    base = yaml.safe_load(base_config.read_text()) or {}
    row, kept, why = choose(rows, float(base["score_threshold"]))
    _, opts = dp.DETECTORS[row["detector"]]
    tiling = str(row["tiling"])
    cfg: dict[str, Any] = {
        "detector": dp.DETECTORS[row["detector"]][0],
        "detector_options": dict(opts),
        "tile_size": 0 if tiling == "off" else int(tiling),
        "tile_overlap": tile_overlap,
        "tile_merge": "nms",
        "score_threshold": float(row["threshold"]),
        "merge_k": float(base["merge_k"]),
    }
    head = [
        "# Frozen detector config (R3), chosen on the Fuji-SfM TRAINING windows only by",
        f"# bench/detector_sweep.py from {source}. Never edit after looking at test-split numbers.",
        f"# Choice: {row['detector']} tiling={tiling} threshold={row['threshold']} "
        f"(P {row['precision']}, R {row['recall']}, F1 {row['f1']}).",
        f"# {'Kept the old default: ' if kept else 'Replaces the old default: '}{why}.",
        f"# merge_k carried over from {base_config}. R4 adds the hallucination keys below.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(head) + "\n" + yaml.safe_dump(cfg, sort_keys=False))
    return cfg


def _read(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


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
    ap.add_argument("--sides", nargs="+", default=["east", "west"], choices=["east", "west"])
    ap.add_argument("--freeze-to", type=Path, default=FROZEN)
    ap.add_argument("--no-freeze", action="store_true", help="sweep only")
    ap.add_argument("--freeze-only", action="store_true", help="freeze from an existing --out CSV")
    a = ap.parse_args(argv)
    if not a.freeze_only:
        import yaml

        # the freeze rule compares against untiled GDINO-tiny at the frozen threshold
        base_t = float(yaml.safe_load(BASE_CONFIG.read_text())["score_threshold"])
        thresholds = sorted({*a.thresholds, base_t})
        sweep(a.detectors, a.tilings, thresholds, a.ks, a.out, a.sides)
        print("wrote", a.out)
    if not a.no_freeze:
        cfg = freeze(_read(a.out), a.freeze_to, source=a.out)
        print("froze", a.freeze_to, cfg)


if __name__ == "__main__":
    main()
