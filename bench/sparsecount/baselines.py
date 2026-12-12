"""Baseline submissions from committed Pivot A CSVs (no GPU, no ``data/``).

    python -m bench.sparsecount.baselines [--k 10]

Reads ``results/pivot_a_v4/sweep.csv`` (committed; Sum/Max/Median/Tracking/v2/v4 on the nine
FruitNeRF test scenes). A scene's prediction is the mean over the sweep's view samples at ``k``
views. Writes ``bench/sparsecount/submissions/<method>.json`` and ``scores.csv``.

``baseline-vlm`` comes from ``results/a12_vlm/predictions.csv`` (one free-tier VLM, SparseCount
test split plus FruitNeRF real). Only ``status=ok`` rows are predictions; a scene whose every
row is a refusal, error or parse failure is left out of the submission and counted in the
``n_unanswered`` column of ``scores.csv``. Nothing is imputed.

The other baselines cover FruitNeRF only (SparseCount-Synth has no cached detections). All
rows are scored with ``allow_partial``; coverage is in ``scores.csv``.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from bench.sparsecount import evaluate, loaders, submission

ROOT = Path(__file__).resolve().parents[2]
SWEEP = ROOT / "results" / "pivot_a_v4" / "sweep.csv"
VLM_PREDICTIONS = ROOT / "results" / "a12_vlm" / "predictions.csv"
VLM_METHOD = "baseline-vlm"
VLM_K = 10  # photos requested per scene in A12 (SparseCount-Synth has only 6 views)
OUT_DIR = Path(__file__).resolve().parent / "submissions"
METHODS = {
    "sum": "baseline-sum",
    "max": "baseline-max",
    "median": "baseline-median",
    "tracking": "baseline-tracking",
    "co_v2_vggt": "countonce-v2",
    "co_v4_vggt": "countonce-v4",
}
NOTE = (
    "Mean over the Pivot A view samples at k={k} views, from committed {sweep}. FruitNeRF scenes "
    "only: SparseCount-Synth has no cached detections, so those are omitted. "
    "Mean-of-predictions MAPE differs from the per-sample mean MAPE in REPORT."
)
VLM_NOTE = (
    "One call per scene to {model} on {date} (prompt count_unique.v1, up to {k} photos per scene, "
    "6 for SparseCount-Synth), from committed {src}. Only status=ok rows are predictions; "
    "{n_missing} scene(s) with no usable answer are missing, not imputed."
)


def build(sweep: Path = SWEEP, k: int = 10) -> dict[str, submission.Submission]:
    acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with open(sweep, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["status"] == "ok" and r["method"] in METHODS and int(r["n_views"]) == k:
                acc[r["method"]][r["scene_id"]].append(float(r["pred"]))
    out = {}
    for m, name in METHODS.items():
        if not acc[m]:
            continue
        out[name] = submission.parse(
            {
                "schema_version": submission.SCHEMA_VERSION,
                "method": name,
                "notes": NOTE.format(k=k, sweep=sweep.relative_to(ROOT).as_posix()),
                "predictions": {
                    sid: {"count": round(float(np.mean(v)), 3)} for sid, v in sorted(acc[m].items())
                },
            }
        )
    return out


def build_vlm(
    path: Path = VLM_PREDICTIONS,
) -> tuple[submission.Submission, int, str, str]:
    """``baseline-vlm`` from the A12 CSV; returns it with the unanswered-scene count, model, date.

    A scene retried after a transient error has an ``error`` row and a later ``ok`` row: the
    ``ok`` row is the prediction. A scene with no ``ok`` row is unanswered.
    """
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    preds: dict[str, float] = {}
    for r in rows:
        if r["status"] == "ok":
            preds[r["scene_id"]] = float(r["pred"])
    unanswered = {r["scene_id"] for r in rows} - preds.keys()
    models = sorted({r["model"] for r in rows})
    dates = sorted({r["date"] for r in rows})
    model, date = ", ".join(models), ", ".join(dates)
    k = max(int(r["k_requested"]) for r in rows)
    sub = submission.parse(
        {
            "schema_version": submission.SCHEMA_VERSION,
            "method": VLM_METHOD,
            "notes": VLM_NOTE.format(
                model=model,
                date=date,
                k=k,
                src=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name,
                n_missing=len(unanswered),
            ),
            "predictions": {sid: {"count": c} for sid, c in sorted(preds.items())},
        }
    )
    return sub, len(unanswered), model, date


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.sparsecount.baselines")
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args(argv)
    registry = loaders.load_registry()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    subs = {name: (sub, "", a.k) for name, sub in build(k=a.k).items()}
    vlm, n_unanswered, _, _ = build_vlm()
    subs[VLM_METHOD] = (vlm, n_unanswered, VLM_K)
    for name, (sub, unanswered, k) in subs.items():
        (OUT_DIR / f"{name}.json").write_text(
            sub.model_dump_json(indent=2, exclude_none=True) + "\n"
        )
        res = evaluate.evaluate(sub, registry, "test", allow_partial=True)
        for dom, m in {"ALL": res["overall"], **res["per_domain"]}.items():
            ci = m["mape_ci"] or {"low": "", "high": ""}
            rows.append(
                [
                    name,
                    k,
                    dom,
                    m["n"],
                    res["n_scenes_expected"] if dom == "ALL" else "",
                    m["mape"],
                    ci["low"],
                    ci["high"],
                    m["signed_error"],
                    m["mae"],
                    unanswered if dom == "ALL" else "",
                ]
            )
    with open(OUT_DIR / "scores.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "method",
                "k",
                "domain",
                "n_scored",
                "n_expected_test",
                "mape",
                "mape_ci_low",
                "mape_ci_high",
                "signed_error",
                "mae",
                "n_unanswered",
            ]
        )
        w.writerows(rows)
    print(f"wrote {len({r[0] for r in rows})} baseline submissions to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
