#!/usr/bin/env python
"""Synth-only pooled scores: the 70 SparseCount-Synth test scenes without the 9 FruitNeRF scenes.

The ALL rows of ``bench/sparsecount/submissions/scores.csv`` pool 79 scenes (70 Synth + 9
FruitNeRF), but the known-camera arms exist on Synth only (70 scenes). Comparing v4 (79) with v4
known-camera (70) therefore mixes scene sets. This pools the ``synth:*`` domain rows, weighted by
scenes scored, so every method is compared on the same 70 scenes. Per-domain MAPE and signed
error are scene means, so the weighted mean equals the mean over the 70 scenes (no new CI).

    python scripts/pool_synth_scores.py   # -> bench/sparsecount/submissions/synth_only_pooled.csv
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "bench/sparsecount/submissions/scores.csv"
OUT = ROOT / "bench/sparsecount/submissions/synth_only_pooled.csv"


def main() -> int:
    acc: defaultdict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    with SRC.open() as fh:
        for r in csv.DictReader(fh):
            if not r["domain"].startswith("synth:"):
                continue
            n = int(r["n_scored"])
            a = acc[(r["method"], r["k"])]
            a[0] += n
            a[1] += n * float(r["mape"])
            a[2] += n * float(r["signed_error"])
            a[3] += n * float(r["mae"])
    rows = [
        {"method": m, "k": k, "n_scenes": int(a[0]), "mape": round(a[1] / a[0], 1),
         "signed_error": round(a[2] / a[0], 1), "mae": round(a[3] / a[0], 1)}
        for (m, k), a in sorted(acc.items())
    ]  # fmt: skip
    from countonce.io_atomic import atomic_write_csv

    atomic_write_csv(OUT, rows, fieldnames=list(rows[0]))
    print(f"wrote {OUT.relative_to(ROOT)} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
