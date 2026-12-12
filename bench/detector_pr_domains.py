"""Per-domain detector precision / recall table from the per-frame CSVs that already exist.

    PYTHONPATH=. .venv/bin/python -m bench.detector_pr_domains

Reads ``results/detector_pr_fuji_train.csv`` (``bench.detector_pr``: real Fuji-SfM trees,
GDINO-tiny, visible GT) and ``results/detector_limited/frames_main.csv``
(``bench.detector_limited rule``: the synthetic FruitNeRF scenes, GDINO-tiny, score 0.3, mask
components) and writes one row per
(domain, scene, detector setting) to ``results/detector_pr_domains.csv``. Precision and recall are
pooled over frames (sum tp / sum detections, sum tp / sum visible GT), not averaged per frame.

The two sources use different ground-truth rules (apple-centre matching within 24 px versus
mask components) and different prompts, so rows are comparable within a domain only.
With ``--pilot`` the SparseCount-Synth pilot rows
(``bench.detector_pr_pilot``, prompt/exemplar/both) are appended.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

FUJI = Path("results/detector_pr_fuji_train.csv")
SYN = Path("results/detector_limited/frames_main.csv")
OUT = Path("results/detector_pr_domains.csv")
FIELDS = ("domain", "scene", "detector", "prompt", "threshold", "tiling", "n_frames", "n_det",
          "n_gt", "tp", "precision", "recall", "f1", "gt_basis", "split")  # fmt: skip


def _row(key: tuple[str, ...], agg: dict[str, float], basis: str) -> dict[str, object]:
    domain, scene, det, prompt, thr, tiling = key
    p = agg["tp"] / agg["n_det"] if agg["n_det"] else 0.0
    r = agg["tp"] / agg["n_gt"] if agg["n_gt"] else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {
        "domain": domain, "scene": scene, "detector": det, "prompt": prompt, "threshold": thr,
        "tiling": tiling, "n_frames": int(agg["n"]), "n_det": int(agg["n_det"]),
        "n_gt": int(agg["n_gt"]), "tp": int(agg["tp"]), "precision": round(p, 4),
        "recall": round(r, 4), "f1": round(f1, 4), "gt_basis": basis, "split": "",
    }  # fmt: skip


def _pool(path: Path, keyf, ncol: str, gtcol: str) -> dict[tuple[str, ...], dict[str, float]]:  # type: ignore[no-untyped-def]
    out: dict[tuple[str, ...], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            a = out[keyf(r)]
            a["n"] += 1
            a["n_det"] += int(r[ncol])
            a["n_gt"] += int(r[gtcol])
            a["tp"] += int(r["tp"])
    return out


def build() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if FUJI.exists():
        pooled = _pool(
            FUJI,
            lambda r: ("real: apple tree (Fuji-SfM)", r["tree"], r["detector"], r["prompt"],
                       r["threshold"], r["tiling"]),
            "n_det", "n_gt",
        )  # fmt: skip
        rows += [_row(k, v, "visible GT apples, 24 px match") for k, v in sorted(pooled.items())]
    if SYN.exists():
        pooled = _pool(
            SYN,
            lambda r: ("synthetic fruit (FruitNeRF)", r["scene"], "gdino-tiny", r["prompt"], "0.3",
                       "off" if r["tile"] == "0" else r["tile"]),
            "n_det", "n_true",
        )  # fmt: skip
        rows += [_row(k, v, "mask components (lower bound)") for k, v in sorted(pooled.items())]
    return rows


def main() -> None:
    import sys

    rows = build()
    if "--pilot" in sys.argv:
        from bench.detector_pr_pilot import pilot_rows

        rows += pilot_rows()
    if not rows:
        raise SystemExit(
            "no per-frame detector CSVs found; run bench.detector_pr / detector_limited"
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
