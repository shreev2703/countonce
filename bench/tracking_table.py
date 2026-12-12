"""SC5: signed-error table (method x k) for Pivot A, real and synthetic separately.

Reads results/pivot_a/sweep.csv. Signed error = (pred - gt) / gt, averaged over the
4 view samples per scene and k, then over scenes (scene is the unit). Negative = undercount.
MAPE is the same average of |pred - gt| / gt.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

METHODS = ["sum", "max", "median", "tracking", "co_v2_vggt"]
LABELS = {
    "sum": "Sum",
    "max": "Max",
    "median": "Median",
    "tracking": "Tracking",
    "co_v2_vggt": "CountOnce v2",
}
KS = ["3", "5", "10", "20", "all"]
RULE_CSV = Path("results/detector_limited/recall_rule.csv")  # SC6: SC7 rule, bench.detector_limited
GROUPS = ["adequate", "limited"]


def detector_groups(path: Path = RULE_CSV) -> dict[str, str]:
    """scene -> "limited" | "adequate" from the pre-registered SC7 rule (Max recall < 20%)."""
    with path.open() as f:
        return {r["scene"]: "limited" if r["detector_limited"] == "True" else "adequate"
                for r in csv.DictReader(f)}  # fmt: skip


def build(sweep_csv: Path) -> list[dict[str, Any]]:
    per_run: dict[tuple[str, ...], list[float]] = defaultdict(list)
    groups = detector_groups()
    with sweep_csv.open() as f:
        for r in csv.DictReader(f):
            if r["status"] != "ok" or r["method"] not in METHODS:
                continue
            gt, pred = float(r["gt"]), float(r["pred"])
            dom = "real" if "real" in r["scene_id"] else "synthetic"
            per_run[(dom, r["scene_id"], r["method"], r["n_views"])].append((pred - gt) / gt)
    scene: dict[tuple[str, ...], tuple[float, float]] = {}
    for key, v in per_run.items():
        scene[key] = (sum(v) / len(v), sum(abs(x) for x in v) / len(v))
    agg: dict[tuple[str, ...], list[tuple[float, float]]] = defaultdict(list)
    for (dom, sc, m, k), val in scene.items():
        for d in (dom, groups[sc]):  # domain rows, plus the detector-limited group split
            agg[(d, m, k)].append(val)
            agg[(d, m, "all")].append(val)
    rows = []
    for (dom, m, k), vals in sorted(agg.items()):
        rows.append(
            {
                "domain": dom,
                "method": m,
                "k": k,
                "n_scenes": len({s for (d, s, mm, kk) in scene if dom in (d, groups[s])}),
                "signed": sum(v[0] for v in vals) / len(vals),
                "mape": sum(v[1] for v in vals) / len(vals),
            }
        )
    return rows


def markdown(rows: list[dict[str, Any]]) -> str:
    out = []
    for dom in ["real", "synthetic", *GROUPS]:
        sub = {(r["method"], r["k"]): r for r in rows if r["domain"] == dom}
        n = next(r["n_scenes"] for r in rows if r["domain"] == dom)
        name = {"limited": "Detector-limited group", "adequate": "Detector-adequate group"}.get(
            dom, dom.capitalize()
        )
        out.append(
            f"**{name} ({n} scenes)**: signed error / MAPE, in percent; "
            "lowest MAPE per column in bold.\n"
        )
        out.append(
            "| method | " + " | ".join(f"k={k}" if k != "all" else "pooled" for k in KS) + " |"
        )
        out.append("|---|" + "---|" * len(KS))
        best = {k: min(METHODS, key=lambda m: sub[(m, k)]["mape"]) for k in KS}
        for m in METHODS:
            cells = []
            for k in KS:
                r = sub[(m, k)]
                c = f"{r['signed'] * 100:+.1f} / {r['mape'] * 100:.1f}"
                cells.append(f"**{c}**" if best[k] == m else c)
            out.append(f"| {LABELS[m]} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def main() -> None:
    rows = build(Path("results/pivot_a/sweep.csv"))
    out = Path("results/pivot_a")
    with (out / "tracking_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "tracking_table.md").write_text(markdown(rows))
    Path("web/content/pivot_a/tracking_table.json").write_text(
        json.dumps({"labels": LABELS, "rows": rows}, indent=1)
    )
    print(markdown(rows))


if __name__ == "__main__":
    main()
