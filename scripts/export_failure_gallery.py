# ruff: noqa: E501
"""Export a labelled failure gallery from the k=10 Fuji failure breakdown (task A7).

Reads ``results/failure_sources_fuji_rows.csv`` (M6 harness, k=10, 8 test trees x 2 sides) and writes
``results/failure_gallery.csv`` plus ``docs/FAILURE_GALLERY.md``. Records are text only: scene id,
input hash and error counts. No Fuji image, crop or derived GT geometry is emitted (PLAN 0.1 rule 4,
CC BY-NC-SA).

Labels, from the per-window error counts (first match wins):
  bad_geometry   wrong merges > 0, or 2+ detections that could not be lifted to 3D
  missed         missed GT apples are the largest error term
  duplicate      duplicates are the largest error term
  false_positive false positives are the largest error term

Selection is deterministic: per label, the windows with the largest label-defining count, v2 rows
preferred, at most one record per (window, condition), quota below.

Usage: ``python scripts/export_failure_gallery.py``.
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "failure_sources_fuji_rows.csv"
OUT_CSV = ROOT / "results" / "failure_gallery.csv"
OUT_MD = ROOT / "docs" / "FAILURE_GALLERY.md"
QUOTA = {"bad_geometry": 2, "missed": 3, "duplicate": 3, "false_positive": 2}
LABELS = tuple(QUOTA)
FIELDS = [
    "case_id", "label", "scene", "condition", "method", "input_hash", "pred", "gt",
    "signed_err", "missed", "duplicates", "false_positives", "wrong_merges", "n_lift_failed",
]  # fmt: skip
CONDITION_TEXT = {
    "full": "real detector + estimated geometry",
    "oracle_det__est_geom": "oracle detections + estimated geometry",
}


def classify(row: dict[str, str]) -> tuple[str, float] | None:
    """Return (label, strength) or None when the window has no error to show."""
    miss, dup, fp = float(row["missed"]), float(row["duplicates"]), float(row["false_positives"])
    wm, lf = float(row["wrong_merges"]), float(row["n_lift_failed"])
    if wm > 0 or lf >= 2:
        return "bad_geometry", wm * 100 + lf
    top = max(miss, dup, fp)
    if top <= 0:
        return None
    if miss == top:
        return "missed", miss
    return ("duplicate", dup) if dup == top else ("false_positive", fp)


def select(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    cands: dict[str, list[tuple[float, int, str, dict[str, str]]]] = {k: [] for k in LABELS}
    for r in rows:
        c = classify(r)
        if c:
            label, strength = c
            # v2 first, then v1; scene name makes the order total.
            cands[label].append((-strength, r["method"] != "v2", r["scene"] + r["condition"], r))
    out: list[dict[str, str]] = []
    used: set[tuple[str, str]] = set()
    for label in LABELS:
        for *_, r in sorted(cands[label], key=lambda t: t[:3]):
            key = (r["scene"], r["condition"])
            if key in used or sum(o["label"] == label for o in out) >= QUOTA[label]:
                continue
            used.add(key)
            out.append({**r, "label": label})
    for i, r in enumerate(out, 1):
        r["case_id"] = f"FG{i:02d}"
    return out


def describe(r: dict[str, str]) -> str:
    pred, gt = int(float(r["pred"])), int(float(r["gt"]))
    base = f"Predicted {pred} apples against {gt} ground-truth apples in the window."
    return {
        "bad_geometry": (
            f"{base} {int(float(r['wrong_merges']))} wrong merge(s) and "
            f"{int(float(r['n_lift_failed']))} detection(s) that could not be lifted to 3D."
        ),
        "missed": f"{base} {int(float(r['missed']))} ground-truth apples matched no detection.",
        "duplicate": f"{base} {int(float(r['duplicates']))} extra clusters for apples already counted.",
        "false_positive": (
            f"{base} {int(float(r['false_positives']))} detections matched no visible GT apple "
            "(an upper bound: some are real apples outside the GT)."
        ),
    }[r["label"]]


def render(cases: list[dict[str, str]]) -> str:
    lines = [
        "# Labelled failure gallery",
        "",
        "Real failure records from the k=10 Fuji-SfM failure breakdown of the M6 harness "
        "(8 test trees, east and west side, 16 windows). Source: `results/failure_sources_fuji_rows.csv`; "
        "export: `scripts/export_failure_gallery.py`; machine-readable copy: `results/failure_gallery.csv`.",
        "",
        "**Provenance caveat.** The task spec asks for the R5 k=10 breakdown. R5 is `[!]` (see "
        "`docs/GATES.md`), so this gallery uses the pre-R1 M6 breakdown (protocol `fuji_core_v2`, "
        "v1/v2 tuned on 6 training windows). Regenerate with the same script once R5 writes its own "
        "rows file. Predictions are not ROI-filtered, so counts differ from the benchmark table.",
        "",
        "**No images.** Fuji-SfM is CC BY-NC-SA, so no Fuji photo, crop or derived GT is shown "
        "(PLAN section 0.1 rule 4). Each record is text only: window id, input hash, counts. The hash "
        "identifies the exact detections/poses fed to association, so a case can be reproduced locally "
        "from the licensed download.",
        "",
        "Labels: `missed` (largest error term is unmatched GT), `duplicate` (extra clusters for one "
        "apple), `false_positive` (detections matching no GT apple), `bad_geometry` (wrong merges or "
        "detections that failed to lift to 3D; takes priority). The label is the dominant error term of "
        "the window, not a hand audit of individual boxes.",
        "",
        "| Case | Label | Window | Condition | Method | Pred | GT | Missed | Dup. | FP | Wrong merges "
        "| Lift failed | Input hash |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in cases:
        lines.append(
            f"| {r['case_id']} | {r['label']} | {r['scene']} | {CONDITION_TEXT[r['condition']]} "
            f"| {r['method']} | {int(float(r['pred']))} | {int(float(r['gt']))} "
            f"| {int(float(r['missed']))} | {int(float(r['duplicates']))} "
            f"| {int(float(r['false_positives']))} | {int(float(r['wrong_merges']))} "
            f"| {int(float(r['n_lift_failed']))} | `{r['input_hash']}` |"
        )
    lines += ["", "<!-- results/failure_sources_fuji_rows.csv, results/failure_gallery.csv -->", ""]
    lines += ["## Records", ""]
    for r in cases:
        lines += [f"- **{r['case_id']} `{r['label']}`**, {r['scene']}: {describe(r)}"]
    lines += [
        "",
        "<!-- results/failure_gallery.csv -->",
        "",
        "Reading: with the real detector the dominant records are false positives and misses; "
        "with oracle detections they are duplicates left by association under estimated geometry. "
        "Windows with GT 0 (for example `Tree01/west`) have no ground-truth apples inside the ROI, so "
        "every detection there counts as a false positive: that is a protocol artifact as much as a "
        "detector failure. A window can also have a near-correct total (for example FG04) while "
        "most apples are missed and an equal number of false positives fill the gap, so the count "
        "alone hides the failure.",
        "",
        "Related: `docs/REPORT.md`, `docs/RESULTS_FUJI_ANALYSIS.md`",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    with SRC.open() as f:
        rows = list(csv.DictReader(f))
    cases = select(rows)
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(cases)
    OUT_MD.write_text(render(cases))
    print(f"wrote {len(cases)} cases")


if __name__ == "__main__":
    main()
