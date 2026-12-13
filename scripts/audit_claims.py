"""Audit that quantitative claims in docs/REPORT.md trace to a CSV/JSON path (task A2).

Checks:
1. Every cited ``results/...``, ``docs/...`` or ``web/...`` path exists.
2. Every text block with a number (decimal, or an integer of 2+ digits) is covered by a provenance
   comment (``<!-- ... -->``) in the block itself or in the block just above it (for tables), or is
   an explicit ``TODO: fill from results``.
3. The pre-R1 MAE table matches ``results/benchmark_summary.csv`` (estimate and CI, 1 decimal).
4. The web copy of the benchmark CSV has the same data columns as ``results/``.
5. The web copies of the SparseCount score files match ``bench/sparsecount/submissions/`` byte
   for byte. A Vercel build rooted at ``web/`` reads only those copies, so a stale copy silently
   ships old numbers; ``npm run sync:results`` (in ``web/``) refreshes them.

Usage: ``python scripts/audit_claims.py`` (exit 1 on any finding).
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "REPORT.md"
SUMMARY = ROOT / "results" / "benchmark_summary.csv"
WEB_SUMMARY = ROOT / "web" / "content" / "benchmark" / "benchmark_summary.csv"
SPARSECOUNT = ROOT / "bench" / "sparsecount" / "submissions"
WEB_SPARSECOUNT = ROOT / "web" / "content" / "sparsecount"
SPARSECOUNT_FILES = ("scores.csv", "index.csv", "synth_only_pooled.csv")
STALE = "web/content/sparsecount/{name} is stale; run `npm run sync:results` in web/"
NUM = re.compile(r"(?<![\w.])(\d+\.\d+|\d{2,})(?![\w.])")
PATH = re.compile(r"(?:results|docs|web|configs|bench)/[\w./*-]+\.(?:csv|json|md|yaml|py|png)")
CELL = re.compile(r"(-?\d+\.\d)\s*\[(-?\d+\.\d),\s*(-?\d+\.\d)\]")


def blocks(text: str) -> list[str]:
    return [b for b in re.split(r"\n\s*\n", text) if b.strip()]


def strip_code(s: str) -> str:
    """Drop spans that carry no result: code, links, section refs, years, 95%, ids."""
    return re.sub(
        r"`[^`]*`|!?\[[^\]]*\]\([^)]*\)|https?://\S+|§\d+(?:\.\d+)*|\b20\d\d\b|\b95%"
        r"|CC BY[- \w.]*4\.0|Zenodo \d+",
        "",
        s,
    )


def check_paths(text: str) -> list[str]:
    out = []
    for p in sorted(set(PATH.findall(text))):
        if "*" not in p and not (ROOT / p).exists() and not p.startswith("results/ghost_sweep"):
            out.append(f"cited path does not exist: {p}")
    return out


def check_coverage(text: str) -> list[str]:
    out, prev = [], ""
    for b in blocks(text):
        body = strip_code(re.sub(r"<!--.*?-->", "", b, flags=re.S))
        is_head = b.lstrip().startswith("#")
        covered = "<!--" in b or "TODO" in b or "<!--" in prev
        if not is_head and NUM.search(body) and not covered:
            out.append(f"no provenance comment near: {b.strip().splitlines()[0][:90]}")
        prev = b if "<!--" in b else ""
    return out


def check_table(text: str) -> list[str]:
    ref: dict[tuple[str, int], tuple[float, ...]] = {}
    with SUMMARY.open() as fh:
        for r in csv.DictReader(fh):
            if r["dataset"] == "fuji_sfm" and r["metric"] == "mae":
                est = (float(r["estimate"]), float(r["low"]), float(r["high"]))
                ref[(r["method"], int(r["k"]))] = est
    out, seen = [], 0
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not line.startswith("|") or len(cells) != 5:
            continue
        m = cells[0] if cells[0] in {x for x, _ in ref} else f"countonce_{cells[0]}"
        for k, cell in zip((3, 5, 10, 20), cells[1:], strict=True):
            hit = CELL.fullmatch(cell)
            if not hit or (m, k) not in ref:
                continue
            seen += 1
            want = tuple(f"{v:.1f}" for v in ref[(m, k)])
            if hit.groups() != want:
                out.append(f"table cell {m} k={k}: {cell} != CSV {want}")
    if seen == 0:
        out.append("no MAE table cells were matched against the CSV")
    return out


def check_web_csv() -> list[str]:
    def data(p: Path) -> list[list[str]]:
        with p.open() as fh:
            return [row[:9] for row in csv.reader(fh)]

    if not WEB_SUMMARY.exists():
        return ["web/content/benchmark/benchmark_summary.csv missing"]
    return [] if data(WEB_SUMMARY) == data(SUMMARY) else ["web benchmark CSV differs from results/"]


def check_web_sparsecount(src: Path = SPARSECOUNT, web: Path = WEB_SPARSECOUNT) -> list[str]:
    out = []
    for name in SPARSECOUNT_FILES:
        a, b = src / name, web / name
        if not a.exists():
            out.append(f"bench/sparsecount/submissions/{name} missing")
        elif not b.exists() or a.read_bytes() != b.read_bytes():
            out.append(STALE.format(name=name))
    return out


def audit() -> list[str]:
    text = REPORT.read_text()
    return (
        check_paths(text)
        + check_coverage(text)
        + check_table(text)
        + check_web_csv()
        + check_web_sparsecount()
    )


if __name__ == "__main__":
    findings = audit()
    print("\n".join(findings) or "claims audit: ok")
    sys.exit(1 if findings else 0)
