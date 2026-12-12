"""Summarise ``results/a12_vlm/predictions.csv`` into ``results/a12_vlm/REPORT.md``."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parents[2] / "results" / "a12_vlm"


def summarise(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        groups.setdefault(r["domain"], []).append(r)
    groups["ALL"] = list(rows)
    out = []
    for dom, rs in sorted(groups.items(), key=lambda kv: (kv[0] != "ALL", kv[0])):
        ok = [r for r in rs if r["status"] == "ok"]
        err = [abs(float(r["pred"]) - float(r["gt"])) / float(r["gt"]) for r in ok]
        signed = [(float(r["pred"]) - float(r["gt"])) / float(r["gt"]) for r in ok]
        out.append({
            "domain": dom, "n": len(rs), "answered": len(ok),
            "refused": sum(r["status"] == "refused" for r in rs),
            "failed": sum(r["status"] in {"error", "unparsed", "quota_exhausted"} for r in rs),
            "ranges": sum(bool(r["range_low"]) for r in ok),
            "mape": 100 * float(np.mean(err)) if err else None,
            "bias": 100 * float(np.mean(signed)) if signed else None,
        })  # fmt: skip
    return out


def _f(v: object) -> str:
    return "n/a" if v is None else f"{v:.1f}"


def render(rows: list[dict[str, str]]) -> str:
    model = sorted({r["model"] for r in rows})
    dates = sorted({r["date"] for r in rows})
    k = sorted({r["k_used"] for r in rows}, key=int)
    lines = [
        "# A12: free-tier VLM baseline",
        "",
        f"Model: `{', '.join(model)}` (Gemini API free tier). Run date: {', '.join(dates)}. "
        f"Photos per scene: {', '.join(k)} (evenly spaced, the same frames every method sees; "
        "SparseCount-Synth scenes only have 6 views at 96x96). Prompt: "
        "`bench/vlm/prompts/count_unique.v1.txt`, one call per scene, no retries on content. "
        "Reproduce: `python -m bench.vlm.a12` then `python -m bench.vlm.a12_report`.",
        "",
        "| Domain | Scenes | Answered | Refused | Failed | Stated a range | MAPE % "
        "| Signed error % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summarise(rows):
        lines.append(
            f"| {s['domain']} | {s['n']} | {s['answered']} | {s['refused']} | {s['failed']} | "
            f"{s['ranges']} | {_f(s['mape'])} | {_f(s['bias'])} |"
        )
    lines += [
        "",
        "MAPE is the mean of |pred - gt| / gt over answered scenes only; signed error is "
        "(pred - gt) / gt, negative = undercount. Refusals and failures are not scored as zero. "
        "A stated range (e.g. `40-50`) is recorded in `range_low`/`range_high`; the scored "
        "prediction is the `ANSWER:` integer (range detection is a regex "
        "over the last 300 characters of the reply, so it is "
        "approximate). Per-scene rows are in `predictions.csv`. Only one "
        "model was run (free tiers only, no paid keys used), so this is a single-VLM floor, not "
        "a frontier comparison.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    with open(DIR / "predictions.csv", newline="") as fh:
        latest = {r["scene_id"]: r for r in csv.DictReader(fh)}  # a rerun supersedes an error
    rows = list(latest.values())
    (DIR / "REPORT.md").write_text(render(rows))
    print(render(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
