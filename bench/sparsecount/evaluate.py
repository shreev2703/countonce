"""Score a SparseCount submission.

    python -m bench.sparsecount.evaluate submission.json [--split test] [--out scores.json]

A submission must cover every scene of the chosen split (``--allow-partial`` scores the covered
scenes only and reports coverage). Scene ids from other splits are ignored; ids not in the
benchmark at all are an error. Exit code 2 on an invalid submission.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from bench.sparsecount import loaders, submission
from bench.sparsecount import metrics as scm

SCHEMA = "sparsecount-scores/1"


def evaluate(
    sub: submission.Submission,
    registry: list[loaders.SceneGT],
    split: str = "test",
    allow_partial: bool = False,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    if split not in loaders.SPLITS:
        raise submission.SubmissionError(
            f"unknown split {split!r}; choose from {list(loaders.SPLITS)}"
        )
    by_id = {s.scene_id: s for s in registry}
    unknown = sorted(set(sub.predictions) - set(by_id))
    if unknown:
        raise submission.SubmissionError(
            f"{len(unknown)} scene id(s) not in the benchmark, e.g. {unknown[:5]}"
        )
    scenes = [s for s in registry if s.split == split]
    if not scenes:
        raise submission.SubmissionError(f"no scenes in split {split!r}")
    missing = [s.scene_id for s in scenes if s.scene_id not in sub.predictions]
    if missing and not allow_partial:
        raise submission.SubmissionError(
            f"submission lacks {len(missing)} of {len(scenes)} {split} scenes, e.g. {missing[:5]} "
            "(use --allow-partial to score the covered scenes)"
        )
    scored = [s for s in scenes if s.scene_id in sub.predictions]
    if not scored:
        raise submission.SubmissionError(f"submission has no predictions for split {split!r}")
    pred = [sub.predictions[s.scene_id].count for s in scored]
    gt = [s.gt for s in scored]
    return {
        "schema": SCHEMA,
        "method": sub.method,
        "split": split,
        "n_scenes_expected": len(scenes),
        "n_scenes_scored": len(scored),
        "ignored_other_split": sum(1 for k in sub.predictions if by_id[k].split != split),
        "overall": scm.summarize(pred, gt, n_boot, seed),
        "per_domain": scm.per_domain([s.domain for s in scored], pred, gt, n_boot, seed),
    }


def format_table(res: dict[str, Any]) -> str:
    def row(name: str, m: dict[str, Any]) -> str:
        mape = "n/a" if m["mape"] is None else f"{m['mape']:.1f}"
        ci = m["mape_ci"]
        ci_s = "" if ci is None else f" [{ci['low']:.1f}, {ci['high']:.1f}]"
        return (
            f"{name:<28}{m['n']:>4}  {mape + ci_s:<20}{m['signed_error']:>+10.2f}{m['mae']:>9.2f}"
        )

    head = (
        f"{res['method']} on split={res['split']}: scored {res['n_scenes_scored']}/"
        f"{res['n_scenes_expected']} scenes\n"
        f"{'domain':<28}{'n':>4}  {'MAPE % [95% CI]':<20}{'signed':>10}{'MAE':>9}"
    )
    lines = [head, row("ALL", res["overall"])]
    lines += [row(d, m) for d, m in res["per_domain"].items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.sparsecount.evaluate", description=__doc__)
    ap.add_argument("submission", type=Path)
    ap.add_argument("--split", default="test", choices=list(loaders.SPLITS))
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--registry", type=Path, help="explicit scene,domain,split,gt CSV (fixtures)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, help="also write the scores as JSON")
    a = ap.parse_args(argv)
    try:
        sub = submission.load(a.submission)
        res = evaluate(sub, loaders.load_registry(a.registry), a.split, a.allow_partial, a.n_boot)
    except (submission.SubmissionError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(format_table(res))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
