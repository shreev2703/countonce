"""CPU-only reproduction checks (A16): rebuild committed tables/figures from committed inputs.

    python scripts/reproduce_check.py [--figures strict|warn] pivot-a|k20|sparsecount|fruitnerf|all

Each check regenerates into a temporary directory (the committed files are never touched) and
compares byte for byte with the committed copy. Exit 0 = identical, 1 = mismatch, 2 = inputs absent.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# PNG bytes depend on the matplotlib build; CI passes --figures warn, local runs are strict.
FIGURES = "strict"


def _compare(pairs: list[tuple[Path, Path]]) -> int:
    bad = 0
    for new, committed in pairs:
        if not new.exists():
            print(f"  MISSING   {new.name} was not produced")
            bad += 1
        elif new.read_bytes() != committed.read_bytes():
            if new.suffix == ".png" and FIGURES == "warn":
                print(f"  png bytes differ (renderer version), kept: {committed.relative_to(ROOT)}")
                continue
            print(f"  DIFFERENT {committed.relative_to(ROOT)}")
            bad += 1
        else:
            print(f"  identical {committed.relative_to(ROOT)}")
    return bad


def _run(*cmd: str) -> None:
    subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)


def _need(*paths: str) -> bool:
    missing = [p for p in paths if not (ROOT / p).exists()]
    for p in missing:
        print(f"  committed input missing: {p}", file=sys.stderr)
    return not missing


def pivot_a() -> int:
    if not _need("results/pivot_a/sweep.csv", "results/pivot_a_v4/sweep.csv"):
        return 2
    bad = 0
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        for name, module, tables, fig in (
            (
                "pivot_a",
                "bench.pivot_a_report",
                ("per_tree.csv", "per_seed.csv", "finding.json"),
                "pivot_a_where_3d_beats_max.png",
            ),
            (
                "pivot_a_v4",
                "bench.pivot_a_v4_report",
                ("per_tree.csv", "per_seed.csv", "before_after.csv", "cost.csv", "finding.json"),
                "pivot_a_v4_where_3d_beats_max.png",
            ),
        ):
            out = t / name
            out.mkdir()
            print(f"{module}:")
            _run(
                "-m",
                module,
                "--sweep",
                f"results/{name}/sweep.csv",
                "--out-dir",
                str(out),
                "--fig",
                str(out / fig),
            )
            pairs = [(out / f, ROOT / "results" / name / f) for f in tables]
            pairs.append((out / fig, ROOT / "docs/assets" / fig))
            bad += _compare(pairs)
    return 1 if bad else 0


def k20() -> int:
    d = "results/k20_diagnosis"
    if not _need(f"{d}/runs.csv", f"{d}/residual_hist.csv"):
        return 2
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        for f in ("runs.csv", "residual_hist.csv"):
            shutil.copy(ROOT / d / f, t / f)
        print("bench.k20_report:")
        _run("-m", "bench.k20_report", str(t))
        return (
            1
            if _compare([(t / f, ROOT / d / f) for f in ("summary.csv", "k20_diagnosis.png")])
            else 0
        )


def sparsecount() -> int:
    if not (ROOT / "bench/sparsecount/evaluate.py").exists():
        print("SKIP: bench/sparsecount (D4) has not landed; nothing to evaluate")
        return 0
    sub_dir = ROOT / "bench/sparsecount/submissions"
    scores = sub_dir / "scores.csv"
    if not _need("bench/sparsecount/submissions/scores.csv"):
        return 2
    committed = {
        (r["method"], r["domain"]): r
        for r in csv.DictReader(scores.open(newline=""))
        if r["domain"] == "ALL"
    }
    bad = 0
    with tempfile.TemporaryDirectory() as td:
        for sub in sorted(sub_dir.glob("*.json")):
            out = Path(td) / f"{sub.stem}.json"
            print(f"bench.sparsecount.evaluate {sub.name}:")
            subprocess.run(
                [
                    sys.executable, "-m", "bench.sparsecount.evaluate", str(sub),
                    "--allow-partial", "--out", str(out),
                ],
                cwd=ROOT, check=True, stdout=subprocess.DEVNULL,
            )  # fmt: skip
            got = json.loads(out.read_text())["overall"]
            want = committed.get((sub.stem, "ALL"))
            if want is None:
                print(f"  MISSING   no ALL row for {sub.stem} in scores.csv")
                bad += 1
            elif abs(got["mape"] - float(want["mape"])) > 1e-9 or got["n"] != int(want["n_scored"]):
                print(f"  DIFFERENT {sub.stem}: mape {got['mape']} vs committed {want['mape']}")
                bad += 1
            else:
                print(f"  identical {sub.stem}: MAPE {got['mape']:.2f} on {got['n']} scenes")
    return 1 if bad else 0


def fruitnerf() -> int:
    """FruitNeRF zero-shot results are the real-tree part of Pivot A; rebuild those outputs."""
    print("FruitNeRF (6 synthetic + 3 real trees) is reproduced through Pivot A:")
    return pivot_a()


CHECKS = {"pivot-a": pivot_a, "k20": k20, "sparsecount": sparsecount, "fruitnerf": fruitnerf}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("target", choices=[*CHECKS, "all"])
    ap.add_argument("--figures", choices=["strict", "warn"], default="strict")
    a = ap.parse_args()
    global FIGURES
    FIGURES = a.figures
    names = [n for n in CHECKS if n != "fruitnerf"] if a.target == "all" else [a.target]
    rc = 0
    for n in names:
        rc = max(rc, CHECKS[n]())
    print("OK" if rc == 0 else f"FAILED (exit {rc})")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
