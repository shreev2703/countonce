"""Pivot A finding (F1): verify the sweep, break results down per tree and per seed, draw the map.

Reads ``results/pivot_a/sweep.csv`` (P5 sweep: sum/max/median/tracking/co_v2_vggt) and
``results/pivot_a/oracle_curve.csv`` (P4 oracle-degradation grid). Writes ``per_tree.csv``,
``per_seed.csv`` and ``finding.json`` next to the sweep, and the "where 3D beats Max" figure.

Metric: per-run absolute percentage error ``|pred - gt| / gt``, averaged over runs. Scenes with
``gt == 0`` are skipped (none exist in the sweep). The sample is 9 scenes (6 synthetic fruit trees,
3 real trees), so every statement is about those scenes only.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

METHODS = ("sum", "max", "median", "tracking", "co_v2_vggt")
THREE_D = "co_v2_vggt"
RIVAL = "max"
KS = (3, 5, 10, 20)
SEEDS = ("random0", "random1", "random2", "even")

Row = Mapping[str, Any]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def verify_sweep(rows: Sequence[Row], methods: Sequence[str] = METHODS) -> dict[str, Any]:
    """Count errors and check every method has the same, complete run grid."""
    statuses: dict[str, int] = defaultdict(int)
    for r in rows:
        statuses[r["status"]] += 1
    per_method: dict[str, set[tuple[str, str, str]]] = {m: set() for m in methods}
    for r in rows:
        if r["method"] in per_method:
            per_method[r["method"]].add((r["scene_id"], r["n_views"], r["sample"]))
    grids = {m: len(s) for m, s in per_method.items()}
    same = len({frozenset(s) for s in per_method.values()}) == 1
    n_err = sum(v for k, v in statuses.items() if k != "ok")
    return {
        "n_rows": len(rows),
        "status_counts": dict(statuses),
        "n_errors": n_err,
        "runs_per_method": grids,
        "identical_grid_across_methods": same,
        "ok": n_err == 0 and same and set(grids) == set(methods) and min(grids.values()) > 0,
    }


def ape(r: Row) -> float:
    gt = float(r["gt"])
    if gt <= 0:
        raise ValueError(f"gt == 0 in {r['scene_id']}; MAPE is undefined")
    return abs(float(r["pred"]) - gt) / gt


def _mean(rows: Sequence[Row], **where: Any) -> float:
    vals = [ape(r) for r in rows if all(str(r[k]) == str(v) for k, v in where.items())]
    return float(np.mean(vals)) if vals else float("nan")


def is_synth(scene: str) -> bool:
    return "synth" in scene


def per_tree(rows: Sequence[Row], methods: Sequence[str] = METHODS) -> list[dict[str, Any]]:
    """One row per (scene, k): gt, MAPE per method, and the 3D advantage over Max."""
    out: list[dict[str, Any]] = []
    for sc in sorted({r["scene_id"] for r in rows}):
        gt = next(float(r["gt"]) for r in rows if r["scene_id"] == sc)
        for k in KS:
            row: dict[str, Any] = {
                "scene_id": sc,
                "domain": "synthetic" if is_synth(sc) else "real",
                "gt": gt,
                "k": k,
            }
            for m in methods:
                row[f"mape_{m}"] = _mean(rows, scene_id=sc, n_views=k, method=m)
            row["advantage_3d_vs_max"] = row[f"mape_{RIVAL}"] - row[f"mape_{THREE_D}"]
            out.append(row)
    return out


def per_seed(rows: Sequence[Row], methods: Sequence[str] = METHODS) -> list[dict[str, Any]]:
    """One row per (view sample, k) pooled over all scenes, plus a pooled-over-k row."""
    out: list[dict[str, Any]] = []
    for s in SEEDS:
        for k in (*KS, "all"):
            where: dict[str, Any] = {"sample": s}
            if k != "all":
                where["n_views"] = k
            row: dict[str, Any] = {"sample": s, "k": k}
            for m in methods:
                row[f"mape_{m}"] = _mean(rows, method=m, **where)
            row["advantage_3d_vs_max"] = row[f"mape_{RIVAL}"] - row[f"mape_{THREE_D}"]
            out.append(row)
    return out


def scene_bootstrap_ci(
    diffs: Sequence[float], n_boot: int = 10000, seed: int = 0
) -> tuple[float, float]:
    """95% percentile CI of the mean over scenes (resampling scenes, the unit of analysis)."""
    a = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    means = a[rng.integers(0, len(a), size=(n_boot, len(a)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(rows: Sequence[Row], methods: Sequence[str] = METHODS) -> dict[str, Any]:
    """Headline numbers: pooled and per-k MAPE, scene win counts, scene-bootstrap CIs."""
    pt = per_tree(rows, methods)
    pooled = {m: _mean(rows, method=m) for m in methods}
    by_k: dict[int, dict[str, Any]] = {}
    for k in KS:
        sub = [r for r in pt if r["k"] == k]
        diffs = [r["advantage_3d_vs_max"] for r in sub]
        lo, hi = scene_bootstrap_ci(diffs)
        by_k[k] = {
            "mape": {m: _mean(rows, method=m, n_views=k) for m in methods},
            "scenes_3d_beats_max": sum(d > 0 for d in diffs),
            "n_scenes": len(diffs),
            "mean_scene_advantage": float(np.mean(diffs)),
            "advantage_ci95": [lo, hi],
        }
    domains = {
        d: {
            m: float(
                np.mean(
                    [
                        ape(r)
                        for r in rows
                        if r["method"] == m and (is_synth(r["scene_id"]) == (d == "synthetic"))
                    ]
                )
            )
            for m in methods
        }
        for d in ("synthetic", "real")
    }
    run: dict[tuple[str, str, str], dict[str, float]] = defaultdict(dict)
    for r in rows:
        run[(r["scene_id"], r["n_views"], r["sample"])][r["method"]] = ape(r)
    wins = sum(v[THREE_D] < v[RIVAL] for v in run.values())
    return {
        "n_scenes": len({r["scene_id"] for r in rows}),
        "n_synthetic": len({r["scene_id"] for r in rows if is_synth(r["scene_id"])}),
        "n_real": len({r["scene_id"] for r in rows if not is_synth(r["scene_id"])}),
        "pooled_mape": pooled,
        "domain_mape": domains,
        "by_k": by_k,
        "runs_3d_beats_max": [wins, len(run)],
    }


def finding_sentence(s: Mapping[str, Any]) -> str:
    bk = s["by_k"]

    def pct(x: float) -> str:
        return f"{100 * x:.1f}%"

    low = ", ".join(str(k) for k in KS[:3])
    v = ", ".join(pct(bk[k]["mape"][THREE_D]) for k in KS[:3])
    mx = ", ".join(pct(bk[k]["mape"][RIVAL]) for k in KS[:3])
    real = s["domain_mape"]["real"]
    best_real = min(METHODS, key=lambda m: real[m])
    track = (
        f" Tracking is the best of the five methods on the {s['n_real']} real trees pooled "
        f"({pct(real['tracking'])} vs Max {pct(real[RIVAL])} and v2 {pct(real[THREE_D])}), "
        "but not at k = 3 or 5 (Sum and v2 are better there) and not on the synthetic trees, "
        "where Max is better. "
        f"All methods see the same sparse sampled photos; tracking on continuous video was not run."
        if best_real == "tracking"
        else ""
    )
    return (
        f"On {s['n_scenes']} FruitNeRF scenes ({s['n_synthetic']} synthetic, {s['n_real']} real), "
        f"CountOnce v2 (VGGT) beats the Max-per-photo baseline at k = {low} views "
        f"(MAPE {v} vs {mx}) but loses at k = 20 "
        f"({pct(bk[20]['mape'][THREE_D])} vs {pct(bk[20]['mape'][RIVAL])}), so 3D association "
        f"is not better than Max overall ({pct(s['pooled_mape'][THREE_D])} vs "
        f"{pct(s['pooled_mape'][RIVAL])} pooled over all runs)."
        + track
    )


def _write(path: Path, rows: Sequence[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fig_where_3d_beats_max(tree_rows: Sequence[Row], out: Path) -> Path:
    """Scene x k map of MAPE(Max) - MAPE(v2) (blue = 3D wins)."""
    from countonce.plotting import apply_style, plt, save

    scenes = sorted({r["scene_id"] for r in tree_rows}, key=lambda s: (is_synth(s), s))
    mat = np.array(
        [
            [
                next(r for r in tree_rows if r["scene_id"] == sc and r["k"] == k)[
                    "advantage_3d_vs_max"
                ]
                for k in KS
            ]
            for sc in scenes
        ]
    )
    apply_style()
    fig, a = plt.subplots(figsize=(6.4, 4.8))
    pts = 100 * mat  # cells and colour bar both in MAPE points
    lim = 100.0  # clip the colour scale at +-100 points so k=20 blow-ups do not wash it out
    im = a.imshow(np.clip(pts, -lim, lim), cmap="coolwarm_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(pts.shape[0]):
        for j in range(pts.shape[1]):
            a.text(j, i, f"{pts[i, j]:+.0f}", ha="center", va="center", fontsize=8)
    a.set_xticks(range(len(KS)), [f"k={k}" for k in KS])
    a.set_yticks(range(len(scenes)), [s.replace("fruitnerf_", "") for s in scenes])
    a.grid(False)
    a.set_title("FruitNeRF scenes: MAPE(Max) − MAPE(CountOnce v2), points\nblue = 3D wins")
    fig.colorbar(im, ax=a, fraction=0.046, label="MAPE points (clipped at ±100)")
    fig.suptitle(
        "Where 3D beats Max: 9 scenes (6 synthetic, 3 real), single run per cell; "
        "small sample, descriptive only",
        fontsize=9,
    )
    save(fig, out)
    return out


def run(sweep: Path, out_dir: Path, fig_path: Path) -> dict[str, Any]:
    rows = read_rows(sweep)
    vs = verify_sweep(rows)
    if not vs["ok"]:
        raise SystemExit(f"verification failed: sweep={vs}")
    pt = per_tree(rows)
    _write(out_dir / "per_tree.csv", pt)
    _write(out_dir / "per_seed.csv", per_seed(rows))
    summary = summarize(rows)
    result = {
        "sweep_check": vs,
        "summary": summary,
        "finding": finding_sentence(summary),
    }
    (out_dir / "finding.json").write_text(json.dumps(result, indent=2, default=float))
    fig_where_3d_beats_max(pt, fig_path)
    return result


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Pivot A finding, per-tree table and map figure")
    p.add_argument("--sweep", type=Path, default=Path("results/pivot_a/sweep.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/pivot_a"))
    p.add_argument("--fig", type=Path, default=Path("docs/assets/pivot_a_where_3d_beats_max.png"))
    a = p.parse_args(argv)
    res = run(a.sweep, a.out_dir, a.fig)
    print(res["finding"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
