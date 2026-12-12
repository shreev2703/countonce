"""A2: Pivot A finding with v4 next to v2, Sum, Max, Median and Tracking (protocol ``pivot_a_v4``).

Reads ``results/pivot_a_v4/sweep.csv`` (``bench.pivot_a_v4 merge``) and writes, next to it,
``per_tree.csv``, ``per_seed.csv``, ``before_after.csv`` (v2 vs v4 per k), ``cost.csv`` and
``finding.json``, plus the scene x k heatmap. The analysis plan is the unchanged SC7 plan
(docs/REPORT.md): scene is the unit, MAPE primary, signed error and MAE alongside, bootstrap CI of
the per-scene difference (10,000 resamples, fixed seed) and a two-sided Wilcoxon signed-rank test.
The headline sentence is built from the numbers and states whatever they show.

    .venv/bin/python -m bench.pivot_a_v4_report
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bench.pivot_a_report import (
    KS,
    METHODS,
    is_synth,
    per_seed,
    per_tree,
    read_rows,
    scene_bootstrap_ci,
    verify_sweep,
)

V2 = "co_v2_vggt"
V4 = "co_v4_vggt"
ALL = (*METHODS, V4)
BASELINES = ("sum", "max", "median", "tracking")
Row = Mapping[str, Any]


def scene_mean(rows: Sequence[Row], method: str, k: int, fn: Any) -> dict[str, float]:
    """Per-scene mean of ``fn(row)`` over the view samples (scene is the unit of analysis)."""
    acc: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r["method"] == method and int(r["n_views"]) == k:
            acc[r["scene_id"]].append(fn(r))
    return {s: float(np.mean(v)) for s, v in acc.items()}


def _ape(r: Row) -> float:
    return abs(float(r["pred"]) - float(r["gt"])) / float(r["gt"])


def _signed(r: Row) -> float:
    return (float(r["pred"]) - float(r["gt"])) / float(r["gt"])


def _abs_err(r: Row) -> float:
    return abs(float(r["pred"]) - float(r["gt"]))


def wilcoxon_p(diffs: Sequence[float]) -> float:
    from scipy.stats import wilcoxon

    d = np.asarray(diffs, float)
    if not np.any(d != 0):
        return 1.0
    return float(wilcoxon(d, alternative="two-sided").pvalue)


def compare(rows: Sequence[Row], a: str, b: str, k: int) -> dict[str, Any]:
    """Per-scene MAPE(b) - MAPE(a) at k: positive means ``a`` is better."""
    ma, mb = scene_mean(rows, a, k, _ape), scene_mean(rows, b, k, _ape)
    scenes = sorted(ma)
    diffs = [mb[s] - ma[s] for s in scenes]
    lo, hi = scene_bootstrap_ci(diffs)
    return {
        "mean_advantage": float(np.mean(diffs)),
        "ci95": [lo, hi],
        "wilcoxon_p": wilcoxon_p(diffs),
        "scenes_a_better": int(sum(d > 0 for d in diffs)),
        "n_scenes": len(scenes),
    }


def summarize(rows: Sequence[Row]) -> dict[str, Any]:
    by_k: dict[int, dict[str, Any]] = {}
    for k in KS:
        by_k[k] = {
            "mape": {m: float(np.mean(list(scene_mean(rows, m, k, _ape).values()))) for m in ALL},
            "signed": {
                m: float(np.mean(list(scene_mean(rows, m, k, _signed).values()))) for m in ALL
            },
            "mae": {
                m: float(np.mean(list(scene_mean(rows, m, k, _abs_err).values()))) for m in ALL
            },
            "v4_vs": {b: compare(rows, V4, b, k) for b in (*BASELINES, V2)},
        }
    domains: dict[str, dict[str, Any]] = {}
    for d in ("synthetic", "real"):
        domains[d] = {}
        ks_all: tuple[int | str, ...] = (*KS, "all")
        for kx in ks_all:
            vals = {}
            for m in ALL:
                per_scene = []
                for kk in KS if kx == "all" else (int(kx),):
                    sm = scene_mean(rows, m, kk, _ape)
                    per_scene.append(
                        {s: v for s, v in sm.items() if is_synth(s) == (d == "synthetic")}
                    )
                scenes = sorted(per_scene[0])
                vals[m] = float(np.mean([np.mean([ps[s] for ps in per_scene]) for s in scenes]))
            domains[d][str(kx)] = vals
    pooled = {
        m: float(np.mean([np.mean(list(scene_mean(rows, m, k, _ape).values())) for k in KS]))
        for m in ALL
    }
    return {
        "n_scenes": len({r["scene_id"] for r in rows}),
        "n_synthetic": len({r["scene_id"] for r in rows if is_synth(r["scene_id"])}),
        "n_real": len({r["scene_id"] for r in rows if not is_synth(r["scene_id"])}),
        "pooled_mape": pooled,
        "domain_mape": domains,
        "by_k": by_k,
    }


def finding_sentence(s: Mapping[str, Any]) -> str:
    bk = s["by_k"]

    def pct(x: float) -> str:
        return f"{100 * x:.1f}%"

    v4 = [bk[k]["mape"][V4] for k in KS]
    v2 = [bk[k]["mape"][V2] for k in KS]
    mx = [bk[k]["mape"]["max"] for k in KS]
    best = [min(ALL, key=lambda m: bk[k]["mape"][m]) for k in KS]
    beats_max = [k for k in KS if bk[k]["mape"][V4] < bk[k]["mape"]["max"]]
    beats_v2 = [k for k in KS if bk[k]["mape"][V4] < bk[k]["mape"][V2]]
    names = {
        "sum": "Sum", "max": "Max", "median": "Median", "tracking": "Tracking",
        V2: "v2", V4: "v4",
    }  # fmt: skip
    kline = ", ".join(str(k) for k in KS)
    head = (
        f"On {s['n_scenes']} FruitNeRF scenes ({s['n_synthetic']} synthetic, {s['n_real']} real), "
        f"leave-one-scene-out CountOnce v4 (VGGT, triangulated association) has MAPE "
        f"{' / '.join(pct(x) for x in v4)} at k = {kline} views, against "
        f"{' / '.join(pct(x) for x in v2)} for v2 and {' / '.join(pct(x) for x in mx)} for "
        "Max-per-photo."
    )
    if beats_max:
        kk = ", ".join(str(k) for k in beats_max)
        tail = f" v4 has lower MAPE than Max at k = {kk}"
        miss = [k for k in KS if k not in beats_max]
        tail += f" but not at k = {', '.join(str(k) for k in miss)}." if miss else " (all four k)."
    else:
        tail = " v4 does not have lower MAPE than Max at any k."
    tail += (
        f" It improves on v2 at k = {', '.join(str(k) for k in beats_v2)}."
        if beats_v2
        else " It does not improve on v2 at any k."
    )
    tail += (
        " Lowest MAPE per k: "
        + ", ".join(f"k = {k}: {names[b]}" for k, b in zip(KS, best, strict=True))
        + "."
    )
    return head + tail


def before_after(rows: Sequence[Row]) -> list[dict[str, Any]]:
    out = []
    for k in KS:
        c = compare(rows, V4, V2, k)
        row: dict[str, Any] = {"k": k}
        for m, tag in ((V2, "v2"), (V4, "v4")):
            row[f"mape_{tag}"] = float(np.mean(list(scene_mean(rows, m, k, _ape).values())))
            row[f"signed_{tag}"] = float(np.mean(list(scene_mean(rows, m, k, _signed).values())))
            row[f"mae_{tag}"] = float(np.mean(list(scene_mean(rows, m, k, _abs_err).values())))
        row["mape_change_pts"] = 100 * (row["mape_v4"] - row["mape_v2"])
        row["scenes_v4_better"] = c["scenes_a_better"]
        row["n_scenes"] = c["n_scenes"]
        row["ci95_lo"], row["ci95_hi"] = c["ci95"]
        row["wilcoxon_p"] = c["wilcoxon_p"]
        out.append(row)
    return out


def cost_rows(rows: Sequence[Row]) -> list[dict[str, Any]]:
    """Mean timed seconds per run (one tree at one k) and peak VRAM, per method and k."""
    out = []
    for m in (V2, V4):
        for k in KS:
            sub = [r for r in rows if r["method"] == m and int(r["n_views"]) == k]
            tot, assoc, vram = [], [], []
            for r in sub:
                t = json.loads(r["timings_json"]) if r.get("timings_json") else {}
                if "total" in t:
                    tot.append(float(t["total"]))
                    assoc.append(float(t.get("associate", 0.0)))
                if r.get("peak_vram_mb"):
                    vram.append(float(r["peak_vram_mb"]))
            out.append(
                {
                    "method": m,
                    "k": k,
                    "n_runs": len(sub),
                    "pipeline_s_per_tree": round(float(np.mean(tot)), 2) if tot else "",
                    "associate_s_per_tree": round(float(np.mean(assoc)), 3) if assoc else "",
                    "peak_vram_mb_max": round(max(vram), 1) if vram else "",
                }
            )
    return out


def fig_heatmap(tree_rows: Sequence[Row], out: Path) -> Path:
    """Two scene x k maps: MAPE(Max) - MAPE(method), v2 left, v4 right (blue = 3D wins)."""
    from countonce.plotting import apply_style, plt, save

    scenes = sorted({r["scene_id"] for r in tree_rows}, key=lambda x: (is_synth(x), x))
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8), sharey=True)
    lim = 100.0
    im = None
    for a, (col, title) in zip(
        axes,
        (("mape_co_v2_vggt", "CountOnce v2"), ("mape_co_v4_vggt", "CountOnce v4 (LOSO)")),
        strict=True,
    ):
        mat = 100 * np.array(
            [
                [
                    next(r for r in tree_rows if r["scene_id"] == sc and r["k"] == k)["mape_max"]
                    - next(r for r in tree_rows if r["scene_id"] == sc and r["k"] == k)[col]
                    for k in KS
                ]
                for sc in scenes
            ]
        )
        im = a.imshow(
            np.clip(mat, -lim, lim), cmap="coolwarm_r", vmin=-lim, vmax=lim, aspect="auto"
        )
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                a.text(j, i, f"{mat[i, j]:+.0f}", ha="center", va="center", fontsize=8)
        a.set_xticks(range(len(KS)), [f"k={k}" for k in KS])
        a.set_yticks(range(len(scenes)), [x.replace("fruitnerf_", "") for x in scenes])
        a.grid(False)
        a.set_title(f"MAPE(Max) − MAPE({title}), points\nblue = 3D wins")
    fig.colorbar(im, ax=axes, fraction=0.025, label="MAPE points (clipped at ±100)")
    fig.suptitle(
        "Where 3D beats Max: 9 scenes (6 synthetic, 3 real), mean over 4 view samples per cell; "
        "small sample, descriptive only",
        fontsize=9,
    )
    save(fig, out)
    return out


def _write(path: Path, rows: Sequence[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(sweep: Path, out_dir: Path, fig_path: Path) -> dict[str, Any]:
    rows = read_rows(sweep)
    vs = verify_sweep(rows, ALL)
    if not vs["ok"]:
        raise SystemExit(f"verification failed: sweep={vs}")
    pt = per_tree(rows, ALL)
    for r in pt:
        r["advantage_v4_vs_max"] = r["mape_max"] - r[f"mape_{V4}"]
        r["advantage_v4_vs_v2"] = r[f"mape_{V2}"] - r[f"mape_{V4}"]
    _write(out_dir / "per_tree.csv", pt)
    ps = per_seed(rows, ALL)
    for r in ps:
        r["advantage_v4_vs_max"] = r["mape_max"] - r[f"mape_{V4}"]
    _write(out_dir / "per_seed.csv", ps)
    _write(out_dir / "before_after.csv", before_after(rows))
    _write(out_dir / "cost.csv", cost_rows(rows))
    summary = summarize(rows)
    result = {
        "protocol": "pivot_a_v4",
        "sweep_check": vs,
        "summary": summary,
        "finding": finding_sentence(summary),
    }
    (out_dir / "finding.json").write_text(json.dumps(result, indent=2, default=float))
    fig_heatmap(pt, fig_path)
    return result


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Pivot A (v4) finding, tables and map figure")
    p.add_argument("--sweep", type=Path, default=Path("results/pivot_a_v4/sweep.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/pivot_a_v4"))
    p.add_argument(
        "--fig", type=Path, default=Path("docs/assets/pivot_a_v4_where_3d_beats_max.png")
    )
    a = p.parse_args(argv)
    print(run(a.sweep, a.out_dir, a.fig)["finding"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
