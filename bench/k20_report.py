# ruff: noqa: E501
"""Figure + per-condition summary CSV for the SC2 k=20 diagnosis (reads ``runs.csv`` and
``residual_hist.csv`` written by ``bench.k20_diagnosis``; nothing is typed in by hand).

    .venv/bin/python -m bench.k20_report results/k20_diagnosis
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

COND_LABEL = {
    "a_vggt": "(a) VGGT cameras + VGGT depth",
    "b_truepose": "(b) true cameras + VGGT depth",
    "c_proxydepth": "(c') true cameras + fruit-sphere depth (proxy)",
    "a_chunk10": "(a) VGGT, 10-frame chunks",
    "a_res336": "(a) VGGT at 336 px",
}
SUMMARY_FIELDS = [
    "condition", "k", "n_runs", "pred_mean", "pred_min", "pred_max", "gt_total",
    "gt_visible_mean", "pred_over_visible", "n_det_mean", "n_merges_mean", "merges_true_mean",
    "merges_false_mean", "split_excess_mean", "fp_instances_mean", "cam_rot_err_deg_median",
    "cam_center_err_m_median", "lift_err_over_diam_median", "merge_radius_m_mean",
    "gate_px_mean", "match_visible_rate_mean", "match_within_gate_mean",
    "nonmatch_within_gate_mean", "peak_vram_mb_max", "n_chunks", "vggt_input_px", "input_hw",
]  # fmt: skip


def load(path: Path) -> list[dict[str, str]]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def f(rows: list[dict[str, str]], key: str) -> np.ndarray:
    return np.array([float(r[key]) for r in rows], float)


def summarize(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        groups[(r["condition"], int(r["k"]))].append(r)
    out: list[dict[str, object]] = []
    for (cond, k), g in sorted(groups.items(), key=lambda t: (t[0][0], t[0][1])):
        pred = f(g, "pred")
        vis = f(g, "n_gt_visible")
        out.append({
            "condition": cond, "k": k, "n_runs": len(g), "pred_mean": round(pred.mean(), 1),
            "pred_min": int(pred.min()), "pred_max": int(pred.max()), "gt_total": g[0]["gt_total"],
            "gt_visible_mean": round(vis.mean(), 1),
            "pred_over_visible": round(float((pred / np.maximum(vis, 1)).mean()), 3),
            "n_det_mean": round(f(g, "n_det").mean(), 1),
            "n_merges_mean": round(f(g, "n_merges").mean(), 1),
            "merges_true_mean": round(f(g, "merges_true").mean(), 1),
            "merges_false_mean": round(f(g, "merges_false").mean(), 1),
            "split_excess_mean": round(f(g, "split_excess").mean(), 1),
            "fp_instances_mean": round(f(g, "fp_instances").mean(), 1),
            "cam_rot_err_deg_median": round(float(np.median(f(g, "cam_rot_err_deg"))), 3),
            "cam_center_err_m_median": round(float(np.median(f(g, "cam_center_err_m"))), 4),
            "lift_err_over_diam_median": round(float(np.nanmedian(f(g, "lift_err_over_diam"))), 2),
            "merge_radius_m_mean": round(f(g, "merge_radius_m").mean(), 4),
            "gate_px_mean": round(f(g, "gate_px").mean(), 2),
            "match_visible_rate_mean": round(float(np.nanmean(f(g, "match_visible_rate"))), 3),
            "match_within_gate_mean": round(float(np.nanmean(f(g, "match_within_gate"))), 3),
            "nonmatch_within_gate_mean": round(float(np.nanmean(f(g, "nonmatch_within_gate"))), 4),
            "peak_vram_mb_max": round(f(g, "peak_vram_mb").max(), 1),
            "n_chunks": g[0]["n_chunks"], "vggt_input_px": g[0]["vggt_input_px"],
            "input_hw": g[0]["input_hw"],
        })  # fmt: skip
    return out


def figure(out: Path, summ: list[dict[str, object]], hist: list[dict[str, str]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {"a_vggt": "#c0392b", "b_truepose": "#e08e0b", "c_proxydepth": "#1f77b4",
           "a_chunk10": "#7f7f7f", "a_res336": "#9467bd"}  # fmt: skip
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

    # A: residual distributions at the largest k, per condition
    kmax = max(int(r["k"]) for r in hist)
    conds = [
        c
        for c in ("a_vggt", "b_truepose", "c_proxydepth")
        if any(h["condition"] == c for h in hist)
    ]
    for c in conds:
        for kind, ls in (("match", "-"), ("nonmatch", "--")):
            hh = [
                h for h in hist if h["condition"] == c and int(h["k"]) == kmax and h["kind"] == kind
            ]
            lo = np.array([float(h["bin_lo"]) for h in hh])
            cnt = np.array([float(h["count"]) for h in hh])
            hi = np.array([float(h["bin_hi"]) for h in hh])
            if cnt.sum() == 0:
                continue
            w = np.where(np.isfinite(hi), hi - lo, 0.05)
            ax[0].step(lo, cnt / cnt.sum() / w, where="post", color=col[c], ls=ls, lw=1.6,
                       label=f"{COND_LABEL[c].split(')')[0]}) {kind}")  # fmt: skip
    ax[0].axvline(0.5, color="k", lw=1, ls=":")
    ax[0].text(0.52, ax[0].get_ylim()[1] * 0.92, "v2 gate 0.5", fontsize=8)
    ax[0].set_xlim(0, 4)
    ax[0].set_xlabel("reprojection residual / target box size")
    ax[0].set_ylabel("density")
    ax[0].set_title(f"A  Residuals, true matches (solid) vs non-matches (dashed), k={kmax}")
    ax[0].legend(fontsize=7)

    # B: count over the truly visible fruit, per k
    for c in ("a_vggt", "b_truepose", "c_proxydepth"):
        rr = sorted((r for r in summ if r["condition"] == c), key=lambda r: int(r["k"]))  # type: ignore[arg-type]
        if rr:
            ax[1].plot([int(r["k"]) for r in rr], [float(r["pred_over_visible"]) for r in rr],  # type: ignore[arg-type]
                       "o-", color=col[c], label=COND_LABEL[c])  # fmt: skip
    ax[1].axhline(1.0, color="k", lw=1, ls=":")
    ax[1].set_xscale("log")
    ax[1].set_xticks([3, 5, 10, 20], ["3", "5", "10", "20"])
    ax[1].set_xlabel("views k")
    ax[1].set_ylabel("v2 count / truly visible fruit (1.0 = ideal)")
    ax[1].set_title("B  Over-count grows with k unless the cause is fixed")
    ax[1].legend(fontsize=7)

    # C: share of true matches v2 can even consider, and share inside its gate
    xs = np.arange(len(conds))
    for j, (key, lab) in enumerate((("match_visible_rate_mean", "passes v2 visibility test"),
                                    ("match_within_gate_mean", "inside the 0.5 gate"))):  # fmt: skip
        vals = []
        for c in conds:
            rr = [r for r in summ if r["condition"] == c and int(r["k"]) == kmax]  # type: ignore[arg-type]
            vals.append(float(rr[0][key]) if rr else 0.0)  # type: ignore[arg-type]
        ax[2].bar(xs + (j - 0.5) * 0.38, vals, 0.38, label=lab,
                  color=["#7a7a7a", "#222222"][j], alpha=0.85)  # fmt: skip
    ax[2].set_xticks(xs, [COND_LABEL[c].split(")")[0] + ")" for c in conds])
    ax[2].set_ylabel(f"fraction of true-match pairs (k={kmax})")
    ax[2].set_title("C  True matches that v2 can accept")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main(argv: list[str] | None = None) -> int:
    d = Path((argv or sys.argv[1:] or ["results/k20_diagnosis"])[0])
    rows = load(d / "runs.csv")
    summ = summarize(rows)
    with (d / "summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(summ)
    figure(d / "k20_diagnosis.png", summ, load(d / "residual_hist.csv"))
    print(f"wrote {d / 'summary.csv'} and {d / 'k20_diagnosis.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
