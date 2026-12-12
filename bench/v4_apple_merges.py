"""A2: correct vs false merges per k for CountOnce v4 on the apple scene, against SC2 truth.

Reads the committed ``results/pivot_a_v4/v4_runs.csv`` (apple rows) and each run's ``result.json``,
labels every detection with the true fruit under it (rebuilt true positions from
``results/k20_diagnosis/gt_fruits_apple.npz``, true poses and binary masks; never VGGT), and counts
merges of two detections of the same true fruit (correct) and of different fruits (false), as
``bench.k20_diagnosis.instance_stats`` does for v2. Output: ``results/pivot_a_v4/apple_merges.csv``.

Approximation (see DEVIATIONS A2): ``result.json`` stores the detection centre ``uv`` (in
reconstruction pixels) but not the
box, so a detection is labelled with the nearest true fruit projecting within 0.6 fruit radii (in
pixels) of ``uv`` whose mask is set there, instead of the box-containment rule with a size ratio.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from bench.k20_diagnosis import SAMPLES, instance_stats, pick_views
from bench.k20_truth import GT_COUNT, cached_fruits, load_true_scene

RUNS = Path("results/pivot_a_v4/v4_runs.csv")
OUT = Path("results/pivot_a_v4/apple_merges.csv")
FIELDS = [
    "k", "sample", "pred", "n_det", "n_labelled", "labelled_rate", "n_gt_visible", "merges_true",
    "merges_false", "merges_fp", "split_excess", "fp_instances", "correct_merge_precision",
]  # fmt: skip


def label_by_centre(
    dets: list[dict[str, Any]], views_of: dict[int, int], ts: Any, fruits: np.ndarray,
    radius_m: float, recon_w: float,
) -> dict[str, int]:  # fmt: skip
    out: dict[str, int] = {}
    s = ts.size / recon_w  # ``uv`` is in reconstruction pixels (518 wide), truth is at 1024 px
    for d in dets:
        v = views_of[int(d["frame_id"])]
        e, k = ts.ext[v], ts.K[v]
        cam = fruits @ e[:, :3].T + e[:, 3]
        z = cam[:, 2]
        u = cam[:, 0] * k[0, 0] / z + k[0, 2]
        w = cam[:, 1] * k[1, 1] / z + k[1, 2]
        cx, cy = d["uv"][0] * s, d["uv"][1] * s
        best, best_d = -1, 1e9
        for j in np.nonzero(z > 0.1)[0]:
            rpx = radius_m * k[0, 0] / z[j]
            dist = float(np.hypot(u[j] - cx, w[j] - cy))
            if dist > 0.6 * rpx or dist >= best_d:
                continue
            win = int(max(3, 0.5 * rpx))
            ui, wi = int(round(u[j])), int(round(w[j]))
            if not ts.masks[v][
                max(wi - win, 0) : wi + win + 1, max(ui - win, 0) : ui + win + 1
            ].any():
                continue
            best, best_d = int(j), dist
        out[d["id"]] = best
    return out


def main() -> int:
    ts = load_true_scene("apple")
    fruits = cached_fruits("apple", Path("results/k20_diagnosis"))
    vol = np.load("results/k20_diagnosis/gt_fruits_apple.npz")["blob_volume"]
    radius_m = float((6 * np.median(vol) / np.pi) ** (1 / 3)) / 2
    names = [Path(n).name for n in ts.names]
    seeds = dict(SAMPLES)
    rows = [r for r in csv.DictReader(RUNS.open()) if r["scene_id"] == "fruitnerf_synth_apple"]
    out: list[dict[str, Any]] = []
    for r in sorted(rows, key=lambda r: (int(r["n_views"]), r["sample"])):
        if r["status"] != "ok":
            continue
        k = int(r["n_views"])
        res = json.loads((Path(r["run_dir"]) / "result.json").read_text())
        views = pick_views(names, k, seeds[r["sample"]])
        dets = res["detections"]
        labels = label_by_centre(
            dets,
            dict(enumerate(views)),
            ts,
            fruits,
            radius_m,
            2 * res["cameras"][0]["intrinsics"][0][2],
        )
        st = instance_stats([i["members"] for i in res["instances"]], labels)
        nl = sum(1 for v in labels.values() if v >= 0)
        mt, mf = st["merges_true"], st["merges_false"]
        out.append(
            {
                "k": k, "sample": r["sample"], "pred": len(res["instances"]), "n_det": len(dets),
                "n_labelled": nl, "labelled_rate": round(nl / max(len(dets), 1), 3),
                "n_gt_visible": st["n_gt_visible"], "merges_true": mt, "merges_false": mf,
                "merges_fp": st["merges_fp"], "split_excess": st["split_excess"],
                "fp_instances": st["fp_instances"],
                "correct_merge_precision": round(mt / max(mt + mf, 1), 3),
            }
        )  # fmt: skip
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(out)
    by_k: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for o in out:
        by_k[o["k"]].append(o)
    for k, g in sorted(by_k.items()):
        mean = {c: round(float(np.mean([x[c] for x in g])), 1) for c in FIELDS[2:] if c != "sample"}
        print(f"k={k}: {mean} (gt {GT_COUNT['apple']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
