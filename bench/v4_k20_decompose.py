"""E6: decompose the v4 count error per k from saved runs (CPU only, no model is run).

Inputs: ``results/pivot_a_v4/v4_runs.csv`` + each run's ``result.json`` (committed), and the SC2
apple truth (``results/k20_diagnosis/gt_fruits_apple.npz``, true poses, binary masks).

Outputs (``results/v4_k20_diagnosis/``):
* ``decomposition_apple.csv``: per run and per-k mean rows. ``pred - gt = -missed + duplicates +
  fp_instances - merge_saving``: missed = true fruit that some view sees (mask set at the true
  projection) but no instance holds; duplicates = instances beyond the first per detected true
  fruit (``split_excess``), split by source (singleton depth-lift instance vs multi-view track);
  fp_instances = instances holding no labelled detection; wrong merges = detections of different
  true fruits in one instance (``merges_false``); ``merge_saving`` = the residual that balances the
  identity (an instance spanning several true fruits counts once in ``pred``).
* ``mechanism_all_scenes.csv``: per scene and k (all 9 trees, no truth needed): share of
  instances / detections from ``single_view_depth_lift``, union attempts refused by the
  reprojection check, refused by the same-view cannot-link, and chain breaks.

Chain break (apple, truth): a true fruit whose labelled detections end in >= 2 instances. It is
``reproj_refused`` if some refused union edge joins two of those instances' detections, else
``never_paired`` (no candidate edge was ever refused between them, so the pair stage never linked
them). Labelling is the A2 centre rule (DEVIATIONS A2), an approximation.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from bench.k20_diagnosis import SAMPLES, pick_views
from bench.k20_truth import GT_COUNT, cached_fruits, load_true_scene
from bench.v4_apple_merges import label_by_centre

RUNS = Path("results/pivot_a_v4/v4_runs.csv")
OUT_DIR = Path("results/v4_k20_diagnosis")
APPLE = "fruitnerf_synth_apple"
# robust_eject: v6 accepted the union but ejected this box (it ends as its own track); never in v4
FALLBACK_REASONS = ("reproj_reject", "same_frame_cannot_link", "robust_eject")


def visible_fruits(ts: Any, fruits: np.ndarray, views: list[int], radius_m: float) -> set[int]:
    """True fruit ids whose true projection lands on a set mask pixel in >= 1 of the views."""
    seen: set[int] = set()
    for v in views:
        e, k = ts.ext[v], ts.K[v]
        cam = fruits @ e[:, :3].T + e[:, 3]
        for j in np.nonzero(cam[:, 2] > 0.1)[0]:
            u = cam[j, 0] * k[0, 0] / cam[j, 2] + k[0, 2]
            w = cam[j, 1] * k[1, 1] / cam[j, 2] + k[1, 2]
            win = int(max(3, 0.5 * radius_m * k[0, 0] / cam[j, 2]))
            ui, wi = int(round(u)), int(round(w))
            if not (0 <= ui < ts.size and 0 <= wi < ts.size):
                continue
            if ts.masks[v][max(wi - win, 0) : wi + win + 1, max(ui - win, 0) : ui + win + 1].any():
                seen.add(int(j))
    return seen


def decompose(
    res: dict[str, Any], labels: dict[str, int], visible: set[int], gt: int
) -> dict[str, Any]:
    insts = res["instances"]
    det_inst: dict[str, int] = {m: i["id"] for i in insts for m in i["members"]}
    size = {i["id"]: len(i["members"]) for i in insts}
    per_gt: dict[int, set[int]] = defaultdict(set)
    fp_inst = 0
    merges_false = 0
    for i in insts:
        known = [labels[m] for m in i["members"] if labels.get(m, -1) >= 0]
        if not known:
            fp_inst += 1
            continue
        vals, cnt = np.unique(known, return_counts=True)
        merges_false += len(known) - int(np.max(cnt))
        for g in vals:
            per_gt[int(g)].add(i["id"])
    dup_single = dup_track = 0
    for ids in per_gt.values():
        # the largest instance is the "original"; every other one is a duplicate of g
        for iid in sorted(ids, key=lambda x: (-size[x], x))[1:]:
            if size[iid] == 1:
                dup_single += 1
            else:
                dup_track += 1
    refused = [
        (e["det_a"], e["det_b"]) for e in res["match_evidence"] if e["reason"] in FALLBACK_REASONS
    ]
    refused_pairs = {frozenset((det_inst[a], det_inst[b])) for a, b in refused}
    by_gt: dict[int, set[str]] = defaultdict(set)
    for d, lab in labels.items():
        if lab >= 0:
            by_gt[lab].add(d)
    broken = br_refused = 0
    for ids in per_gt.values():
        if len(ids) < 2:
            continue
        broken += 1
        il = sorted(ids)
        if any(frozenset((a, b)) in refused_pairs for ai, a in enumerate(il) for b in il[ai + 1 :]):
            br_refused += 1
    detected = set(per_gt)
    missed = len(visible - detected)
    pred = len(insts)
    dup = dup_single + dup_track
    return {
        "pred": pred, "gt": gt, "n_visible": len(visible), "n_detected_true": len(detected),
        "missed": missed, "duplicates": dup, "dup_from_singleton": dup_single,
        "dup_from_track": dup_track, "fp_instances": fp_inst, "wrong_merges": merges_false,
        "merge_saving": len(detected) + dup + fp_inst - pred,
        "chains_broken": broken, "chains_broken_reproj_refused": br_refused,
        "chains_broken_never_paired": broken - br_refused,
    }  # fmt: skip


def mechanism(res: dict[str, Any]) -> dict[str, Any]:
    insts = res["instances"]
    n = len(insts)
    single = [i for i in insts if len(i["members"]) == 1]
    ev = res["match_evidence"]
    nrej = sum(e["reason"] == "reproj_reject" for e in ev)
    ncan = sum(e["reason"] == "same_frame_cannot_link" for e in ev)
    nej = sum(e["reason"] == "robust_eject" for e in ev)
    ndet = len(res["detections"])
    return {
        "n_instances": n, "n_detections": ndet, "n_singleton_instances": len(single),
        "fallback_instance_share": round(len(single) / max(n, 1), 4),
        "fallback_detection_share": round(len(single) / max(ndet, 1), 4),
        "n_edges": len(ev), "edges_reproj_rejected": nrej, "edges_cannot_link": ncan,
        "reproj_reject_share": round(nrej / max(len(ev), 1), 4),
        "edges_robust_ejected": nej, "refused_share": round((nrej + nej) / max(len(ev), 1), 4),
    }  # fmt: skip


def _mean_rows(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, float]:
    return {k: round(float(np.mean([r[k] for r in rows])), 3) for k in keys}


def main(argv: list[str] | None = None) -> int:
    import argparse

    global OUT_DIR
    ap = argparse.ArgumentParser(prog="python -m bench.v4_k20_decompose")
    ap.add_argument("--runs", type=Path, default=RUNS, help="runs CSV (default: committed v4)")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="output dir")
    a = ap.parse_args(argv)
    OUT_DIR = a.out
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = [r for r in csv.DictReader(a.runs.open()) if r["status"] == "ok"]
    ts = load_true_scene("apple")
    fruits = cached_fruits("apple", Path("results/k20_diagnosis"))
    vol = np.load("results/k20_diagnosis/gt_fruits_apple.npz")["blob_volume"]
    radius_m = float((6 * np.median(vol) / np.pi) ** (1 / 3)) / 2
    names = [Path(n).name for n in ts.names]
    seeds = dict(SAMPLES)
    gt = GT_COUNT["apple"]
    apple_rows: list[dict[str, Any]] = []
    mech_rows: list[dict[str, Any]] = []
    for r in sorted(runs, key=lambda r: (r["scene_id"], int(r["n_views"]), r["sample"])):
        k = int(r["n_views"])
        res = json.loads((Path(r["run_dir"]) / "result.json").read_text())
        mech_rows.append({"scene_id": r["scene_id"], "k": k, "sample": r["sample"],
                          "pred": r["pred"], "gt": r["gt"], **mechanism(res)})  # fmt: skip
        if r["scene_id"] != APPLE:
            continue
        views = pick_views(names, k, seeds[r["sample"]])
        labels = label_by_centre(
            res["detections"], dict(enumerate(views)), ts, fruits, radius_m,
            2 * res["cameras"][0]["intrinsics"][0][2],
        )  # fmt: skip
        vis = visible_fruits(ts, fruits, views, radius_m)
        d = decompose(res, labels, vis, gt)
        d.update(mechanism(res))
        mape = round(abs(d["pred"] - gt) / gt, 4)
        apple_rows.append({"k": k, "sample": r["sample"], "mape": mape, **d})
    keys = [c for c in apple_rows[0] if c not in ("k", "sample")]
    out = list(apple_rows)
    for k in sorted({r["k"] for r in apple_rows}):
        g = [r for r in apple_rows if r["k"] == k]
        out.append({"k": k, "sample": "mean", **_mean_rows(g, keys)})
    with (OUT_DIR / "decomposition_apple.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    # all-scene mechanism, one row per scene x k (mean over the seeds) + an all-scene mean per k
    mkeys = [c for c in mech_rows[0] if c not in ("scene_id", "k", "sample")]
    for m in mech_rows:
        for c in ("pred", "gt"):
            m[c] = float(m[c])
    agg: list[dict[str, Any]] = []
    for sc in sorted({m["scene_id"] for m in mech_rows}) + ["ALL"]:
        for k in sorted({m["k"] for m in mech_rows}):
            g = [m for m in mech_rows if m["k"] == k and (sc == "ALL" or m["scene_id"] == sc)]
            agg.append({"scene_id": sc, "k": k, "n_runs": len(g), **_mean_rows(g, mkeys)})
    with (OUT_DIR / "mechanism_all_scenes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(agg[0]))
        w.writeheader()
        w.writerows(agg)
    for r in out:
        if r["sample"] == "mean":
            print({c: r[c] for c in r if c not in ("sample",)})
    for ag in agg:
        if ag["scene_id"] == "ALL":
            print(ag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
