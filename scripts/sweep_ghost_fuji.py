"""Ghost-filter sweep on the TRAINING-split Fuji trees (Tree09-11, ``val``). Never loads test trees.

Grid: hallucination {downweight, drop} x min_expected {1,2,3} x max_views {1,2}, for v2 and sync,
on the cached recon/detections (untiled GroundingDINO-tiny at the frozen score threshold).
Objective: MAE over the training windows (k=5 and 10); signed bias reported. Writes
``results/ghost_sweep_fuji_train.csv`` with one row per (assoc, setting, k).

    PYTHONPATH=. python scripts/sweep_ghost_fuji.py
"""

from __future__ import annotations

import csv
import itertools
from pathlib import Path

import numpy as np
from run_fuji_core import PROMPT, WORK, _window, base_config, load_recon

from bench import fuji_core as fc
from bench.datasets.fuji_sfm import load_fuji_sfm
from countonce.pipeline import build_detector, build_reconstructor, run
from countonce.recon.chunked import align_chunk

KS = (5, 10)
SCORE = 0.2  # configs/fuji_core.yaml (untiled GDINO-tiny; R3 froze no tiled config)
MERGE_K = {"v2": 0.5, "sync": 0.3}  # configs/fuji_core.yaml, configs/fuji_core_sync.yaml
OUT = Path("results/ghost_sweep_fuji_train.csv")


def main() -> None:
    scene = load_fuji_sfm("data/fuji_sfm", validate=False)
    trees = scene.trees["training"]
    assert set(trees) == {"Tree09", "Tree10", "Tree11"}, trees
    imgs = fc.prepare_images(scene, WORK / "img")
    import json

    ov = {s: json.loads((WORK / f"overview_{s}.json").read_text()) for s in ("east", "west")}
    det, rec = build_detector(base_config()), build_reconstructor(base_config())
    box = fc.roi_box(scene.gt_xyz)
    wins = []
    for tree, side, k in itertools.product(trees, ("east", "west"), KS):
        _, _, paths, gt_ext = _window(scene, imgs, ov, side, tree, k)
        res = run(paths, PROMPT, base_config(assoc="v1"), detector=det, reconstructor=rec,
                  export=False)  # fmt: skip
        recon = load_recon(base_config(assoc="v1"), res.recon_cache_key or "")
        wins.append((tree, side, k, paths, recon, align_chunk(gt_ext, recon.extrinsics)))
        print("window", tree, side, k, flush=True)
    rows = []
    settings = [("off", 2, 1)] + list(itertools.product(("downweight", "drop"), (1, 2, 3), (1, 2)))
    for assoc in ("v2", "sync"):
        for mode, mn, mv in settings:
            for tree, side, k, paths, recon, sim in wins:
                cfg = base_config(assoc=assoc, score_threshold=SCORE, merge_k=MERGE_K[assoc],
                                  hallucination=mode, hallucination_min_expected=mn,
                                  hallucination_max_views=mv)  # fmt: skip
                res = run(paths, PROMPT, cfg, detector=det, reconstructor=rec, export=False)
                e = fc.evaluate_window(res, recon, sim, scene.gt_ids, scene.gt_xyz, box)
                rows.append({"assoc": assoc, "hallucination": mode, "min_expected": mn,
                             "max_views": mv, "tree": tree, "side": side, "k": k,
                             "pred": e["pred"], "gt": e["gt"], "abs_err": abs(e["pred"] - e["gt"]),
                             "signed_err": e["pred"] - e["gt"]})  # fmt: skip
            print(assoc, mode, mn, mv, flush=True)
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for assoc in ("v2", "sync"):
        for mode, mn, mv in settings:
            sel = [r for r in rows if (r["assoc"], r["hallucination"], r["min_expected"],
                                       r["max_views"]) == (assoc, mode, mn, mv)]  # fmt: skip
            print(assoc, mode, mn, mv, "MAE", round(float(np.mean([r["abs_err"] for r in sel])), 2),
                  "bias", round(float(np.mean([r["signed_err"] for r in sel])), 2))  # fmt: skip


if __name__ == "__main__":
    main()
