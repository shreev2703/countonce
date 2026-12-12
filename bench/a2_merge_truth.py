"""A2: correct versus wrong merges per k on the apple scene, scored against the SC2 truth.

Same views, detections, true fruit identities and scoring as ``bench.k20_diagnosis`` (apple,
``a_vggt``: VGGT cameras and depth), so the v2 rows reproduce ``results/k20_diagnosis/runs.csv`` and
v4 is scored on the identical inputs. v4 uses the setting its LOSO fold chose for apple
(``configs/v4.yaml`` ``folds``, the apple entry), so the apple scene never saw its own
results when tuned. Writes ``results/v4/merge_truth_apple.csv``.

    .venv/bin/python -m bench.a2_merge_truth
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from bench.k20_diagnosis import (
    KS,
    SAMPLES,
    build_tools,
    instance_stats,
    label_detections,
    pick_views,
    run_vggt,
)
from bench.k20_truth import GT_COUNT, cached_fruits, load_true_scene
from countonce.config import Config
from countonce.detect.base import filter_by_score, nms_per_frame
from countonce.lift import apply_lift_region, lift_detections
from countonce.pipeline import _make_associator, lift_kwargs

FIELDS = [
    "k", "sample", "method", "pred", "gt_total", "n_gt_visible", "n_lifted", "n_merges",
    "merges_true", "merges_false", "split_excess", "fp_instances",
]  # fmt: skip


def apple_fold_settings(cfg: Path) -> dict[str, Any]:
    folds = (yaml.safe_load(cfg.read_text()) or {}).get("folds")
    if not folds:
        raise SystemExit(f"{cfg} has no folds: run `python -m bench.v4_loso select` first")
    key = next(s for s in folds if "apple" in s)
    return dict(folds[key]["settings"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cfg", type=Path, default=Path("configs/v4.yaml"))
    ap.add_argument("--out", type=Path, default=Path("results/v4/merge_truth_apple.csv"))
    ap.add_argument("--cache-dir", type=Path, default=Path("results/cache"))
    a = ap.parse_args(argv)
    spec = yaml.safe_load(a.cfg.read_text())
    v4 = {**spec["fixed"], **apple_fold_settings(a.cfg)}
    methods = {
        "v2": Config(assoc="v2", backbone="vggt", cache_dir=a.cache_dir),
        "v4": Config(**v4, cache_dir=a.cache_dir),
    }
    scene = "apple"
    out = Path("results/k20_diagnosis")  # SC2 cache of the recovered true fruit positions
    ts = load_true_scene(scene)
    fruits = cached_fruits(scene, out)
    vol = np.load(out / f"gt_fruits_{scene}.npz")["blob_volume"]
    radius_m = float((6 * np.median(vol) / np.pi) ** (1 / 3)) / 2
    conf0, detector = build_tools(a.cache_dir)
    names = [Path(n).name for n in ts.names]
    rows: list[dict[str, Any]] = []
    for k in KS:
        for sname, sseed in SAMPLES:
            views = pick_views(names, k, sseed)
            paths = [ts.dir / "images" / names[v] for v in views]
            rec, meta = run_vggt(paths, 518, None)
            frames = meta["frames"]
            raw = detector.detect(frames, scene)
            dets = filter_by_score(nms_per_frame(raw, conf0.nms_iou), conf0.score_threshold)
            view_of = {f.id: views[i] for i, f in enumerate(frames)}
            labels = label_detections(dets, ts, view_of, fruits, radius_m)
            fmap = {f.id: f for f in frames}
            for name, conf in methods.items():
                kept, _ = apply_lift_region(dets, conf.lift_region)
                lifted = lift_detections(kept, rec, fmap, **lift_kwargs(conf, rec))
                res = _make_associator(conf, conf.merge_k).associate(lifted, rec, fmap)
                st = instance_stats([list(i.members) for i in res.instances], labels)
                n_ok = sum(1 for x in lifted if x.ok)
                rows.append(
                    {
                        "k": k, "sample": sname, "method": name, "pred": len(res.instances),
                        "gt_total": GT_COUNT[scene], "n_gt_visible": st["n_gt_visible"],
                        "n_lifted": n_ok, "n_merges": n_ok - len(res.instances),
                        "merges_true": st["merges_true"], "merges_false": st["merges_false"],
                        "split_excess": st["split_excess"], "fp_instances": st["fp_instances"],
                    }
                )  # fmt: skip
                r = rows[-1]
                print(
                    f"k={k} {sname:8s} {name} pred={r['pred']} "
                    f"true={st['merges_true']} false={st['merges_false']}",
                    flush=True,
                )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
