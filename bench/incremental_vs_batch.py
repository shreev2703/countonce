"""E5: incremental v4 vs batch v4 per step on real trees -> results/incremental_vs_batch.csv.

Same photos, same order, same detector/reconstructor (both go through the on-disk caches, so the
batch arm at step k reuses the reconstruction the incremental arm just made). The *batch* count at
step k is the v4 associator run once over all k photos; the *incremental* count is
``IncrementalState.count`` after adding photos one by one. A5's contract: they end within 1.

Every step's detections and cameras are recorded to ``results/incremental_vs_batch_rec/<tree>.npz``
(CPU replay for regression tests; no model needed). GPU rules (E4): refuses to start unless the GPU
is idle, writes ``*.partial`` and renames atomically, resumes per tree.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from bench.incremental_latency import gpu_idle

FIELDS = [
    "scene",
    "n_photos",
    "gt",
    "incremental",
    "batch",
    "diff",
    "n_stale",
    "n_alias",
    "n_ids_issued",
    "inc_minus_gt",
    "batch_minus_gt",
]
GT = {"tree_01": 179, "tree_02": 113, "tree_03": 291}  # FruitNeRF README counts (whole tree)


def run_tree(
    root: Path, tree: str, photos: int, prompt: str, cache_dir: Path, rec_dir: Path
) -> list[dict[str, Any]]:
    from countonce.config import Config
    from countonce.detect.cache import CachedDetector, DetectionCache
    from countonce.incremental import count_incremental, new_state
    from countonce.optim import wrap_detector
    from countonce.pipeline import build_detector, build_reconstructor
    from countonce.recon.cache import CachedReconstructor, ReconCache

    imgs = sorted((root / tree / "images").glob("*.[jJ][pP][gG]"))
    step = len(imgs) / photos
    picks = [imgs[int(i * step)] for i in range(photos)]
    cfg = Config(assoc="v4", detector="gdino", backbone="vggt")
    det = CachedDetector(
        wrap_detector(build_detector(cfg), cfg), DetectionCache(cache_dir / "detect")
    )
    rec = CachedReconstructor(build_reconstructor(cfg), ReconCache(cache_dir / "recon"), "0")
    st = new_state(det, rec, prompt, cfg)
    rows, recorded = [], {}
    for k, p in enumerate(picks, 1):
        st = count_incremental(st, p)
        eng = st.engine
        recon = rec.reconstruct(st.frames)  # cache hit: identical key to the step just run
        fmap = {f.id: f for f in st.frames}
        dets = [d for f in st.frames for d in st.detections[f.id]]
        lifted = eng.lift(dets, recon, fmap) if dets else []
        res = eng.make_associator().associate(lifted, recon, fmap) if lifted else None
        batch = len(res.instances) if res is not None else 0
        gt = GT[tree]
        rows.append(
            {
                "scene": tree,
                "n_photos": k,
                "gt": gt,
                "incremental": st.count,
                "batch": batch,
                "diff": st.count - batch,
                "n_stale": sum(o.stale for o in st.active_objects()),
                "n_alias": sum(not o.active for o in st.objects.values()),
                "n_ids_issued": st.next_id,
                "inc_minus_gt": st.count - gt,
                "batch_minus_gt": batch - gt,
            }
        )
        recorded[f"ext_{k}"] = np.asarray(recon.extrinsics)
        recorded[f"int_{k}"] = np.asarray(recon.intrinsics)
        recorded[f"dets_{k}"] = np.array(
            json.dumps(
                [
                    {
                        "id": d.id,
                        "frame": d.frame_id,
                        "score": d.score,
                        "box": None if d.box_xyxy is None else [float(v) for v in d.box_xyxy],
                    }
                    for d in dets
                ]
            )
        )
        print(rows[-1], flush=True)
    rec_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {"picks": np.array([p.name for p in picks]), **recorded}
    np.savez_compressed(rec_dir / f"{tree}.npz", **arrays)
    return rows


def _others_idle(context_mb: int = 1000) -> bool:
    """``gpu_idle`` minus this process's own CUDA memory (its loaded models are not 'busy')."""
    try:
        import torch

        cuda: Any = torch.cuda  # is_initialized() has no annotations in torch
        own = cuda.memory_reserved() / 2**20 if cuda.is_initialized() else 0.0
    except ImportError:
        own = 0.0
    if own == 0.0:
        return gpu_idle()
    # utilisation is not checked mid-run: right after a tree our own kernels may still show
    return gpu_idle(max_util=100, max_mem_mb=int(1500 + own + context_mb))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("data/fruitnerf/FruitNeRF_Dataset"))
    ap.add_argument("--trees", nargs="+", default=["tree_01", "tree_02", "tree_03"])
    ap.add_argument("--photos", type=int, default=12)
    ap.add_argument("--prompt", default="fruit")
    ap.add_argument("--cache", type=Path, default=Path("results/cache"))
    ap.add_argument("--out", type=Path, default=Path("results/incremental_vs_batch.csv"))
    ap.add_argument("--wait", action="store_true", help="poll until the GPU is idle")
    args = ap.parse_args(argv)

    import time

    while not gpu_idle():
        if not args.wait:
            print("GPU busy: E5 left pending (one GPU job at a time)", file=sys.stderr)
            return 3
        time.sleep(120)
    rec_dir = args.out.parent / "incremental_vs_batch_rec"
    done = set()
    if args.out.exists():
        done = {r["scene"] for r in csv.DictReader(args.out.open())}
    part = args.out.with_suffix(".csv.partial")
    rows = list(csv.DictReader(args.out.open())) if args.out.exists() else []
    for tree in args.trees:
        if tree in done:
            continue
        if not _others_idle():  # someone else started a job meanwhile: stop, resume later
            print("GPU became busy; stopping", file=sys.stderr)
            break
        rows += run_tree(args.root, tree, args.photos, args.prompt, args.cache, rec_dir)
        with part.open("w", newline="") as fh:
            w = csv.DictWriter(fh, FIELDS)
            w.writeheader()
            w.writerows(rows)
        part.replace(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
