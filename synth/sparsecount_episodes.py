"""SparseCount-Synth renders -> ``synth.geometry.Episode`` files for CountOnce-Match (E7).

Each rendered scene stores a per-view instance-id image, a z-depth image and the exact cameras.
A detection is one visible target instance in one view: its pixel centroid, median depth and
exact instance id (the identity). Only ``target`` instances become detections (occluders and
distractors are not counted). Optional seeded noise on uv and depth stands in for detector and
depth-estimator error; ground-truth identities are never perturbed. The render is 96 px, so
``K`` and ``uv`` are rescaled to ``IMAGE_SIZE`` (640), the size ``episode_inputs`` assumes.

Only the splits named by the caller are built; the test split is refused unless
``allow_test`` is set (never done in E7).

    python -m synth.sparsecount_episodes --split train --split val
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from synth.geometry import IMAGE_SIZE, Episode, save_episode

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "sparsecount" / "manifest.csv"
MIN_AREA_PX = 4
DET_SCORE = 0.9


def scene_to_episode(
    path: Path | str,
    *,
    uv_sigma_px: float = 0.5,
    depth_rel_sigma: float = 0.01,
    seed: int | None = None,
) -> Episode:
    with np.load(path, allow_pickle=True) as z:
        meta = json.loads(str(z["metadata"]))
        ids, depth, k, r, t = z["ids"], z["depth"], z["K"], z["R"], z["t"]
    res = float(meta["resolution"][0])
    s = IMAGE_SIZE / res
    targets = sorted(int(i) for i in meta["target_ids"])
    index = {tid: n for n, tid in enumerate(targets)}
    rng = np.random.default_rng(int(meta["seed"]) if seed is None else seed)
    view, uv, dep, ident = [], [], [], []
    for v in range(ids.shape[0]):
        for tid in targets:
            mask = ids[v] == tid
            if mask.sum() < MIN_AREA_PX:
                continue
            ys, xs = np.nonzero(mask)
            c = np.array([xs.mean() + 0.5, ys.mean() + 0.5]) * s
            d = float(np.median(depth[v][mask]))
            c = c + rng.normal(0.0, uv_sigma_px * s, 2)
            d = d * (1.0 + rng.normal(0.0, depth_rel_sigma))
            view.append(v)
            uv.append(c)
            dep.append(d)
            ident.append(index[tid])
    scale = np.diag([s, s, 1.0])
    pts = np.array([meta["instance_centers"][str(i)] for i in targets], dtype=float)
    n = len(view)
    return Episode(
        seed=int(meta["seed"]),
        K=np.einsum("ij,vjk->vik", scale, k.astype(float)),
        R=r.astype(float),
        t=t.astype(float),
        points3d=pts,
        view=np.asarray(view, dtype=np.int64),
        uv=np.asarray(uv, dtype=float).reshape(n, 2),
        depth=np.asarray(dep, dtype=float),
        score=np.full(n, DET_SCORE),
        identity=np.asarray(ident, dtype=np.int64),
    )


def scenes_for_split(split: str, manifest: Path = MANIFEST) -> list[str]:
    with open(manifest, newline="") as fh:
        return [r["scene_id"] for r in csv.DictReader(fh) if r["split"] == split]


def build_split(
    split: str,
    out_dir: Path,
    data_dir: Path = ROOT / "data" / "sparsecount_full",
    allow_test: bool = False,
) -> int:
    if split == "test" and not allow_test:
        raise PermissionError("the SparseCount test split is frozen and never read for training")
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for sid in scenes_for_split(split):
        dest = out_dir / f"{sid}.npz"
        if dest.exists():
            n += 1
            continue
        tmp = dest.with_suffix(".tmp.npz")
        save_episode(scene_to_episode(data_dir / f"{sid}.npz"), tmp)
        tmp.replace(dest)
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", action="append", required=True, choices=["train", "val"])
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "sparsecount_episodes")
    a = ap.parse_args()
    for sp in a.split:
        print(sp, build_split(sp, a.out / sp))


if __name__ == "__main__":
    main()
