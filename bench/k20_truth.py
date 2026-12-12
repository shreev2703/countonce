"""True-pose fruit identities for the FruitNeRF synthetic trees (SC2).

The Zenodo extract here ships ``transforms.json`` (true camera poses for all 300 views) and a
binary ``semantics/`` mask for every *shipped* image (25 of 300), but no instance masks, depth or
``fruits.obj``. True 3D fruit positions are therefore rebuilt by voting the binary fruit masks
through the true poses (voxel carving with an occlusion-tolerant vote), then validated against the
known fruit count. This uses **only** true cameras and masks, never VGGT.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi

SYNTH_ROOT = Path("data/fruitnerf/FruitNeRF_Synthetic")
GT_COUNT = {"apple": 283, "pear": 250, "plum": 781, "lemon": 326, "peach": 152, "mango": 1150}
_GL2CV = np.diag([1.0, -1.0, -1.0, 1.0])


@dataclass
class TrueScene:
    fruit: str
    dir: Path
    names: list[str]  # shipped image file names, sorted
    ext: np.ndarray  # (N,3,4) world->camera, OpenCV
    K: np.ndarray  # (N,3,3) at the full 1024 px image size
    size: int
    masks: np.ndarray  # (N,H,W) bool, binary fruit mask


def scene_dir(fruit: str) -> Path:
    c = sorted(p for p in SYNTH_ROOT.glob(f"*_{fruit}_tree_*") if not p.name.endswith("_SAM"))
    if not c:
        raise FileNotFoundError(f"no synthetic scene for {fruit!r} under {SYNTH_ROOT}")
    return c[0]


def load_true_scene(fruit: str, with_masks: bool = True) -> TrueScene:
    d = scene_dir(fruit)
    tf = json.loads((d / "transforms.json").read_text())
    by_name = {Path(f["file_path"]).name: f for f in tf["frames"]}
    names = sorted(p.name for p in (d / "images").iterdir() if p.suffix.lower() == ".png")
    ext, ks, masks = [], [], []
    size = int(tf["w"])
    k = np.array([[tf["fl_x"], 0, tf["cx"]], [0, tf["fl_y"], tf["cy"]], [0, 0, 1.0]])
    for n in names:
        c2w = np.array(by_name[n]["transform_matrix"], float) @ _GL2CV  # OpenGL -> OpenCV
        ext.append(np.linalg.inv(c2w)[:3])
        ks.append(k)
        if with_masks:
            m = np.array(Image.open(d / "semantics" / n))[..., 0] > 127
            masks.append(m)
    return TrueScene(
        fruit, d, names, np.stack(ext), np.stack(ks), size,
        np.stack(masks) if with_masks else np.zeros((0, 1, 1), bool),
    )  # fmt: skip


def _vote(
    ts: TrueScene, lo: np.ndarray, step: float, shape: tuple[int, int, int], dev: str
) -> tuple[np.ndarray, np.ndarray]:
    """(hits, inframe) per voxel of the grid; hits = views whose mask is fruit at the projection."""
    nx, ny, nz = shape
    hits = torch.zeros(nx * ny * nz, dtype=torch.int16, device=dev)
    seen = torch.zeros_like(hits)
    ii = torch.arange(nx * ny * nz, device=dev)
    ix, iy, iz = ii // (ny * nz), (ii // nz) % ny, ii % nz
    pts = torch.stack([ix, iy, iz], 1).float() * step + torch.tensor(lo, device=dev).float()
    for v in range(len(ts.names)):
        e = torch.tensor(ts.ext[v], device=dev).float()
        cam = pts @ e[:, :3].T + e[:, 3]
        z = cam[:, 2]
        k = torch.tensor(ts.K[v], device=dev).float()
        u = (cam[:, 0] * k[0, 0] / z.clamp(min=1e-6) + k[0, 2]).round().long()
        w = (cam[:, 1] * k[1, 1] / z.clamp(min=1e-6) + k[1, 2]).round().long()
        ok = (z > 0.1) & (u >= 0) & (u < ts.size) & (w >= 0) & (w < ts.size)
        m = torch.tensor(ts.masks[v], device=dev)
        hit = torch.zeros_like(ok)
        hit[ok] = m[w[ok], u[ok]]
        seen += ok.to(torch.int16)
        hits += hit.to(torch.int16)
    return hits.cpu().numpy().reshape(shape), seen.cpu().numpy().reshape(shape)


def triangulate_fruits(
    ts: TrueScene, step: float = 0.02, min_hits: int = 6, min_frac: float = 0.3
) -> dict[str, np.ndarray]:
    """Fruit centres (M,3) in true world units + per-fruit blob radius, by mask voting."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cs = 0.08
    lo, hi = np.array([-4.0, -4.0, -0.5]), np.array([4.0, 4.0, 6.0])
    shape = tuple(int(np.ceil(x)) for x in (hi - lo) / cs)
    h, s = _vote(ts, lo, cs, shape, dev)  # type: ignore[arg-type]
    sel = np.argwhere((h >= min_hits) & (h >= min_frac * np.maximum(s, 1)))
    lo2 = lo + sel.min(0) * cs - 0.1
    hi2 = lo + (sel.max(0) + 1) * cs + 0.1
    shape2 = tuple(int(np.ceil(x)) for x in (hi2 - lo2) / step)
    hits = np.zeros(shape2, np.int16)
    seen = np.zeros(shape2, np.int16)
    slab = 40  # slabs along x keep the GPU buffers small
    for a in range(0, shape2[0], slab):
        n = min(slab, shape2[0] - a)
        sub_lo = lo2 + np.array([a * step, 0, 0])
        hh, ss = _vote(ts, sub_lo, step, (n, shape2[1], shape2[2]), dev)
        hits[a : a + n], seen[a : a + n] = hh, ss
    frac = hits / np.maximum(seen, 1)
    mask = (hits >= min_hits) & (frac >= min_frac)
    score = ndi.gaussian_filter(hits.astype(np.float32) * mask, 1.0)
    lab, n = ndi.label(mask)
    # one fruit per local maximum of the smoothed vote (splits touching fruits)
    foot = np.ones((7, 7, 7), bool)
    peak = (ndi.maximum_filter(score, footprint=foot) == score) & mask & (score > 0)
    pl, npk = ndi.label(peak)
    cent = np.array(ndi.center_of_mass(peak, pl, range(1, npk + 1))).reshape(-1, 3)
    xyz = lo2 + cent * step
    vol = np.array([(lab == lab[tuple(np.round(c).astype(int))]).sum() for c in cent]) * step**3
    return {"xyz": xyz, "blob_volume": vol, "n_components": np.array(n), "step": np.array(step)}


def cached_fruits(fruit: str, out_dir: Path) -> np.ndarray:
    f = out_dir / f"gt_fruits_{fruit}.npz"
    if f.is_file():
        return np.asarray(np.load(f)["xyz"])
    ts = load_true_scene(fruit)
    got = triangulate_fruits(ts)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **got)  # type: ignore[arg-type]
    return np.asarray(got["xyz"])
