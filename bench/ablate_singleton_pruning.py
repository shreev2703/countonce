"""Gate G-A ablation: one-view false positives vs visibility-gated pruning (CPU only, no GPU).

    python -m bench.ablate_singleton_pruning                       # synthetic, k = 5, 10, 20
    python -m bench.ablate_singleton_pruning --assoc v6 --seeds 0 1 2 3 --with-pregate
    python -m bench.ablate_singleton_pruning --scene a.npz b.npz   # saved scenes (save_scene)

Arms, all on the same association result per scene (only ``pregate`` re-associates):

* ``baseline``: the associator as shipped;
* ``min_views2``: drop every instance seen in fewer than 2 views (the blunt floor);
* ``gated``: ``prune_unoccluded_singletons`` (countonce/merge/visibility.py);
* ``pregate+gated`` (``--with-pregate``): depth-first pair pre-gate, then gated pruning.

Synthetic scenes (``make_scene``) have cameras on the arc of ``tests/test_triangulate_v4.py``, a
back wall and a ground plane, round objects, and large foliage clumps that hide objects from
some cameras. Depth is rendered with a z-buffer, so occlusion is physically consistent. Every
view adds Poisson(``fp_rate``) false positives on a wall, ground or clump surface: their number
grows with k, which is the 10 -> 20 photo error rise this gate targets. Objects hidden from all
but one camera are true singletons that a good filter must keep. Truth is the number of objects
detected in at least one view.

Nothing is written unless ``--out`` is given (a CSV of every run). No GPU, no model weights.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only, whatever imports later

import numpy as np  # noqa: E402

from countonce.merge.base import Associator, ClusterResult  # noqa: E402
from countonce.merge.triangulate import V4Associator, V4Config  # noqa: E402
from countonce.merge.v6 import V6Associator, V6Config  # noqa: E402
from countonce.merge.visibility import (  # noqa: E402
    PRUNE_REASON,
    SingletonPruneConfig,
    prune_singletons,
)
from countonce.types import Detection, LiftedDetection, Recon  # noqa: E402

H, W, F = 240, 320, 300.0
KS = (5, 10, 20)
SEEDS = (0, 1, 2)
FP_ID = -1  # truth label of a false positive


# ------------------------------------------------------------------------------- rig + render
def look_at(centre: np.ndarray, target: Sequence[float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    """(3,4) world -> camera extrinsic looking from ``centre`` at ``target`` (OpenCV axes)."""
    z = np.asarray(target, float) - centre
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    r = np.stack([x, y, z])
    return np.hstack([r, (-r @ centre)[:, None]])


def arc_cameras(n_views: int, radius: float = 6.0) -> tuple[np.ndarray, np.ndarray]:
    """(intrinsics (n,3,3), extrinsics (n,3,4)): the tilted arc of test_triangulate_v4."""
    ext, ks = [], []
    for v in range(n_views):
        ang = np.deg2rad(-50 + 100 * v / max(n_views - 1, 1))
        elev = np.deg2rad(8 + 10 * np.sin(3 * v))
        c = radius * np.array(
            [np.sin(ang) * np.cos(elev), -np.cos(ang) * np.cos(elev), np.sin(elev)]
        )
        ext.append(look_at(c))
        ks.append([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
    return np.array(ks, float), np.array(ext, float)


@dataclass
class Sphere:
    """Rendered as a camera-facing disc at its centre depth (a sphere's silhouette)."""

    centre: np.ndarray
    size: float  # diameter, world units
    label: int  # object index, or -1 for an occluder clump


@dataclass
class Plane:
    normal: np.ndarray
    offset: float  # points x with normal @ x == offset


DEFAULT_PLANES = (
    Plane(np.array([0.0, 1.0, 0.0]), 2.0),  # back wall behind the objects
    Plane(np.array([0.0, 0.0, 1.0]), -1.5),  # ground
)


def render(
    intr: np.ndarray,
    ext: np.ndarray,
    spheres: Sequence[Sphere],
    planes: Sequence[Plane] = DEFAULT_PLANES,
) -> tuple[np.ndarray, np.ndarray]:
    """Z-buffer depth (n,H,W; 0 = nothing) and the front sphere index per pixel (-1 = plane)."""
    n = len(intr)
    depth = np.zeros((n, H, W))
    who = np.full((n, H, W), -1, int)
    ys, xs = np.mgrid[0:H, 0:W]
    pix = np.stack([xs + 0.5, ys + 0.5, np.ones_like(xs, dtype=float)], axis=-1)
    for v in range(n):
        r, t = ext[v, :, :3], ext[v, :, 3]
        centre = -r.T @ t
        rays_cam = pix @ np.linalg.inv(intr[v]).T  # camera z = 1
        rays_w = rays_cam @ r  # world directions (r.T @ ray, batched)
        zbuf = np.full((H, W), np.inf)
        for pl in planes:
            den = rays_w @ pl.normal
            with np.errstate(divide="ignore", invalid="ignore"):
                s = (pl.offset - centre @ pl.normal) / den  # = camera depth, since ray z = 1
            ok = np.isfinite(s) & (s > 1e-6)
            zbuf = np.where(ok & (s < zbuf), s, zbuf)
        for si, sp in enumerate(spheres):
            cam = r @ sp.centre + t
            if cam[2] <= 1e-6:
                continue
            uv = (intr[v] @ cam)[:2] / cam[2]
            rad = 0.5 * sp.size * intr[v][0, 0] / cam[2]
            c0, c1 = max(int(uv[0] - rad), 0), min(int(uv[0] + rad) + 1, W)
            r0, r1 = max(int(uv[1] - rad), 0), min(int(uv[1] + rad) + 1, H)
            if c1 <= c0 or r1 <= r0:
                continue
            sub_x, sub_y = xs[r0:r1, c0:c1] + 0.5, ys[r0:r1, c0:c1] + 0.5
            inside = (sub_x - uv[0]) ** 2 + (sub_y - uv[1]) ** 2 <= rad**2
            front = inside & (cam[2] < zbuf[r0:r1, c0:c1])
            zbuf[r0:r1, c0:c1] = np.where(front, cam[2], zbuf[r0:r1, c0:c1])
            who[v, r0:r1, c0:c1] = np.where(front, si, who[v, r0:r1, c0:c1])
        depth[v] = np.where(np.isfinite(zbuf), zbuf, 0.0)
    return depth, who


def make_recon(intr: np.ndarray, ext: np.ndarray, depth: np.ndarray) -> Recon:
    n = len(intr)
    return Recon(
        backbone="vggt",
        intrinsics=intr,
        extrinsics=ext,
        depth=depth,
        depth_conf=np.ones_like(depth),
        world_points=np.zeros((n, H, W, 3)),
        world_points_conf=np.ones_like(depth),
    )


def project(recon: Recon, view: int, x: np.ndarray) -> tuple[np.ndarray, float]:
    ext = recon.extrinsics[view]
    cam = ext[:, :3] @ x + ext[:, 3]
    return (recon.intrinsics[view] @ cam)[:2] / cam[2], float(cam[2])


def lifted_box(
    recon: Recon, view: int, did: str, uv: np.ndarray, half: float, z: float, score: float
) -> LiftedDetection:
    """A box detection with its depth-lifted fallback point (the box centre at depth ``z``)."""
    k, ext = recon.intrinsics[view], recon.extrinsics[view]
    cam = z * (np.linalg.inv(k) @ np.array([uv[0], uv[1], 1.0]))
    xyz = ext[:, :3].T @ (cam - ext[:, 3])
    box = np.array([uv[0] - half, uv[1] - half, uv[0] + half, uv[1] + half])
    return LiftedDetection(
        det=Detection(id=did, frame_id=view, score=score, box_xyxy=box),
        xyz=xyz,
        size=2 * half * z / float(k[0, 0]),
        lift_conf=0.9,
    )


# ------------------------------------------------------------------------------- scenes
@dataclass
class Scene:
    recon: Recon
    lifted: list[LiftedDetection]
    truth: dict[str, int]  # detection id -> object index, FP_ID for false positives
    n_objects: int
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def gt(self) -> int:
        """Objects detected in at least one view (what a perfect associator would count)."""
        return len({o for o in self.truth.values() if o != FP_ID})


def make_scene(
    k: int,
    seed: int = 0,
    n_obj: int = 24,
    obj_size: float = 0.25,
    n_clumps: int = 4,
    clump_size: float = 0.9,
    fp_rate: float = 1.0,
    p_detect: float = 0.92,
    depth_noise: float = 0.01,
) -> Scene:
    """Synthetic scene with k arc cameras; see the module docstring."""
    rng = np.random.default_rng(seed)
    pts: list[np.ndarray] = []
    while len(pts) < n_obj:
        p = rng.uniform([-1.2, -1.0, -0.8], [1.2, 1.2, 0.8])
        if all(np.linalg.norm(p - q) > 2.2 * obj_size for q in pts):
            pts.append(p)
    spheres = [Sphere(p, obj_size, i) for i, p in enumerate(pts)]
    for _ in range(n_clumps):  # in front of the objects as the cameras see them
        c = rng.uniform([-1.0, -2.4, -0.6], [1.0, -1.6, 0.6])
        spheres.append(Sphere(c, clump_size, -1))
    intr, ext = arc_cameras(k)
    depth, who = render(intr, ext, spheres)
    if depth_noise > 0:
        depth = np.where(depth > 0, depth * (1 + rng.normal(0, depth_noise, depth.shape)), 0.0)
    recon = make_recon(intr, ext, depth)
    lifted: list[LiftedDetection] = []
    truth: dict[str, int] = {}
    for v in range(k):
        n_det = 0
        for si, sp in enumerate(spheres[:n_obj]):
            uv, z = project(recon, v, sp.centre)
            half = 0.5 * obj_size * F / z
            if not (half < uv[0] < W - half and half < uv[1] < H - half):
                continue
            if who[v, int(uv[1]), int(uv[0])] != si or rng.random() > p_detect:
                continue  # hidden (another sphere in front) or missed by the detector
            jitter = rng.normal(0, 0.05 * half, 2)
            did = f"{v}:{n_det}"
            lifted.append(lifted_box(recon, v, did, uv + jitter, half, z, 0.85))
            truth[did] = sp.label
            n_det += 1
        for _ in range(rng.poisson(fp_rate)):
            for _try in range(50):  # a FP on a wall / ground / clump pixel, never on an object
                u, w_ = rng.uniform(20, W - 20), rng.uniform(20, H - 20)
                ui, vi = int(u), int(w_)
                z = float(depth[v, vi, ui])
                label = int(who[v, vi, ui])
                if z <= 0 or (0 <= label < n_obj):
                    continue
                half = 0.5 * obj_size * F / z
                did = f"{v}:{n_det}"
                lifted.append(lifted_box(recon, v, did, np.array([u, w_]), half, z, 0.55))
                truth[did] = FP_ID
                n_det += 1
                break
    meta = {"k": k, "seed": seed, "fp_rate": fp_rate, "clumps": n_clumps}
    return Scene(recon, lifted, truth, n_obj, meta)


def save_scene(path: Path, scene: Scene) -> None:
    """Write a scene (recon arrays, boxes, lifted points, truth) to one ``.npz``."""
    lds = scene.lifted
    np.savez_compressed(
        path,
        intrinsics=scene.recon.intrinsics,
        extrinsics=scene.recon.extrinsics,
        depth=scene.recon.depth,
        det_ids=np.array([ld.det.id for ld in lds]),
        frame_ids=np.array([ld.det.frame_id for ld in lds], int),
        boxes=np.array([ld.det.box_xyxy for ld in lds], float).reshape(-1, 4),
        scores=np.array([ld.det.score for ld in lds], float),
        xyz=np.array([ld.xyz for ld in lds], float).reshape(-1, 3),
        sizes=np.array([ld.size or 0.0 for ld in lds], float),
        truth=np.array([scene.truth.get(ld.det.id, FP_ID) for ld in lds], int),
        n_objects=np.array(scene.n_objects),
    )


def load_scene(path: Path) -> Scene:
    """Inverse of ``save_scene``; a real run can be exported in the same layout."""
    z = np.load(path, allow_pickle=False)
    depth = np.asarray(z["depth"], float)
    n, h, w = depth.shape
    recon = Recon(
        backbone="cache",
        intrinsics=np.asarray(z["intrinsics"], float),
        extrinsics=np.asarray(z["extrinsics"], float),
        depth=depth,
        depth_conf=np.ones_like(depth),
        world_points=np.zeros((n, h, w, 3)),
        world_points_conf=np.ones_like(depth),
    )
    lifted, truth = [], {}
    for i, did in enumerate(z["det_ids"].tolist()):
        xyz = np.asarray(z["xyz"][i], float)
        ok = bool(np.all(np.isfinite(xyz)))
        lifted.append(
            LiftedDetection(
                det=Detection(
                    id=str(did),
                    frame_id=int(z["frame_ids"][i]),
                    score=float(z["scores"][i]),
                    box_xyxy=np.asarray(z["boxes"][i], float),
                ),
                xyz=xyz if ok else None,
                size=float(z["sizes"][i]) or None,
                lift_conf=0.9 if ok else 0.0,
                fail_reason=None if ok else "too_few_pixels",
            )
        )
        truth[str(did)] = int(z["truth"][i])
    meta = {"k": n, "seed": -1, "source": str(path)}
    return Scene(recon, lifted, truth, int(z["n_objects"]), meta)


# ------------------------------------------------------------------------------- arms
def build_associator(assoc: str, pregate: bool = False) -> Associator:
    if assoc == "v4":
        return V4Associator(V4Config(use_appearance=False, depth_pregate=pregate))
    if assoc == "v6":
        return V6Associator(V6Config(use_appearance=False, depth_pregate=pregate))
    raise ValueError(f"assoc must be v4 or v6, got {assoc!r}")


ARMS: dict[str, SingletonPruneConfig | None] = {
    "baseline": None,
    "min_views2": SingletonPruneConfig(min_views=2),
    "gated": SingletonPruneConfig(prune_unoccluded_singletons=True),
}


def score_arm(scene: Scene, res: ClusterResult) -> dict[str, Any]:
    pred = len(res.instances)
    pruned = [d for d, r in res.reject_reasons.items() if r == PRUNE_REASON]
    dropped = [d for d, r in res.reject_reasons.items() if r in (PRUNE_REASON, "below_min_views")]
    fp_inst = sum(all(scene.truth.get(m, FP_ID) == FP_ID for m in i.members) for i in res.instances)
    return {
        "gt": scene.gt,
        "pred": pred,
        "err": pred - scene.gt,
        "fp_instances": fp_inst,
        "dropped": len(dropped),
        "dropped_true": sum(scene.truth.get(d, FP_ID) != FP_ID for d in dropped),
        "pruned_gated": len(pruned),
    }


def run_scene(scene: Scene, assoc: str = "v4", with_pregate: bool = False) -> list[dict[str, Any]]:
    base = build_associator(assoc).associate(scene.lifted, scene.recon)
    rows = []
    for arm, cfg in ARMS.items():
        res = base if cfg is None else prune_singletons(base, scene.lifted, scene.recon, None, cfg)
        rows.append({**scene.meta, "arm": arm, **score_arm(scene, res)})
    if with_pregate:
        pre = build_associator(assoc, pregate=True).associate(scene.lifted, scene.recon)
        gated = SingletonPruneConfig(prune_unoccluded_singletons=True)
        res = prune_singletons(pre, scene.lifted, scene.recon, None, gated)
        rows.append({**scene.meta, "arm": "pregate+gated", **score_arm(scene, res)})
    return rows


def summarise(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    keys = sorted({(r["k"], r["arm"]) for r in rows}, key=lambda t: (t[0], list(ARMS).index(t[1])
                  if t[1] in ARMS else len(ARMS)))  # fmt: skip
    for k, arm in keys:
        sel = [r for r in rows if r["k"] == k and r["arm"] == arm]
        gt = float(np.mean([r["gt"] for r in sel]))
        out.append(
            {
                "k": k,
                "arm": arm,
                "n": len(sel),
                "gt": round(gt, 1),
                "mean_err": round(float(np.mean([r["err"] for r in sel])), 2),
                "mae": round(float(np.mean([abs(r["err"]) for r in sel])), 2),
                "mape_pct": round(
                    100 * float(np.mean([abs(r["err"]) / max(r["gt"], 1) for r in sel])), 1
                ),
                "fp_instances": round(float(np.mean([r["fp_instances"] for r in sel])), 2),
                "dropped_true": round(float(np.mean([r["dropped_true"] for r in sel])), 2),
            }
        )
    return out


def _print_table(rows: Sequence[dict[str, Any]]) -> None:
    cols = list(rows[0])
    width = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    print("  ".join(c.rjust(width[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r[c]).rjust(width[c]) for c in cols))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    ap.add_argument("--ks", type=int, nargs="+", default=list(KS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--assoc", choices=("v4", "v6"), default="v4")
    ap.add_argument("--fp-rate", type=float, default=1.0, help="false positives per view")
    ap.add_argument("--clumps", type=int, default=4, help="occluding foliage clumps")
    ap.add_argument("--with-pregate", action="store_true", help="add the pregate+gated arm")
    ap.add_argument("--scene", type=Path, nargs="*", default=[], help="saved .npz scenes")
    ap.add_argument("--out", type=Path, default=None, help="CSV of every run (optional)")
    args = ap.parse_args(argv)

    scenes: list[Scene] = [load_scene(p) for p in args.scene]
    if not scenes:
        scenes = [
            make_scene(k, seed, n_clumps=args.clumps, fp_rate=args.fp_rate)
            for k in args.ks
            for seed in args.seeds
        ]
    rows: list[dict[str, Any]] = []
    for sc in scenes:
        rows.extend(run_scene(sc, args.assoc, args.with_pregate))
        print(f"k={sc.meta['k']} seed={sc.meta['seed']} done", file=sys.stderr, flush=True)
    _print_table(summarise(rows))
    if args.out is not None:
        from countonce.io_atomic import atomic_write_csv

        atomic_write_csv(args.out, rows, fieldnames=list(rows[0]))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
