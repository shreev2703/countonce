# ruff: noqa: E501
"""SC2: why does CountOnce v2 collapse at k=20 on the synthetic FruitNeRF trees?

Runs the real pipeline pieces (cached GroundingDINO detections, VGGT, ``lift_detections``,
``V2Associator`` at the default merge_k) on the same view samples as the Pivot A sweep, under:

* ``a_vggt``         VGGT cameras + VGGT depth (what the sweep ran)
* ``b_truepose``     true cameras (and intrinsics) + VGGT depth rescaled to true units by the
                     Sim(3) fit of VGGT's camera centres to the true ones
* ``c_proxydepth``  true cameras + sphere depth on fruit pixels (stand-in for true depth)
* ``a_chunk10`` / ``a_res336`` (k >= 10 only)  VGGT with 10-frame chunks / a 336 px input tier

True depth (a hypothetical ``c_truedepth``) is **not run**: the Zenodo extract ships no depth maps
and no meshes (see ``bench.k20_truth``). Identities come from true-pose mask voting, validated
against the known fruit count. Everything written is measured here, nothing is copied in.

    .venv/bin/python -m bench.k20_diagnosis --out results/k20_diagnosis
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from bench.k20_truth import GT_COUNT, TrueScene, cached_fruits, load_true_scene
from countonce.lift import compute_scene_scale, lift_detections
from countonce.merge.match import V2Associator, V2Config
from countonce.recon.adapter import unproject_depth
from countonce.recon.align import (
    align_by_poses,
    camera_centers,
    rotation_angles_deg,
    transform_extrinsics,
)
from countonce.types import Detection, Frame, LiftedDetection, Recon

KS = (3, 5, 10, 20)
SAMPLES = (("random0", 0), ("random1", 1), ("random2", 2), ("even", None))
RES_BINS = np.concatenate([np.linspace(0, 4, 81), [np.inf]])  # normalised residual (x box size)
ROW_FIELDS = [
    "scene", "condition", "k", "sample", "input_hw", "vggt_input_px", "n_chunks", "chunk_size",
    "peak_vram_mb", "n_det", "n_lifted", "n_instances", "n_merges", "merges_true", "merges_false",
    "merges_fp", "n_labelled_det", "n_gt_visible", "split_excess", "impure_instances",
    "fp_instances", "pred", "gt_total", "pred_over_visible", "scene_scale_recon",
    "scene_scale_true", "sim3_scale", "gate_norm", "gate_px", "merge_radius_recon_units",
    "merge_radius_m", "fruit_diam_m", "median_nn_gap_m", "gate_over_nn_gap", "cam_rot_err_deg",
    "cam_center_err_m", "lift_err_median_m", "lift_err_over_diam", "match_pairs", "nonmatch_pairs",
    "match_visible_rate", "match_resid_p50", "match_resid_p90", "match_within_gate",
    "nonmatch_resid_p10", "nonmatch_resid_p50", "nonmatch_within_gate", "wall_s",
]  # fmt: skip
HIST_FIELDS = ["scene", "condition", "k", "kind", "bin_lo", "bin_hi", "count"]


# ------------------------------------------------------------------------------------ inputs
def pick_views(names: list[str], k: int, seed: int | None) -> list[int]:
    """Indices into the sorted shipped images; the sweep's ``sample_frames`` with base seed 0."""
    from countonce.ingest.frames import sample_frames

    paths = [Path(n) for n in names]
    chosen = sample_frames(paths, k, None if seed is None else seed)
    pos = {p: i for i, p in enumerate(paths)}
    return [pos[p] for p in chosen]


def label_detections(
    dets: list[Detection], ts: TrueScene, view_of: dict[int, int], fruits: np.ndarray,
    radius_m: float,
) -> dict[str, int]:  # fmt: skip
    """True fruit id per detection id (-1: no visible true fruit under the box)."""
    out: dict[str, int] = {}
    for d in dets:
        v = view_of[d.frame_id]
        e, k = ts.ext[v], ts.K[v]
        cam = fruits @ e[:, :3].T + e[:, 3]
        z = cam[:, 2]
        u = cam[:, 0] * k[0, 0] / z + k[0, 2]
        w = cam[:, 1] * k[1, 1] / z + k[1, 2]
        x0, y0, x1, y1 = (float(a) for a in d.box_xyxy)  # type: ignore[union-attr]
        size = max(x1 - x0, y1 - y0)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        inside = (u >= x0) & (u <= x1) & (w >= y0) & (w <= y1) & (z > 0.1)
        best, best_d = -1, 1e9
        for j in np.nonzero(inside)[0]:
            rpx = radius_m * k[0, 0] / z[j]
            if not 0.4 <= size / max(2 * rpx, 1e-6) <= 3.5:
                continue
            win = int(max(3, 0.5 * rpx))
            ui, wi = int(round(u[j])), int(round(w[j]))
            m = ts.masks[v][max(wi - win, 0) : wi + win + 1, max(ui - win, 0) : ui + win + 1]
            if not m.any():
                continue  # centre is hidden behind foliage in this view
            dist = float(np.hypot(u[j] - cx, w[j] - cy)) / max(size, 1.0)
            if dist < best_d:
                best, best_d = int(j), dist
        out[d.id] = best
    return out


# ---------------------------------------------------------------------------------- geometry
def true_recon(vggt: Recon, ts: TrueScene, views: list[int]) -> tuple[Recon, Any]:
    """True cameras + VGGT depth rescaled to true units (Sim(3) fit on camera centres)."""
    ext_t = ts.ext[views]
    sim = align_by_poses(vggt.extrinsics, ext_t)  # VGGT world -> true world
    h, w = vggt.depth.shape[1:]
    sx, sy = w / ts.size, h / ts.size
    k = np.stack([np.diag([sx, sy, 1.0]) @ ts.K[v] for v in views])
    depth = (vggt.depth * sim.s).astype(np.float32)
    wp = unproject_depth(depth.astype(np.float64), k, ext_t).astype(np.float32)
    bad = ~np.isfinite(wp).all(-1)
    wp[bad] = 0.0
    conf = np.where(bad, 0.0, vggt.world_points_conf).astype(np.float32)
    rec = replace(
        vggt, intrinsics=k, extrinsics=ext_t, depth=depth, world_points=wp, world_points_conf=conf
    )
    return rec, sim


def proxy_depth_recon(
    brec: Recon, ts: TrueScene, views: list[int], fruits: np.ndarray, radius_m: float
) -> Recon:
    """(c') True cameras + depth whose fruit pixels come from spheres at the voted true centres.

    A stand-in for true depth (none ships): inside each fruit's projected disc, on pixels the
    binary mask marks as fruit, depth is the sphere surface; everywhere else it stays VGGT depth
    (true scale). Not a ground truth: sphere radius and centres are from mask voting (~1-2 cm).
    """
    n, h, w = brec.depth.shape
    s = h / ts.size
    depth = brec.depth.copy()
    for i, v in enumerate(views):
        e, k = brec.extrinsics[i], brec.intrinsics[i]
        cam = fruits @ e[:, :3].T + e[:, 3]
        z = cam[:, 2]
        uv = (cam @ k.T)[:, :2] / np.maximum(z, 1e-9)[:, None]
        mask = np.array(
            __import__("PIL.Image", fromlist=["Image"]).fromarray(ts.masks[v]).resize((w, h), 0)
        )
        best = np.full((h, w), np.inf)
        for j in np.nonzero(z > 0.1)[0]:
            rpx = radius_m * k[0, 0] / z[j]
            u0, u1 = int(max(uv[j, 0] - rpx - 1, 0)), int(min(uv[j, 0] + rpx + 2, w))
            v0, v1 = int(max(uv[j, 1] - rpx - 1, 0)), int(min(uv[j, 1] + rpx + 2, h))
            if u1 <= u0 or v1 <= v0:
                continue
            yy, xx = np.mgrid[v0:v1, u0:u1]
            rho2 = ((xx + 0.5 - uv[j, 0]) ** 2 + (yy + 0.5 - uv[j, 1]) ** 2) * (z[j] / k[0, 0]) ** 2
            inside = rho2 < radius_m**2
            zz = z[j] - np.sqrt(np.maximum(radius_m**2 - rho2, 0.0))
            cur = best[v0:v1, u0:u1]
            upd = inside & mask[v0:v1, u0:u1] & (zz < cur)
            cur[upd] = zz[upd]
        sel = np.isfinite(best)
        depth[i][sel] = best[sel].astype(np.float32)
    wp = unproject_depth(depth.astype(np.float64), brec.intrinsics, brec.extrinsics)
    wp = wp.astype(np.float32)
    bad = ~np.isfinite(wp).all(-1)
    wp[bad] = 0.0
    del s
    return replace(brec, depth=depth, world_points=wp)


def pairwise_residuals(
    ld: list[LiftedDetection], rec: Recon, labels: dict[str, int], depth_tol: float
) -> dict[str, np.ndarray]:
    """v2's cost (reprojection error / target box size) for every ordered cross-view pair that
    passes v2's own visibility test, split by true identity."""
    ok = [x for x in ld if x.ok and x.det.box_xyxy is not None]
    xyz = np.stack([np.asarray(x.xyz) for x in ok])
    size = np.array([x.size if x.size and x.size > 0 else 1.0 for x in ok])
    fid = np.array([x.det.frame_id for x in ok])
    lab = np.array([labels[x.det.id] for x in ok])
    box = np.stack([np.asarray(x.det.box_xyxy, float) for x in ok])
    ctr = (box[:, :2] + box[:, 2:]) / 2
    bsz = np.maximum(box[:, 2] - box[:, 0], box[:, 3] - box[:, 1])
    h, w = rec.depth.shape[1:]
    res: dict[str, list[np.ndarray]] = defaultdict(list)
    n_true_pairs = 0
    for v in sorted(set(fid.tolist())):
        tgt = np.nonzero(fid == v)[0]
        src = np.nonzero(fid != v)[0]
        if not len(tgt) or not len(src):
            continue
        e, kk = rec.extrinsics[v], rec.intrinsics[v]
        cam = xyz[src] @ e[:, :3].T + e[:, 3]
        z = cam[:, 2]
        uv = (cam @ kk.T)[:, :2] / np.maximum(z, 1e-9)[:, None]
        inimg = (z > 1e-9) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        d = np.full(len(src), np.nan)
        ii = np.nonzero(inimg)[0]
        d[ii] = rec.depth[v, uv[ii, 1].astype(int), uv[ii, 0].astype(int)]
        occl = np.isfinite(d) & (d > 0) & (np.abs(z - d) > depth_tol * np.maximum(size[src], 1e-9))
        vis = inimg & ~occl
        # detections live in frame pixels; the recon grid is a uniform rescale (square frames)
        s = w / 1024.0
        err = np.linalg.norm(uv[:, None, :] / s - ctr[tgt][None], axis=2)  # (src, tgt)
        rn = err / np.maximum(bsz[tgt][None], 1.0)
        same = (lab[src][:, None] == lab[tgt][None]) & (lab[src][:, None] >= 0)
        diff = (
            (lab[src][:, None] != lab[tgt][None]) & (lab[src][:, None] >= 0) & (lab[tgt][None] >= 0)
        )
        n_true_pairs += int(same.sum())
        res["match_vis"].append(rn[same & vis[:, None]])
        res["nonmatch"].append(rn[diff & vis[:, None]])
        res["n_match_all"].append(np.array([same.sum()]))
    cat = {k: np.concatenate(v) if v else np.zeros(0) for k, v in res.items()}
    cat["n_match_all"] = np.array([n_true_pairs])
    return cat


def instance_stats(
    inst_members: list[list[str]], labels: dict[str, int]
) -> dict[str, int]:  # fmt: skip
    t = f = fp = impure = 0
    per_gt: dict[int, set[int]] = defaultdict(set)
    fp_inst = 0
    for i, mem in enumerate(inst_members):
        labs = [labels[m] for m in mem]
        known = [x for x in labs if x >= 0]
        if not known:
            fp_inst += 1
            fp += max(len(mem) - 1, 0)
            continue
        vals, cnt = np.unique(known, return_counts=True)
        top = int(np.max(cnt))
        t += top - 1
        f += len(known) - top
        fp += len(labs) - len(known)
        impure += int(len(vals) > 1)
        for g in vals:
            per_gt[int(g)].add(i)
    return {
        "merges_true": t, "merges_false": f, "merges_fp": fp, "impure": impure,
        "fp_instances": fp_inst, "split_excess": sum(len(s) - 1 for s in per_gt.values()),
        "n_gt_visible": len(per_gt),
    }  # fmt: skip


def q(x: np.ndarray, p: float) -> float:
    return float(np.percentile(x, p)) if len(x) else float("nan")


# ------------------------------------------------------------------------------------- driver
def build_tools(cache_dir: Path) -> tuple[Any, Any]:
    from countonce.config import Config
    from countonce.detect.cache import CachedDetector, DetectionCache
    from countonce.optim import wrap_detector
    from countonce.pipeline import build_detector
    from countonce.storage.factory import cache_kwargs

    conf = Config(assoc="v2", backbone="vggt", cache_dir=cache_dir)
    det = CachedDetector(
        wrap_detector(build_detector(conf), conf),
        DetectionCache(Path(cache_dir) / "detect", **cache_kwargs("detect")),
    )
    return conf, det


def run_vggt(paths: list[Path], input_size: int, chunk: int | None) -> tuple[Recon, dict[str, Any]]:
    import torch

    from countonce.pipeline import make_frames
    from countonce.recon.adapter import load_method
    from countonce.recon.chunked import ChunkedReconstructor

    rec = load_method("vggt", input_size=input_size, raise_on_oom=True)
    frames = make_frames(paths, getattr(rec, "preprocess_mode", None))
    r: Any = rec
    n_chunks = 1
    if chunk is not None and len(frames) > chunk:
        r = ChunkedReconstructor(rec, chunk, 4, "chain")
        n_chunks = int(np.ceil((len(frames) - 4) / (chunk - 4)))
    torch.cuda.reset_peak_memory_stats()
    out = r.reconstruct(frames)
    peak = max(float(out.peak_vram_mb), torch.cuda.max_memory_allocated() / 2**20)
    return out, {"frames": frames, "n_chunks": n_chunks, "peak": peak}


def evaluate(
    cond: str, rec: Recon, dets: list[Detection], frames: list[Frame], labels: dict[str, int],
    sim: Any, ts: TrueScene, views: list[int], fruits: np.ndarray, meta: dict[str, Any],
    diam_m: float, nn_gap: float, scene: str, hist: dict[tuple[str, int, str], np.ndarray],
    k: int, sample: str, extra: dict[str, Any],
) -> dict[str, Any]:  # fmt: skip
    t0 = time.perf_counter()
    fmap = {f.id: f for f in frames}
    lifted = lift_detections(dets, rec, fmap)
    v2cfg = V2Config(hallucination="downweight")  # = pipeline default at merge_k (gate 0.5)
    res = V2Associator(v2cfg).associate(lifted, rec, fmap)
    n_ok = sum(1 for x in lifted if x.ok)
    inst = [list(i.members) for i in res.instances]
    st = instance_stats(inst, labels)
    pr = pairwise_residuals(lifted, rec, labels, v2cfg.depth_tol)
    gate = v2cfg.max_reproj_norm
    ok = [x for x in lifted if x.ok]
    box_px = float(
        np.median(
            [
                max(x.det.box_xyxy[2] - x.det.box_xyxy[0], x.det.box_xyxy[3] - x.det.box_xyxy[1])  # type: ignore[index]  # noqa: E501
                for x in ok
            ]
        )
    )
    zmed = float(
        np.median(
            [
                (
                    rec.extrinsics[x.det.frame_id, 2, :3] @ np.asarray(x.xyz)
                    + rec.extrinsics[x.det.frame_id, 2, 3]
                )
                for x in ok
            ]
        )
    )  # noqa: E501
    foc = float(np.mean(rec.intrinsics[:, 0, 0])) * 1024.0 / rec.depth.shape[2]  # frame-px focal
    rad_units = gate * box_px * zmed / foc  # 3D radius (recon units) of the v2 reprojection gate
    to_m = sim.s if cond.startswith("a_") else 1.0  # recon units -> metres
    # camera accuracy of the recon in true units
    ext_in_true = (
        transform_extrinsics(meta["vggt_ext"], sim) if cond.startswith("a_") else rec.extrinsics
    )  # noqa: E501
    rot_err = rotation_angles_deg(ext_in_true[:, :3, :3], ts.ext[views][:, :3, :3])
    cen_err = np.linalg.norm(camera_centers(ext_in_true) - camera_centers(ts.ext[views]), axis=1)
    # lifted position error vs the labelled true fruit, in true units
    errs = []
    for x in ok:
        g = labels[x.det.id]
        if g >= 0:
            p = sim.apply(np.asarray(x.xyz)) if cond.startswith("a_") else np.asarray(x.xyz)
            errs.append(float(np.linalg.norm(p - fruits[g])))
    le = float(np.median(errs)) if errs else float("nan")
    mt = pr["match_vis"]
    nm = pr["nonmatch"]
    for kind, arr in (("match", mt), ("nonmatch", nm)):
        h = np.histogram(arr, bins=RES_BINS)[0]
        hist[(cond, k, kind)] = hist.get((cond, k, kind), 0) + h
    n_lab = sum(1 for x in dets if labels[x.id] >= 0)
    h, w = rec.depth.shape[1:]
    return {
        "scene": scene, "condition": cond, "k": k, "sample": sample, "input_hw": f"{h}x{w}",
        "vggt_input_px": extra["input_px"], "n_chunks": meta["n_chunks"],
        "chunk_size": extra["chunk"] or "", "peak_vram_mb": round(meta["peak"], 1),
        "n_det": len(dets), "n_lifted": n_ok, "n_instances": len(res.instances),
        "n_merges": n_ok - len(res.instances), "merges_true": st["merges_true"],
        "merges_false": st["merges_false"], "merges_fp": st["merges_fp"],
        "n_labelled_det": n_lab, "n_gt_visible": st["n_gt_visible"],
        "split_excess": st["split_excess"], "impure_instances": st["impure"],
        "fp_instances": st["fp_instances"], "pred": len(res.instances), "gt_total": GT_COUNT[scene],
        "pred_over_visible": round(len(res.instances) / max(st["n_gt_visible"], 1), 3),
        "scene_scale_recon": round(compute_scene_scale(rec), 4),
        "scene_scale_true": round(float(np.median(np.linalg.norm(camera_centers(ts.ext[views]) - fruits.mean(0), axis=1))), 4),  # noqa: E501
        "sim3_scale": round(sim.s, 5), "gate_norm": gate, "gate_px": round(gate * box_px, 2),
        "merge_radius_recon_units": round(rad_units, 5), "merge_radius_m": round(rad_units * to_m, 5),  # noqa: E501
        "fruit_diam_m": round(diam_m, 4), "median_nn_gap_m": round(nn_gap, 4),
        "gate_over_nn_gap": round(rad_units * to_m / nn_gap, 3),
        "cam_rot_err_deg": round(float(np.median(rot_err)), 3),
        "cam_center_err_m": round(float(np.median(cen_err)), 4),
        "lift_err_median_m": round(le, 4), "lift_err_over_diam": round(le / diam_m, 3),
        "match_pairs": int(pr["n_match_all"][0]), "nonmatch_pairs": len(nm),
        "match_visible_rate": round(len(mt) / max(int(pr["n_match_all"][0]), 1), 3),
        "match_resid_p50": round(q(mt, 50), 3), "match_resid_p90": round(q(mt, 90), 3),
        "match_within_gate": round(float((mt <= gate).mean()), 3) if len(mt) else float("nan"),
        "nonmatch_resid_p10": round(q(nm, 10), 3), "nonmatch_resid_p50": round(q(nm, 50), 3),
        "nonmatch_within_gate": round(float((nm <= gate).mean()), 4) if len(nm) else float("nan"),
        "wall_s": round(time.perf_counter() - t0, 2),
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("results/k20_diagnosis"))
    ap.add_argument("--scene", default="apple")
    ap.add_argument("--cache-dir", type=Path, default=Path("results/cache"))
    ap.add_argument("--ks", type=int, nargs="*", default=list(KS))
    ap.add_argument("--no-extra", action="store_true", help="skip the chunk/resolution arms")
    a = ap.parse_args(argv)
    out: Path = a.out
    out.mkdir(parents=True, exist_ok=True)

    ts = load_true_scene(a.scene)
    fruits = cached_fruits(a.scene, out)
    from scipy.spatial import cKDTree

    nn = cKDTree(fruits).query(fruits, k=2)[0][:, 1]
    nn_gap = float(np.median(nn))
    vol = np.load(out / f"gt_fruits_{a.scene}.npz")["blob_volume"]
    diam_m = float((6 * np.median(vol) / np.pi) ** (1 / 3))
    radius_m = diam_m / 2
    print(
        f"true fruits recovered {len(fruits)} (known {GT_COUNT[a.scene]}); diam {diam_m:.3f}, nn {nn_gap:.3f}"
    )  # noqa: E501
    conf, detector = build_tools(a.out.parent / "cache" if False else a.cache_dir)
    from countonce.detect.base import filter_by_score, nms_per_frame

    rows: list[dict[str, Any]] = []
    hist: dict[tuple[str, int, str], np.ndarray] = {}
    names = [Path(n).name for n in ts.names]
    for k in a.ks:
        for sname, sseed in SAMPLES:
            views = pick_views(names, k, sseed)
            paths = [ts.dir / "images" / names[v] for v in views]
            arms: list[tuple[str, int, int | None]] = [("a_vggt", 518, None)]
            if not a.no_extra and k >= 10:
                arms += [("a_chunk10", 518, 10), ("a_res336", 336, None)]
            for arm, px, chunk in arms:
                t = time.perf_counter()
                rec, meta = run_vggt(paths, px, chunk)
                frames = meta["frames"]
                raw = detector.detect(frames, "apple")
                dets = filter_by_score(nms_per_frame(raw, conf.nms_iou), conf.score_threshold)
                view_of = {f.id: views[i] for i, f in enumerate(frames)}
                labels = label_detections(dets, ts, view_of, fruits, radius_m)
                sim = align_by_poses(rec.extrinsics, ts.ext[views])
                meta["vggt_ext"] = rec.extrinsics
                extra = {"input_px": px, "chunk": chunk}
                rows.append(evaluate(arm, rec, dets, frames, labels, sim, ts, views, fruits,
                                     meta, diam_m, nn_gap, a.scene, hist, k, sname, extra))  # fmt: skip
                if arm == "a_vggt":
                    brec, bsim = true_recon(rec, ts, views)
                    rows.append(evaluate("b_truepose", brec, dets, frames, labels, bsim, ts, views,
                                         fruits, meta, diam_m, nn_gap, a.scene, hist, k, sname, extra))  # fmt: skip
                    crec = proxy_depth_recon(brec, ts, views, fruits, radius_m)
                    rows.append(evaluate("c_proxydepth", crec, dets, frames, labels, bsim, ts, views,
                                         fruits, meta, diam_m, nn_gap, a.scene, hist, k, sname, extra))  # fmt: skip
                r = rows[-1]
                print(
                    f"k={k} {sname:8s} {arm:9s} pred={r['pred']} ({time.perf_counter() - t:.0f}s)",
                    flush=True,
                )  # noqa: E501
                _write(out, rows, hist, a.scene)
    _write(out, rows, hist, a.scene)
    return 0


def _write(out: Path, rows: list[dict[str, Any]], hist: dict[Any, np.ndarray], scene: str) -> None:
    with (out / "runs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ROW_FIELDS)
        w.writeheader()
        w.writerows(rows)
    with (out / "residual_hist.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=HIST_FIELDS)
        w.writeheader()
        for (cond, k, kind), h in sorted(hist.items()):
            for i, c in enumerate(h):
                w.writerow({"scene": scene, "condition": cond, "k": k, "kind": kind,
                            "bin_lo": RES_BINS[i], "bin_hi": RES_BINS[i + 1], "count": int(c)})  # fmt: skip


if __name__ == "__main__":
    raise SystemExit(main())
