"""Per-frame detector precision / recall / F1 on Fuji-SfM windows (training trees only).

    PYTHONPATH=. .venv/bin/python -m bench.detector_pr          # GDINO-tiny, untiled, 4 thresholds

Ground truth is the benchmark's *visible* GT (``fuji_core.visible_gt``: in frame, in front of the
window's reconstructed surface, same tolerances), projected into each frame with the aligned
window cameras and scaled to the detector image's pixels. A detection (its box centre) and a GT
apple match when they are within ``MATCH_PX`` (24) detector pixels; matching is one-to-one and
greedy by distance.

Occluded GT: a detection whose nearest in-frame GT apple is *not* visible is ignored (neither TP
nor FP), the same rule ``fuji_core.evaluate_window`` uses for identity labels.

Raw detections come from the pipeline's ``DetectionCache`` (every score kept, so thresholds are
free). Per-frame rows are cached per ``(detector, prompt, threshold, tiling, window)`` under
``runs/fuji_core/cache/detector_pr``; the window part of the key includes the frame range and a
hash of the window's overview poses, so rebuilding an overview invalidates its rows. A side whose
overview fails ``fuji_core.overview_problems`` is refused (its windows would not hold the tree).
Windows need cached reconstructions (a miss reruns VGGT, which needs CUDA).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

MATCH_PX = 24.0  # detector-image pixels (frames are the 3x-downscaled SfM images)
THRESHOLDS = (0.1, 0.15, 0.2, 0.3)
TILINGS = ("off", "640", "960")  # tile size in px (countonce.detect.tiling); "off" = whole frame
TILE_OVERLAP = 0.2
DETECTORS: dict[str, tuple[str, dict[str, Any]]] = {  # label -> (pipeline detector, options)
    "gdino-tiny": ("gdino", {"model_id": "IDEA-Research/grounding-dino-tiny"}),
    "gdino-base": ("gdino", {"model_id": "IDEA-Research/grounding-dino-base"}),
    "owlv2": ("owlv2", {}),
}
#: wall-clock seconds spent in model calls and frames computed, per (detector, tiling) this run
TIMING: dict[tuple[str, str], list[float]] = {}
CSV_PATH = Path("results/detector_pr_fuji_train.csv")
CACHE_DIR = Path("runs/fuji_core/cache/detector_pr")  # per-frame P/R rows
RAW_CACHE_DIR = Path("runs/fuji_core/cache/detector_pr_raw")  # raw detections, all scores
FIELDS = (
    "detector", "prompt", "threshold", "tiling", "tree", "side", "k", "frame",
    "n_det", "n_gt", "tp", "fp", "fn", "ignored", "precision", "recall", "f1",
)  # fmt: skip


@dataclass(frozen=True)
class FrameScore:
    n_det: int
    n_gt: int  # visible GT apples in the frame
    tp: int
    fp: int
    fn: int
    ignored: int  # detections whose nearest in-frame GT is occluded
    precision: float
    recall: float
    f1: float


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """(precision, recall, F1); an empty denominator gives NaN, never a made-up 0 or 1."""
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float("nan")
    return p, r, f


def score_frame(
    det_xy: np.ndarray,
    gt_uv: np.ndarray,
    gt_visible: np.ndarray,
    match_px: float = MATCH_PX,
) -> FrameScore:
    """Score one frame. ``gt_uv`` are all in-frame GT pixels, ``gt_visible`` (bool) their mask."""
    det_xy = np.asarray(det_xy, float).reshape(-1, 2)
    gt_uv = np.asarray(gt_uv, float).reshape(-1, 2)
    vis = np.asarray(gt_visible, bool).reshape(-1)
    if len(vis) != len(gt_uv):
        raise ValueError("gt_uv and gt_visible length mismatch")
    n_det, n_gt = len(det_xy), int(vis.sum())
    if n_det == 0 or len(gt_uv) == 0:
        p, r, f = prf(0, n_det, n_gt)
        return FrameScore(n_det, n_gt, 0, n_det, n_gt, 0, p, r, f)
    dist = np.linalg.norm(det_xy[:, None, :] - gt_uv[None, :, :], axis=2)
    order = np.dstack(np.unravel_index(np.argsort(dist, axis=None, kind="stable"), dist.shape))[0]
    used_d: set[int] = set()
    used_g: set[int] = set()
    tp = ignored = 0
    for i, j in order:
        if dist[i, j] > match_px:
            break
        if i in used_d or j in used_g:
            continue
        used_d.add(int(i))
        used_g.add(int(j))
        if vis[j]:
            tp += 1
        else:
            ignored += 1
    fp = n_det - len(used_d)
    fn = n_gt - tp
    p, r, f = prf(tp, fp, fn)
    return FrameScore(n_det, n_gt, tp, fp, fn, ignored, p, r, f)


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Micro (pooled counts) and macro (mean over frames with a defined value) P/R/F1."""
    tp, fp, fn = (sum(int(r[k]) for r in rows) for k in ("tp", "fp", "fn"))
    mp, mr, mf = prf(tp, fp, fn)
    out = {"frames": float(len(rows)), "tp": tp, "fp": fp, "fn": fn, "P": mp, "R": mr, "F1": mf}
    for name, key in (("P_macro", "precision"), ("R_macro", "recall"), ("F1_macro", "f1")):
        v = [float(r[key]) for r in rows if np.isfinite(float(r[key]))]
        out[name] = float(np.mean(v)) if v else float("nan")
    return out


def render_table(rows: Sequence[dict[str, Any]], thresholds: Sequence[float]) -> str:
    head = "| threshold | frames | TP | FP | FN | P | R | F1 | F1 (frame mean) |"
    lines = [head, "|---|---|---|---|---|---|---|---|---|"]
    for t in thresholds:
        s = summarize([r for r in rows if float(r["threshold"]) == t])
        lines.append(
            f"| {t:g} | {int(s['frames'])} | {s['tp']} | {s['fp']} | {s['fn']} "
            f"| {s['P']:.3f} | {s['R']:.3f} | {s['F1']:.3f} | {s['F1_macro']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def window_id(tree: str, side: str, k: int, start: int, stop: int, gt_ext: np.ndarray) -> str:
    """Cache identity of a window: tree/side/k, its frame range and its overview poses."""
    pose = hashlib.sha256(np.ascontiguousarray(gt_ext, dtype=np.float64).tobytes()).hexdigest()
    return f"{tree}/{side}/k{k}/{start}-{stop}/{pose[:12]}"


def check_sides(scene: Any, ov: dict[str, Any], sides: Sequence[str]) -> None:
    """Refuse sides whose overview fails the a-priori validity gate."""
    from bench import fuji_core as fc

    bad = {s: fc.overview_problems_for_side(scene, ov[s], s) for s in sides}
    bad = {s: p for s, p in bad.items() if p}
    if bad:
        raise SystemExit(
            f"overview fails the validity gate {bad}; rebuild it (run_fuji_core.py overview "
            "--sides <side> --force) or pass --sides with the passing sides only"
        )


def cache_key(detector: str, prompt: str, threshold: float, tiling: str, window: str) -> str:
    blob = json.dumps([detector, prompt, threshold, tiling, window])
    return hashlib.sha256(blob.encode()).hexdigest()[:32]


def _write_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows({k: r[k] for k in FIELDS} for r in rows)


def window_frames(
    paths: Sequence[Path],
    recon: Any,
    gt_ext: np.ndarray,
    gt_xyz: np.ndarray,
    detections: Sequence[Any],
    frame_hw: Sequence[tuple[int, int]],
) -> list[dict[str, Any]]:
    """Per-frame scoring inputs for one window: dets, in-frame GT pixels and the visible mask.

    Returns one dict per view with ``det_xy`` (box centres) and ``gt_uv``/``gt_visible`` in
    detector-image pixels (grid pixels mapped back through the crop).
    Detections must already be thresholded.
    """
    from bench import fuji_core as fc
    from countonce.ingest.frames import grid_pixel_map
    from countonce.recon.align import transform_extrinsics

    sim = fc.align_window(gt_ext, recon.extrinsics)
    reg = fc.registered_views(recon.extrinsics)
    fc.check_alignment(gt_ext[reg], recon.extrinsics[reg], sim)  # same gate as the benchmark
    ext_gt = transform_extrinsics(recon.extrinsics, sim)
    vis = fc.visible_gt(gt_xyz, recon.intrinsics, ext_gt, fc.scaled_depth(recon.depth, sim))
    gh, gw = recon.depth.shape[1:]
    out = []
    for v in range(len(paths)):
        idx, uv, _ = fc._frame_gt(
            gt_xyz, recon.intrinsics[v], ext_gt[v], (gh, gw), fc.GT_MAX_DEPTH_M
        )
        fh, fw = frame_hw[v]
        pm = grid_pixel_map(fw, fh)  # VGGT grid is a centre-cropped, rescaled view of the frame
        scaled = uv[idx] * np.array([pm.sx, pm.sy]) + np.array([pm.ox, pm.oy])
        visible_v = {int(i) for i in vis[v]}
        dets = [d for d in detections if d.frame_id == v and d.box_xyxy is not None]
        out.append(
            {
                "det_xy": np.array(
                    [[(d.box_xyxy[0] + d.box_xyxy[2]) / 2, (d.box_xyxy[1] + d.box_xyxy[3]) / 2]
                     for d in dets]
                ).reshape(-1, 2),
                "gt_uv": scaled,
                "gt_visible": np.array([int(i) in visible_v for i in idx], bool),
            }
        )  # fmt: skip
    return out


def _cpu_safe_cache_keys() -> None:
    """Let the VGGT wrapper be built without CUDA so cached reconstructions can be looked up.

    The recon cache key includes the autocast dtype, picked from the GPU's capability. The cached
    windows were made on an sm>=8 GPU (bf16), so use that when no GPU is visible. A cache miss
    still fails when the weights load.
    """
    import torch

    if torch.cuda.is_available():
        return
    import countonce.recon.vggt as vggt

    vggt.pick_autocast_dtype = lambda: torch.bfloat16


def run_harness(
    *,
    detector: str = "gdino-tiny",
    prompt: str = "apple",
    thresholds: Sequence[float] = THRESHOLDS,
    tiling: str = "off",
    ks: Sequence[int] = (10,),
    out_csv: Path = CSV_PATH,
    split: str = "val",
    sides: Sequence[str] = ("east", "west"),
) -> list[dict[str, Any]]:
    """Score every frame of the training-tree windows at each threshold; returns the CSV rows."""
    if tiling not in TILINGS:
        raise SystemExit(f"tiling {tiling!r} is not supported (supported: {TILINGS})")
    if detector not in DETECTORS:
        raise SystemExit(f"detector {detector!r} unknown (supported: {sorted(DETECTORS)})")
    if split != "val":
        raise SystemExit("detector tuning runs on the training split only (--split val)")
    from PIL import Image

    from bench import fuji_core as fc
    from bench.datasets.fuji_sfm import load_fuji_sfm
    from countonce.detect.base import FakeDetector
    from countonce.detect.cache import CachedDetector, DetectionCache
    from countonce.pipeline import build_detector, build_reconstructor, run
    from countonce.recon.chunked import ChunkAlignmentError
    from countonce.types import Frame
    from scripts.run_fuji_core import PROMPT, WORK, _window, base_config, load_recon

    if prompt != PROMPT:
        raise SystemExit(f"prompt {prompt!r}: the cached windows use {PROMPT!r}")
    scene = load_fuji_sfm("data/fuji_sfm", validate=False)
    imgs = fc.prepare_images(scene, WORK / "img")
    ov = {s: json.loads((WORK / f"overview_{s}.json").read_text()) for s in sides}
    check_sides(scene, ov, sides)
    _cpu_safe_cache_keys()
    failed: dict[str, str] = {}
    floor = min(thresholds)
    kind, opts = DETECTORS[detector]
    cfg0 = base_config(detector=kind, score_threshold=floor, detector_options=dict(opts))
    inner = build_detector(cfg0)
    det: Any = inner
    if tiling != "off":
        from countonce.detect.tiling import TiledDetector

        det = TiledDetector(inner, tile_size=int(tiling), tile_overlap=TILE_OVERLAP)
    label = detector
    rec = build_reconstructor(cfg0)  # lazy: weights load only on a recon cache miss
    rows: list[dict[str, Any]] = []
    for k in ks:
        for tree in scene.trees["training"]:
            for side in sides:
                start, stop, paths, gt_ext = _window(scene, imgs, ov, side, tree, k)
                window = f"{tree}/{side}/k{k}"
                wid = window_id(tree, side, k, start, stop, gt_ext)
                keys = {t: cache_key(label, prompt, t, tiling, wid) for t in thresholds}
                cached = {t: CACHE_DIR / f"{keys[t]}.json" for t in thresholds}
                if all(p.exists() for p in cached.values()):
                    for p in cached.values():
                        rows.extend(json.loads(p.read_text()))
                    print(window, "cached", flush=True)
                    continue
                cfg = base_config(detector=kind, score_threshold=floor, assoc="v1")
                # the recon cache key does not depend on the detector, so a no-op one suffices
                res = run(paths, prompt, cfg, detector=FakeDetector(), reconstructor=rec,
                          export=False)  # fmt: skip
                recon = load_recon(cfg, res.recon_cache_key or "")
                hw: list[tuple[int, int]] = []
                frames: list[Frame] = []
                for v, p in enumerate(paths):
                    with Image.open(p) as im:
                        w, h = im.size
                    hw.append((h, w))
                    frames.append(Frame(v, p, w, h, hashlib.sha256(p.read_bytes()).hexdigest()))
                cdet = CachedDetector(det, DetectionCache(RAW_CACHE_DIR / f"{label}__{tiling}"))
                if hasattr(inner, "_load"):
                    inner._load()  # keep model load out of the per-frame timing (no-op if loaded)
                t0 = time.perf_counter()
                raw = cdet.detect(frames, prompt)
                if cdet.misses:
                    tm = TIMING.setdefault((label, tiling), [0.0, 0.0])
                    tm[0] += time.perf_counter() - t0
                    tm[1] += cdet.misses
                print(window, f"detections: {cdet.hits} cached, {cdet.misses} computed", flush=True)
                for t in thresholds:
                    kept = [d for d in raw if d.score >= t]
                    try:
                        wframes = window_frames(paths, recon, gt_ext, scene.gt_xyz, kept, hw)
                    except (fc.AlignmentError, ChunkAlignmentError) as e:
                        failed[window] = f"{type(e).__name__}: {e}"
                        break
                    wrows = []
                    for v, fr in enumerate(wframes):
                        s = asdict(score_frame(fr["det_xy"], fr["gt_uv"], fr["gt_visible"]))
                        wrows.append(
                            {"detector": label, "prompt": prompt, "threshold": t,
                             "tiling": tiling, "tree": tree, "side": side, "k": k, "frame": v,
                             **s}
                        )  # fmt: skip
                    cached[t].parent.mkdir(parents=True, exist_ok=True)
                    cached[t].write_text(json.dumps(wrows))
                    rows.extend(wrows)
                print(window, "FAILED " + failed[window] if window in failed else "scored",
                      flush=True)  # fmt: skip
    _write_csv(rows, out_csv)
    if failed:
        print(f"{len(failed)} window(s) failed the alignment gate and are excluded:")
        for fw, why in failed.items():
            print(f"  {fw}: {why}")
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--detector", default="gdino-tiny", choices=sorted(DETECTORS))
    ap.add_argument("--prompt", default="apple")
    ap.add_argument("--thresholds", type=float, nargs="+", default=list(THRESHOLDS))
    ap.add_argument("--tiling", default="off")
    ap.add_argument("--ks", type=int, nargs="+", default=[10])
    ap.add_argument("--split", default="val", help="training trees only")
    ap.add_argument("--sides", nargs="+", default=["east", "west"], choices=["east", "west"])
    ap.add_argument("--out", type=Path, default=CSV_PATH)
    a = ap.parse_args(argv)
    rows = run_harness(
        detector=a.detector, prompt=a.prompt, thresholds=a.thresholds, tiling=a.tiling,
        ks=a.ks, out_csv=a.out, split=a.split, sides=a.sides,
    )  # fmt: skip
    print(render_table(rows, a.thresholds))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
