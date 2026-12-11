"""Oracle-detector degradation harness (Pivot A, P4).

Start from a 100% oracle detector (GT objects projected into every photo, visibility-checked, see
``bench.failure_sources.oracle_detections``) and degrade it on a grid of ``drop_rate`` (a fraction
of true detections is removed) x ``fp_rate`` (spurious boxes added, as a fraction of the oracle
detection count). Every method then sees the **same** degraded detection list:

* ``v2_drop`` / ``v2_downweight``: CountOnce v2 association with ``hallucination: drop`` or
  ``downweight`` on the lifted detections,
* ``max`` / ``sum``: the per-image count baselines on the degraded boxes,
* ``tracking``: ByteTrack unique ids over the frames in view order.

Degradation is nested and seeded: a detection dropped at rate r is also dropped at any higher
rate, and the spurious pool at fp rate f is a prefix of the pool at any higher rate, so the grid
varies one thing at a time and is reproducible. Rows carry an ``input_hash`` per cell.

Any :class:`~bench.failure_sources.SceneBundle` works (``synth_bundle``, the tiny scene, or a
FruitNeRF bundle with exact masks/boxes); this module does not read ``data/fruitnerf`` itself.
"""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bench.baselines import max_baseline, sum_baseline
from bench.baselines.tracking import count_unique_tracks
from bench.failure_sources import SceneBundle, oracle_detections
from countonce.lift import lift_detections
from countonce.merge.match import V2Associator, V2Config
from countonce.types import Detection

ORACLE_GRID = 640  # full image size: exact lifts; the 64 px stand-in grid is too coarse
DROP_RATES = (0.0, 0.1, 0.25, 0.5)
FP_RATES = (0.0, 0.1, 0.25, 0.5)
METHODS = ("v2_drop", "v2_downweight", "max", "sum", "tracking")
FIELDS = [
    "scene", "drop_rate", "fp_rate", "seed", "method", "pred", "gt", "abs_err", "signed_err",
    "n_detections", "n_lift_failed", "input_hash",
]  # fmt: skip


@dataclass
class Degraded:
    dets: list[Detection]
    n_oracle: int
    n_dropped: int
    n_spurious: int


def degrade(
    dets: Sequence[Detection],
    frames: Mapping[int, Any],
    drop_rate: float,
    fp_rate: float,
    seed: int = 0,
) -> Degraded:
    """Drop ``drop_rate`` of ``dets`` and add ``round(fp_rate * len(dets))`` spurious boxes."""
    if not (0.0 <= drop_rate <= 1.0 and fp_rate >= 0.0):
        raise ValueError("drop_rate must be in [0, 1] and fp_rate >= 0")
    n = len(dets)
    rng = np.random.default_rng(seed)
    u = rng.random(n)  # one draw per detection: nested across drop rates
    kept = [d for d, x in zip(dets, u, strict=True) if x >= drop_rate]
    n_fp = round(fp_rate * n)
    fids = sorted(frames)
    widths = [
        max(float(d.box_xyxy[2] - d.box_xyxy[0]), 1.0) for d in dets if d.box_xyxy is not None
    ]
    size = float(np.median(widths)) if n else 16.0
    # The pool is drawn for the largest possible n_fp so smaller rates use a prefix of it.
    pool_n = max(n_fp, n)
    pool_f = rng.integers(0, max(len(fids), 1), size=pool_n)
    pool_xy = rng.random((pool_n, 2))
    pool_s = rng.uniform(0.3, 0.9, size=pool_n)
    counts: dict[int, int] = defaultdict(int)
    for d in dets:
        counts[d.frame_id] = max(counts[d.frame_id], int(d.id.rsplit(":", 1)[-1]) + 1)
    spurious: list[Detection] = []
    for i in range(n_fp):
        fid = fids[int(pool_f[i])]
        fr = frames[fid]
        cx, cy = pool_xy[i, 0] * fr.width, pool_xy[i, 1] * fr.height
        k = counts[fid]
        counts[fid] += 1
        spurious.append(
            Detection(
                id=Detection.make_id(fid, k),
                frame_id=fid,
                score=float(pool_s[i]),
                box_xyxy=np.array([cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2]),
            )
        )
    out = sorted(kept + spurious, key=lambda d: (d.frame_id, d.id))
    return Degraded(out, n, n - len(kept), n_fp)


def _hash(dets: Sequence[Detection]) -> str:
    h = hashlib.sha256()
    for d in dets:
        h.update(d.id.encode())
        h.update(np.ascontiguousarray(d.box_xyxy, dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


def method_counts(
    b: SceneBundle,
    dets: Sequence[Detection],
    geometry: str = "estimated",
    v2_params: Mapping[str, Any] | None = None,
) -> tuple[dict[str, float], int]:
    """Every method's count on one detection list; also the number of failed lifts."""
    recon = b.oracle_recon if geometry == "oracle" else b.estimated_recon
    lifted = lift_detections(list(dets), recon, b.frames, **b.lift_kw)
    out: dict[str, float] = {}
    for name, mode in (("v2_drop", "drop"), ("v2_downweight", "downweight")):
        res = V2Associator(V2Config(**{**(v2_params or {}), "hallucination": mode})).associate(
            lifted, recon, b.frames
        )
        out[name] = float(len(res.instances))
    fids = sorted(b.frames)
    per_frame = [float(sum(1 for d in dets if d.frame_id == f)) for f in fids]
    out["max"] = max_baseline(per_frame)
    out["sum"] = sum_baseline(per_frame)
    tracks = [
        (
            np.array([d.box_xyxy for d in dets if d.frame_id == f]).reshape(-1, 4),
            np.array([d.score for d in dets if d.frame_id == f]),
        )
        for f in fids
    ]
    out["tracking"] = float(count_unique_tracks(tracks))
    return out, sum(1 for ld in lifted if not ld.ok)


def run_curve(
    bundles: Sequence[SceneBundle],
    drop_rates: Sequence[float] = DROP_RATES,
    fp_rates: Sequence[float] = FP_RATES,
    seeds: Sequence[int] = (0,),
    geometry: str = "estimated",
    v2_params: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for b in bundles:
        base, _ = oracle_detections(b)
        for seed in seeds:
            for dr in drop_rates:
                for fr in fp_rates:
                    dg = degrade(base, b.frames, dr, fr, seed)
                    counts, n_fail = method_counts(b, dg.dets, geometry, v2_params)
                    h = _hash(dg.dets)
                    gt = float(b.true_count)
                    for m in METHODS:
                        pred = counts[m]
                        rows.append(
                            {
                                "scene": b.name, "drop_rate": dr, "fp_rate": fr, "seed": seed,
                                "method": m, "pred": pred, "gt": gt, "abs_err": abs(pred - gt),
                                "signed_err": pred - gt, "n_detections": len(dg.dets),
                                "n_lift_failed": n_fail, "input_hash": h,
                            }
                        )  # fmt: skip
    return rows


def grid_mae(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, float, float], float]:
    """Mean |count error| per (method, drop_rate, fp_rate) over scenes and seeds."""
    acc: dict[tuple[str, float, float], list[float]] = defaultdict(list)
    for r in rows:
        key = (str(r["method"]), float(r["drop_rate"]), float(r["fp_rate"]))
        acc[key].append(float(r["abs_err"]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def phase_boundary(
    rows: Sequence[Mapping[str, Any]],
    v2: str = "v2_drop",
    rivals: Sequence[str] = ("max", "tracking"),
) -> dict[tuple[float, float], float]:
    """Per (drop, fp) cell: ``min(rival MAE) - v2 MAE``. Positive means 3D beats every rival."""
    mae = grid_mae(rows)
    cells = sorted({(d, f) for (_, d, f) in mae})
    return {(d, f): min(mae[(m, d, f)] for m in rivals) - mae[(v2, d, f)] for d, f in cells}


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="") as fh:
        return [dict(r) for r in csv.DictReader(fh)]


def main(argv: list[str] | None = None) -> int:
    import argparse

    from bench.failure_sources import synth_bundle
    from synth.geometry import GeometryConfig, generate_episode

    p = argparse.ArgumentParser(description="Oracle-detector degradation grid (P4)")
    p.add_argument("--out", type=Path, default=Path("results/oracle_curve.csv"))
    p.add_argument("--n-scenes", type=int, default=8)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--geometry", choices=["estimated", "oracle"], default="oracle")
    p.add_argument("--grid", type=int, default=ORACLE_GRID, help="depth grid side in pixels")
    a = p.parse_args(argv)
    # FruitNeRF ships neither instance masks nor depth, so the oracle arm stays on the synthetic
    # episode generator, at full image resolution: a 64 px grid quantises lifted points enough
    # that true-geometry v2 over-counts by up to 8 objects (SC1, docs/DEVIATIONS.md).
    cfg = GeometryConfig(n_instances=(10, 20), n_views=(5, 8))
    bundles = [
        synth_bundle(generate_episode(s, cfg), seed=s, grid=a.grid) for s in range(a.n_scenes)
    ]
    write_csv(a.out, run_curve(bundles, seeds=range(a.seeds), geometry=a.geometry))
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
