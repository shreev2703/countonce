"""Serialize a ``CountResult`` to the versioned wire formats."""

from __future__ import annotations

import csv
import json
import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from countonce.io_atomic import atomic_open, atomic_write_text
from countonce.schemas import CURRENT_VERSION, MarkersV1, ResultV11, ResultV12
from countonce.types import CountResult, Detection, Frame

AnyResult = CountResult | ResultV11  # both expose the fields the markers/CSV writers read


def to_result(result: CountResult) -> ResultV12:
    data = result.to_dict()
    data["schema_version"] = CURRENT_VERSION
    data["per_frame_counts"] = {str(k): v for k, v in result.per_frame_counts.items()}
    return ResultV12.model_validate(data)


def to_markers(result: AnyResult, scene_scale: float | None = None) -> MarkersV1:
    markers = [
        {
            "id": i.id,
            "xyz": [float(v) for v in i.xyz],
            "size": float(i.size),
            "conf": i.conf,
            "n_views": i.n_views,
            "members": list(i.members),
            "possibly_moving": i.possibly_moving,
            "tri_angle_deg": i.tri_angle_deg,
            "reproj_err_rel": i.reproj_err_rel,
            "seen_once": i.seen_once,
        }
        for i in result.instances
    ]
    return MarkersV1.model_validate(
        {
            "schema_version": CURRENT_VERSION,
            "count": result.count,
            "interval_low": result.interval.low,
            "interval_high": result.interval.high,
            "scene_scale": scene_scale,
            "markers": markers,
        }
    )


def _write_json(path: Path, model: ResultV11 | MarkersV1) -> Path:
    # atomic: a run killed mid-write must not leave a truncated result.json for the readers
    atomic_write_text(path, json.dumps(model.model_dump(mode="json"), indent=2) + "\n")
    return path


def write_result_json(result: CountResult, path: Path) -> Path:
    return _write_json(Path(path), to_result(result))


def write_markers_json(result: AnyResult, path: Path, scene_scale: float | None = None) -> Path:
    return _write_json(Path(path), to_markers(result, scene_scale))


def write_counts_csv(result: AnyResult, path: Path) -> Path:
    """One row per frame: detections by status, plus a final ``total`` row.

    The ``new`` column sums to the final count (each instance is counted in
    exactly one frame: the one holding its ``new`` detection).
    """
    path = Path(path)
    per_frame: dict[int, Counter[str]] = {int(fid): Counter() for fid in result.per_frame_counts}
    for det_id, status in result.detection_status.items():
        per_frame.setdefault(int(det_id.split(":")[0]), Counter())[status] += 1
    cols = ("new", "duplicate", "rejected")
    with atomic_open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame_id", "detections", *cols])
        totals: Counter[str] = Counter()
        for fid in sorted(per_frame):
            c = per_frame[fid]
            totals.update(c)
            w.writerow([fid, sum(c.values()), *(c[s] for s in cols)])
        w.writerow(["total", sum(totals.values()), *(totals[s] for s in cols)])
    return path


def export_all(
    result: CountResult,
    out_dir: Path,
    frames: Sequence[Frame] | None = None,
    detections: Sequence[Detection] | None = None,
    scene_scale: float | None = None,
) -> dict[str, Path | list[Path]]:
    """Write every artifact into ``out_dir``; overlays only if frames+detections given."""
    out = Path(out_dir)
    paths: dict[str, Path | list[Path]] = {
        "result": write_result_json(result, out / "result.json"),
        "markers": write_markers_json(result, out / "markers.json", scene_scale),
        "counts": write_counts_csv(result, out / "counts.csv"),
    }
    # COUNTONCE_SKIP_OVERLAYS=1: benchmark drivers skip the PNG overlays (~130 s of a 170 s run
    # on 4000 px photos); result.json, markers.json and counts.csv are still written.
    skip_overlays = bool(os.environ.get("COUNTONCE_SKIP_OVERLAYS"))
    if frames is not None and detections is not None and not skip_overlays:
        from countonce.export.overlay import render_overlays

        paths["overlays"] = render_overlays(frames, detections, result, out / "overlays")
    return paths
