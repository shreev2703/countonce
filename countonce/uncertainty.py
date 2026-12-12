"""Per-object uncertainty and scene view-sphere coverage (A6).

Pure geometry over world->camera extrinsics (OpenCV). Nothing here changes the count.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

N_AZIMUTH = 8
N_ELEVATION = 3  # bands: below / level / above the object (equal width in elevation)


def camera_centers(extrinsics: np.ndarray) -> np.ndarray:
    """(N,3) camera centres in world coordinates from (N,3,4) world->camera matrices."""
    e = np.asarray(extrinsics, float)
    r, t = e[:, :, :3], e[:, :, 3]
    return np.asarray(-np.einsum("nji,nj->ni", r, t))  # -R^T t


def triangulation_angle_deg(xyz: Sequence[float], centers: np.ndarray) -> float | None:
    """Largest angle between the viewing rays of ``centers`` meeting at ``xyz`` (None if < 2)."""
    c = np.asarray(centers, float).reshape(-1, 3)
    if len(c) < 2:
        return None
    rays = c - np.asarray(xyz, float)
    norms = np.linalg.norm(rays, axis=1)
    rays = rays[norms > 1e-12] / norms[norms > 1e-12, None]
    if len(rays) < 2:
        return None
    cos = np.clip(rays @ rays.T, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos.min())))


def up_vector(extrinsics: np.ndarray) -> np.ndarray:
    """World 'up' estimated as the mean camera up (-y of the OpenCV camera frame)."""
    r = np.asarray(extrinsics, float)[:, :, :3]
    up = -r[:, 1, :].mean(axis=0)
    n = np.linalg.norm(up)
    return up / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


_BIN_EPS = 1e-6  # in bin units: a camera this close to an edge is snapped onto it


def _bin(x: float, n: int) -> int:
    """Bin index of ``x`` (in bin units), snapping values within ``_BIN_EPS`` of an edge onto it.

    Without the snap, a camera exactly on an edge lands in either neighbour depending on float
    rounding, so a similarity transform of the scene could change the score.
    """
    nearest = round(x)
    if abs(x - nearest) < _BIN_EPS:
        x = float(nearest)
    return min(max(int(x), 0), n - 1)


def coverage(
    centers: np.ndarray,
    centroid: Any,
    up: Any,
    n_az: int = N_AZIMUTH,
    n_el: int = N_ELEVATION,
) -> dict[str, Any]:
    """Fraction of azimuth x elevation bins around ``centroid`` that hold a camera.

    Elevation is split into ``n_el`` equal bands over [-90, 90] deg relative to ``up``;
    azimuth into ``n_az`` equal sectors in the plane perpendicular to ``up``.
    """
    up_v = np.asarray(up, float)
    up_v = up_v / np.linalg.norm(up_v)
    ref = np.array([1.0, 0.0, 0.0]) if abs(up_v[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(up_v, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up_v, e1)
    d = np.asarray(centers, float).reshape(-1, 3) - np.asarray(centroid, float)
    d = d[np.linalg.norm(d, axis=1) > 1e-12]
    hit: set[tuple[int, int]] = set()
    for v in d:
        el = np.degrees(np.arcsin(np.clip(v @ up_v / np.linalg.norm(v), -1.0, 1.0)))
        az = np.degrees(np.arctan2(v @ e2, v @ e1)) % 360.0
        hit.add(
            (
                _bin(az / (360.0 / n_az), n_az),
                _bin((el + 90.0) / (180.0 / n_el), n_el),
            )
        )
    return {
        "score": len(hit) / (n_az * n_el),
        "n_azimuth": n_az,
        "n_elevation": n_el,
        "bins_hit": len(hit),
        "n_cameras": int(len(d)),
    }


def annotate(instances: Sequence[Any], extrinsics: np.ndarray | None) -> dict[str, Any] | None:
    """Fill ``tri_angle_deg`` on every instance; return the scene coverage dict (or None)."""
    if extrinsics is None or len(extrinsics) == 0 or not instances:
        return None
    ext = np.asarray(extrinsics, float)
    centers = camera_centers(ext)
    for inst in instances:
        views = sorted({int(m.split(":")[0]) for m in inst.members})
        views = [v for v in views if 0 <= v < len(centers)]
        inst.tri_angle_deg = triangulation_angle_deg(inst.xyz, centers[views])
    centroid = np.mean([np.asarray(i.xyz, float) for i in instances], axis=0)
    return coverage(centers, centroid, up_vector(ext))
