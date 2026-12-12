"""Next-best-view for counting (A7): where should the user stand for the next photo?

Pure geometry over world->camera extrinsics (OpenCV: x right, y down, z forward), reusing the A6
per-object uncertainty (`countonce.uncertainty`). Candidate viewpoints sit on a ring at the
current capture radius, plus an above and a below ring. A candidate is scored by the expected
reduction in total per-object uncertainty: for each estimated object, how much its uncertainty
would drop if this view saw it, weighted by how visible (in frame, unoccluded) it is. Occluders are
the other estimated objects (soft spheres); fixed scene clutter is not known to the guide.

Nothing here changes the count; it only suggests a photo.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from countonce.uncertainty import camera_centers, triangulation_angle_deg

TRI_GOOD_DEG = 30.0  # triangulation angle at which a multi-view object counts as well observed
U_FLOOR = 0.05
ELEVATION_OFFSETS_DEG = (0.0, 25.0, -20.0)  # level / above / below the current capture elevation
EL_MIN_DEG, EL_MAX_DEG = 5.0, 80.0


def object_uncertainty(n_views: int, tri_angle_deg: float | None) -> float:
    """Uncertainty in [0, 1]: 1 for an object seen once, falling with triangulation angle."""
    if n_views <= 0:
        return 1.0
    if n_views == 1 or tri_angle_deg is None:
        return 1.0
    frac = min(max(tri_angle_deg, 0.0), TRI_GOOD_DEG) / TRI_GOOD_DEG
    return float(max(U_FLOOR, 0.8 * (1.0 - frac)))


@dataclass(frozen=True)
class Candidate:
    center: tuple[float, float, float]
    target: tuple[float, float, float]
    kind: str  # "level" | "above" | "below"
    azimuth_deg: float
    elevation_deg: float


@dataclass(frozen=True)
class Proposal:
    candidate: Candidate
    score: float
    instruction: str
    ghost_R: np.ndarray  # world->camera rotation of the ghost camera
    ghost_t: np.ndarray  # world->camera translation
    ghost_center: np.ndarray


def look_at_pose(center: ArrayLike, target: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """World->camera (R, t) for a camera at ``center`` looking at ``target`` (z-up world)."""
    c = np.asarray(center, float)
    f = np.asarray(target, float) - c
    f /= np.linalg.norm(f)
    up = np.array([0.0, 0.0, 1.0])
    if abs(f @ up) > 0.999:
        up = np.array([0.0, 1.0, 0.0])
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    y = np.cross(f, x)  # down in the image
    r = np.stack([x, y, f])
    return r, -r @ c


def candidate_ring(
    cam_centers: np.ndarray,
    look_at: ArrayLike,
    n_azimuth: int = 12,
    elevation_offsets_deg: Sequence[float] = ELEVATION_OFFSETS_DEG,
) -> list[Candidate]:
    """Ring of viewpoints at the mean current radius, plus above/below rings."""
    la = np.asarray(look_at, float)
    d = np.asarray(cam_centers, float).reshape(-1, 3) - la
    radius = float(np.linalg.norm(d, axis=1).mean())
    el0 = float(np.degrees(np.arcsin(np.clip(d[:, 2] / np.linalg.norm(d, axis=1), -1, 1))).mean())
    out: list[Candidate] = []
    for off in elevation_offsets_deg:
        el = float(np.clip(el0 + off, EL_MIN_DEG, EL_MAX_DEG))
        kind = "level" if off == 0 else ("above" if off > 0 else "below")
        for a in np.arange(n_azimuth) * (360.0 / n_azimuth):
            ar, er = np.radians(a), np.radians(el)
            c = la + radius * np.array(
                [np.cos(ar) * np.cos(er), np.sin(ar) * np.cos(er), np.sin(er)]
            )
            out.append(Candidate((c[0], c[1], c[2]), (la[0], la[1], la[2]), kind, float(a), el))
    return out


def visibility(
    cand_center: ArrayLike,
    cand_target: ArrayLike,
    xyz: np.ndarray,
    rho: float,
    fov_deg: float = 50.0,
) -> np.ndarray:
    """(N,) visibility in [0, 1]: in frame, times unoccluded by the other objects (soft spheres).

    Each other object closer to the camera along the ray whose centre passes within ``2*rho`` of
    the ray attenuates visibility by ``1 - (1 - d/(2*rho))``; the product over occluders makes
    the score non-increasing as occluders are added.
    """
    pts = np.asarray(xyz, float).reshape(-1, 3)
    c = np.asarray(cand_center, float)
    r, t = look_at_pose(c, cand_target)
    pc = pts @ r.T + t
    half = np.tan(np.radians(fov_deg) / 2)
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        inframe = (z > 1e-6) & (np.abs(pc[:, 0] / z) < half) & (np.abs(pc[:, 1] / z) < half)
    vis = inframe.astype(float)
    rays = pts - c
    dist = np.linalg.norm(rays, axis=1)
    for i in np.flatnonzero(inframe):
        u = rays[i] / dist[i]
        rel = pts - c
        along = rel @ u
        perp = np.linalg.norm(rel - along[:, None] * u, axis=1)
        front = (along > 0.0) & (along < dist[i] - rho)
        front[i] = False
        overlap = np.clip(1.0 - perp[front] / (2.0 * rho), 0.0, 1.0)
        vis[i] *= float(np.prod(1.0 - overlap)) if overlap.size else 1.0
    return np.asarray(vis)


def score_candidate(
    cand: Candidate,
    xyz: np.ndarray,
    view_sets: Sequence[Sequence[int]],
    cam_centers: np.ndarray,
    rho: float,
    fov_deg: float = 50.0,
    p_det: float = 0.9,
) -> float:
    """Expected drop in summed per-object uncertainty if a photo were taken from ``cand``."""
    pts = np.asarray(xyz, float).reshape(-1, 3)
    if len(pts) == 0:
        return 0.0
    vis = visibility(cand.center, cand.target, pts, rho, fov_deg)
    centers = np.asarray(cam_centers, float).reshape(-1, 3)
    cc = np.asarray(cand.center, float)
    gain = 0.0
    for i, views in enumerate(view_sets):
        if vis[i] <= 0.0:
            continue
        vs = [v for v in views if 0 <= v < len(centers)]
        before = object_uncertainty(len(vs), triangulation_angle_deg(pts[i], centers[vs]))
        after_c = np.vstack([centers[vs], cc]) if vs else cc[None]
        after = object_uncertainty(len(vs) + 1, triangulation_angle_deg(pts[i], after_c))
        gain += p_det * vis[i] * max(0.0, before - after)
    return float(gain)


def _join(parts: list[str]) -> str:
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _metres(x: float) -> str:
    m = max(0.5, round(abs(x) * 2.0) / 2.0)
    return f"{int(m)} m" if m == int(m) else f"{m:g} m"


def instruction_for(
    cur_R: np.ndarray,
    cur_t: np.ndarray,
    new_center: ArrayLike,
    new_target: ArrayLike,
    m_per_unit: float = 1.0,
) -> str:
    """Camera-relative instruction from the current pose to the candidate view."""
    r0 = np.asarray(cur_R, float)
    c0 = -r0.T @ np.asarray(cur_t, float)
    d = r0 @ (np.asarray(new_center, float) - c0) * m_per_unit  # x right, y down, z forward
    r1, _ = look_at_pose(new_center, new_target)
    f0, f1 = r0[2], r1[2]
    pitch = float(np.degrees(np.arcsin(np.clip(f1[2], -1, 1)) - np.arcsin(np.clip(f0[2], -1, 1))))
    f1c = r0 @ f1
    yaw = float(np.degrees(np.arctan2(f1c[0], f1c[2])))
    move: list[str] = []
    if abs(d[0]) >= 0.25:
        move.append(f"step about {_metres(d[0])} to your {'right' if d[0] > 0 else 'left'}")
    if abs(d[2]) >= 0.25:
        move.append(f"move about {_metres(d[2])} {'closer' if d[2] > 0 else 'back'}")
    if abs(d[1]) >= 0.25:
        move.append(f"raise the camera about {_metres(d[1])}" if d[1] < 0 else
                    f"lower the camera about {_metres(d[1])}")  # fmt: skip
    aim: list[str] = []
    if abs(pitch) >= 4.0:
        mag = "slightly " if abs(pitch) < 12.0 else ""
        aim.append(f"aim {mag}{'up' if pitch > 0 else 'down'}")
    if abs(yaw) >= 4.0:
        mag = "slightly " if abs(yaw) < 12.0 else ""
        aim.append(f"turn {mag}{'right' if yaw > 0 else 'left'}")
    parts = move + aim
    if not parts:
        return "Stay where you are and take one more photo."
    text = _join(parts)
    return text[0].upper() + text[1:] + "."


def propose(
    extrinsics: np.ndarray,
    xyz: np.ndarray,
    view_sets: Sequence[Sequence[int]],
    look_at: ArrayLike,
    rho: float,
    fov_deg: float = 50.0,
    p_det: float = 0.9,
    exclude: Sequence[Candidate] = (),
    m_per_unit: float = 1.0,
    n_azimuth: int = 12,
) -> Proposal:
    """Best candidate view for the current state, with an instruction and a ghost camera pose.

    ``extrinsics`` (N,3,4) are the cameras so far (the last one is the pose the instruction is
    relative to); ``xyz``/``view_sets`` are the estimated objects and the views that saw each.
    """
    ext = np.asarray(extrinsics, float)
    centers = camera_centers(ext)
    cands = [c for c in candidate_ring(centers, look_at, n_azimuth) if c not in set(exclude)]
    if not cands:
        raise ValueError("no candidate viewpoints left")
    scores = [score_candidate(c, xyz, view_sets, centers, rho, fov_deg, p_det) for c in cands]
    best = int(np.argmax(scores))  # ties -> first (deterministic)
    cand = cands[best]
    gr, gt = look_at_pose(cand.center, cand.target)
    text = instruction_for(ext[-1, :, :3], ext[-1, :, 3], cand.center, cand.target, m_per_unit)
    return Proposal(cand, float(scores[best]), text, gr, gt, np.asarray(cand.center, float))
