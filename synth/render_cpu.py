"""Pure-numpy CPU ray-caster for SparseCount-Synth (PLAN §10.2, renderer fallback).

No GPU, no OpenGL, no downloads. Scenes are unions of analytic primitives (oriented ellipsoids and
oriented boxes) over a ground plane, so depth, instance masks and shadows are exact up to pixel
sampling. Depth is the camera-space z coordinate (pinhole convention, same as `synth.geometry`);
0 marks rays that hit nothing (sky). Mask value 0 is background/ground; instance ids start at 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from synth.geometry import _look_at

_EPS = 1e-4
_SKY = np.array([0.62, 0.74, 0.90])
_GROUND = np.array([0.46, 0.43, 0.38])


@dataclass(frozen=True)
class Prim:
    shape: str  # "ellipsoid" | "box"
    center: tuple[float, float, float]
    half: tuple[float, float, float]  # ellipsoid radii or box half extents
    yaw: float = 0.0


@dataclass
class Instance:
    id: int
    kind: str  # "target" | "distractor" | "occluder"
    prims: list[Prim]
    color: tuple[float, float, float]
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)  # anchor point (ground-truth position)
    radius: float = 0.0  # bounding-sphere radius around `center`


@dataclass
class Lighting:
    sun_azimuth_deg: float = 40.0
    sun_elevation_deg: float = 55.0
    sun_intensity: float = 0.8
    ambient: float = 0.35

    def sun_dir(self) -> np.ndarray:
        az, el = np.radians(self.sun_azimuth_deg), np.radians(self.sun_elevation_deg)
        return np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])


@dataclass
class Camera:
    center: np.ndarray
    target: np.ndarray
    fov_deg: float
    R: np.ndarray = field(init=False)
    t: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.R, self.t = _look_at(np.asarray(self.center, float), np.asarray(self.target, float))

    def K(self, h: int, w: int) -> np.ndarray:
        f = 0.5 * w / np.tan(np.radians(self.fov_deg) / 2)
        return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def _rot(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _hit(p: Prim, o: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ray/primitive hit. o, d are (N,3); returns (t, world normal), t=inf on a miss."""
    rl = _rot(p.yaw)
    c = np.asarray(p.center)
    half = np.asarray(p.half)
    ol = (o - c) @ rl  # == rl.T @ (o - c) per row
    dl = d @ rl
    n = d.shape[0]
    t = np.full(n, np.inf)
    if p.shape == "ellipsoid":
        pl, dd = ol / half, dl / half
        a = (dd * dd).sum(-1)
        b = (pl * dd).sum(-1)
        cc = (pl * pl).sum(-1) - 1.0
        disc = b * b - a * cc
        ok = disc >= 0
        sq = np.sqrt(np.where(ok, disc, 0.0))
        t0 = (-b - sq) / a
        t1 = (-b + sq) / a
        tt = np.where(t0 > _EPS, t0, t1)
        t = np.where(ok & (tt > _EPS), tt, np.inf)
        pt = np.broadcast_to(ol, (n, 3)) + dl * np.where(np.isfinite(t), t, 0.0)[:, None]
        nl = pt / (half * half)
    else:
        inv = 1.0 / np.where(np.abs(dl) < 1e-12, 1e-12, dl)
        ta = (-half - ol) * inv
        tb = (half - ol) * inv
        tmin = np.minimum(ta, tb)
        tmax = np.maximum(ta, tb)
        t_in = tmin.max(-1)
        t_out = tmax.min(-1)
        tt = np.where(t_in > _EPS, t_in, t_out)
        t = np.where((t_in <= t_out) & (tt > _EPS), tt, np.inf)
        pt = np.broadcast_to(ol, (n, 3)) + dl * np.where(np.isfinite(t), t, 0.0)[:, None]
        axis = np.argmax(np.abs(pt) / half, axis=-1)
        nl = np.zeros((n, 3))
        nl[np.arange(n), axis] = np.sign(pt[np.arange(n), axis])
    nw = nl @ rl.T
    nw /= np.maximum(np.linalg.norm(nw, axis=-1, keepdims=True), 1e-12)
    return t, nw


@dataclass
class RenderOut:
    image: np.ndarray  # (H,W,3) uint8
    depth: np.ndarray  # (H,W) float32, z-depth, 0 = no hit
    ids: np.ndarray  # (H,W) uint16, 0 = background/ground


def render_view(
    instances: list[Instance],
    cam: Camera,
    light: Lighting,
    h: int,
    w: int,
    *,
    shadows: bool = True,
) -> RenderOut:
    K = cam.K(h, w)
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    dcam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    d = dcam.reshape(-1, 3) @ cam.R  # camera -> world (z component of dcam is 1: t == z-depth)
    o = np.asarray(cam.center, float)
    n = d.shape[0]
    best = np.full(n, np.inf)
    ids = np.zeros(n, dtype=np.int64)
    nrm = np.zeros((n, 3))
    # ground plane z = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = np.where(d[:, 2] < -1e-9, -o[2] / d[:, 2], np.inf)
    gm = tg > _EPS
    best = np.where(gm, tg, np.inf)
    nrm[gm] = (0.0, 0.0, 1.0)
    alb = np.tile(_GROUND, (n, 1))
    for inst in instances:
        for p in inst.prims:
            t, nw = _hit(p, np.broadcast_to(o, (n, 3)), d)
            m = t < best
            if m.any():
                best = np.where(m, t, best)
                ids[m] = inst.id
                nrm[m] = nw[m]
                alb[m] = inst.color
    hit = np.isfinite(best)
    sun = light.sun_dir()
    shade = np.clip(nrm @ sun, 0.0, None)
    if shadows:
        idx = np.flatnonzero(hit & (shade > 0))
        if idx.size:
            pts = o + d[idx] * best[idx, None] + nrm[idx] * 1e-3
            lit = np.ones(idx.size, dtype=bool)
            sd = np.broadcast_to(sun, (idx.size, 3))
            for inst in instances:
                for p in inst.prims:
                    t, _ = _hit(p, pts, sd)
                    lit &= ~np.isfinite(t)
            full = np.zeros(n)
            full[idx] = lit
            shade = shade * full
    col = alb * (light.ambient + light.sun_intensity * shade)[:, None]
    col = np.where(hit[:, None], col, _SKY * (0.6 + light.ambient))
    img = (np.clip(col, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)
    depth = np.where(hit, best, 0.0).astype(np.float32)
    # ground hits carry id 0; sky too
    ids = np.where(hit & (best < np.where(gm, tg, np.inf) - 1e-9), ids, 0)
    return RenderOut(img.reshape(h, w, 3), depth.reshape(h, w), ids.reshape(h, w).astype(np.uint16))
