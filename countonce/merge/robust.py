"""Robust multi-view geometry for association v6 (docs/V4_K20_DIAGNOSIS.md).

Pure numpy/scipy functions, no associator state, so every piece has a deterministic unit test:

* :func:`rayleigh_sigma_mle`: fit the per-box image noise sigma (in box sizes) from the
  reprojection residuals of accepted tracks. Residuals of a fixed-gate association are
  *truncated* at the gate (nothing above it is ever accepted), so their median underestimates
  the noise; the MLE models the truncation and the degrees of freedom the triangulated point
  absorbs. A 2D isotropic Gaussian error has a Rayleigh-distributed magnitude.
* :func:`rayleigh_quantile`: the residual a true static match exceeds with probability alpha.
  The noise-calibrated gate is this quantile, so its meaning is a false-refusal rate, not a
  hand-tuned multiple of a median.
* :func:`msac_triangulate`: replace v4's "max error over every box" check with a consensus set.
  2-view ray-midpoint hypotheses are scored with the MSAC loss (truncated quadratic in units of
  each box's gate); the best set is refined by Huber-weighted DLT. One pose-noisy or mislabelled
  box is ejected instead of vetoing the whole track (the k=20 fragmentation mechanism).
* :func:`refine_poses`: separate common-mode camera error from object geometry. Pose error
  shifts every projection in a view coherently, so tracks seen in >= 3 views pin it down. A
  small robust bundle adjustment (per-view rotation and centre corrections with weak priors, one
  3D point per track, Huber loss in box sizes) removes it before association runs again.

All residuals are in units of box size and cameras are in the associator's normalised frame
(centres re-centred and scaled by their spread), so nothing depends on scene scale.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

_EPS = 1e-9


# ---------------------------------------------------------------------------------- noise model
def dof_factor(n_boxes: int) -> float:
    """Residual scale of one box in an n-box triangulation: sqrt((2n - 3) / 2n).

    2n image coordinates fit 3 point coordinates, so the expected squared residual shrinks by
    (2n - 3) / 2n. Two-box tracks keep a quarter of the variance (factor 0.5)."""
    if n_boxes < 2:
        return 1.0
    return math.sqrt(max(2 * n_boxes - 3, 1) / (2 * n_boxes))


def rayleigh_sigma_mle(
    residuals: Sequence[float] | np.ndarray,
    scale: Sequence[float] | np.ndarray | None = None,
    truncation: float | None = None,
) -> float | None:
    """Maximum-likelihood Rayleigh sigma of residual magnitudes, optionally truncated.

    ``residuals`` r_i >= 0 are modelled as Rayleigh(c_i * sigma), observed only when
    r_i <= ``truncation``. ``scale`` holds the per-sample c_i (:func:`dof_factor`, default 1).
    Returns None for fewer than two usable samples. Without truncation the MLE is closed form;
    with it, the one-dimensional likelihood is minimised in log sigma on
    [1e-4, 10 * truncation] (as sigma grows past the truncation the data stop constraining it,
    so the upper end of that bracket is what such data return).
    """
    r = np.asarray(residuals, float)
    c = np.ones_like(r) if scale is None else np.asarray(scale, float)
    keep = np.isfinite(r) & (r >= 0) & (c > 0)
    if truncation is not None:
        keep &= r <= truncation
    r, c = r[keep], c[keep]
    if r.size < 2:
        return None
    u = r / c
    closed = float(np.sqrt(np.mean(u**2) / 2.0))
    if truncation is None or closed <= 0:
        return closed if closed > 0 else None
    tc = truncation / c

    def nll(log_s: float) -> float:
        s = math.exp(log_s)
        mass = -np.expm1(-(tc**2) / (2 * s * s))  # P(r <= T) per sample, stable for small T/s
        return float(np.sum(2 * log_s + u**2 / (2 * s * s) + np.log(np.maximum(mass, 1e-300))))

    lo, hi = math.log(1e-4), math.log(10 * truncation)
    res = minimize_scalar(nll, bounds=(lo, hi), method="bounded", options={"xatol": 1e-6})
    return float(math.exp(res.x))


def rayleigh_quantile(sigma: float, alpha: float) -> float:
    """Residual exceeded with probability ``alpha`` by Rayleigh(sigma): sigma * sqrt(-2 ln a)."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    return float(sigma * math.sqrt(-2.0 * math.log(alpha)))


def shrink_sigma(sigma_view: float | None, n_view: int, sigma_scene: float, prior_n: int) -> float:
    """Per-view sigma pulled toward the scene sigma (geometric mean weighted by sample counts)."""
    if sigma_view is None or n_view <= 0:
        return sigma_scene
    w = n_view / (n_view + prior_n)
    return float(math.exp(w * math.log(sigma_view) + (1 - w) * math.log(sigma_scene)))


# ---------------------------------------------------------------------------------- triangulation
def project(
    x: np.ndarray, r: np.ndarray, t: np.ndarray, k: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Points (H,3) into n per-box cameras (n,3,3 / n,3 / n,3,3) -> uv (H,n,2), depth z (H,n)."""
    cam = np.einsum("nij,hj->hni", r, x) + t[None]
    z = cam[..., 2]
    pix = np.einsum("nij,hnj->hni", k, cam)
    w = pix[..., 2:3]
    w = np.where(np.abs(w) > 1e-12, w, 1e-12)
    return pix[..., :2] / w, z


def residuals(
    x: np.ndarray, r: np.ndarray, t: np.ndarray, k: np.ndarray, uv: np.ndarray, size: np.ndarray
) -> np.ndarray:
    """Reprojection error / box size, (H,n); inf where the point is behind the camera."""
    proj, z = project(x, r, t, k)
    err = np.linalg.norm(proj - uv[None], axis=-1) / np.maximum(size, _EPS)[None]
    return np.where(z > _EPS, err, np.inf)


def weighted_dlt(
    r: np.ndarray, t: np.ndarray, kinv: np.ndarray, uv: np.ndarray, weight: np.ndarray
) -> np.ndarray | None:
    """Linear triangulation with per-box row weights; None if degenerate."""
    xn = np.einsum("nij,nj->ni", kinv, np.c_[uv, np.ones(len(uv))])
    p = np.concatenate([r, t[:, :, None]], axis=2)  # (n,3,4)
    rows = np.concatenate(
        [
            weight[:, None] * (xn[:, 0:1] * p[:, 2] - p[:, 0]),
            weight[:, None] * (xn[:, 1:2] * p[:, 2] - p[:, 1]),
        ]
    )
    if np.count_nonzero(weight) < 2:
        return None
    _, _, vt = np.linalg.svd(rows)
    h = vt[-1]
    if abs(h[3]) < 1e-12:
        return None
    out: np.ndarray = h[:3] / h[3]
    return out


def _ray_midpoints(
    ca: np.ndarray, da: np.ndarray, cb: np.ndarray, db: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Closest point of two ray batches and a mask (both ray parameters positive)."""
    w0 = ca - cb
    a = np.einsum("ij,ij->i", da, da)
    b = np.einsum("ij,ij->i", da, db)
    c = np.einsum("ij,ij->i", db, db)
    d = np.einsum("ij,ij->i", da, w0)
    e = np.einsum("ij,ij->i", db, w0)
    den = a * c - b * b
    ok = den > 1e-12
    den = np.where(ok, den, 1.0)
    s = (b * e - c * d) / den
    u = (a * e - b * d) / den
    p = 0.5 * ((ca + s[:, None] * da) + (cb + u[:, None] * db))
    return p, ok & (s > 0) & (u > 0)


@dataclass
class RobustFit:
    x: np.ndarray | None  # triangulated point, normalised frame
    err: np.ndarray  # reprojection error / box size for every box (inf if behind)
    inlier: np.ndarray  # bool per box: err <= that box's gate

    @property
    def n_inliers(self) -> int:
        return int(self.inlier.sum())


def msac_triangulate(
    centre: np.ndarray,
    ray: np.ndarray,
    r: np.ndarray,
    t: np.ndarray,
    k: np.ndarray,
    uv: np.ndarray,
    size: np.ndarray,
    gate: np.ndarray,
    *,
    max_hypotheses: int = 64,
    irls_iters: int = 3,
    huber: float = 0.5,
    seed: int = 0,
) -> RobustFit:
    """Consensus triangulation of n boxes (one per view) under per-box gates (box sizes).

    Hypotheses are the ray midpoints of box pairs: every pair when there are at most
    ``max_hypotheses``, else a seeded sample (deterministic for a given input order). Each is
    scored by the MSAC loss sum(min((err/gate)^2, 1)); ties keep the earlier pair. The winning
    inlier set is refined by depth- and Huber-weighted DLT (``huber`` in gate units), and the
    inliers are re-read after each refinement.
    """
    n = len(uv)
    none = RobustFit(None, np.full(n, np.inf), np.zeros(n, bool))
    if n < 2:
        return none
    ia, ib = np.triu_indices(n, 1)
    if ia.size > max_hypotheses:
        pick = np.sort(np.random.default_rng(seed + n).choice(ia.size, max_hypotheses, False))
        ia, ib = ia[pick], ib[pick]
    hyp, ok = _ray_midpoints(centre[ia], ray[ia], centre[ib], ray[ib])
    if not ok.any():
        return none
    hyp = hyp[ok]
    e = residuals(hyp, r, t, k, uv, size) / gate[None]
    cost = np.minimum(np.nan_to_num(e, nan=np.inf, posinf=np.inf) ** 2, 1.0).sum(axis=1)
    best = int(np.argmin(cost))  # first minimum: deterministic tie-break
    x = hyp[best]
    err = e[best] * gate
    inl = err <= gate
    if inl.sum() < 2:
        return RobustFit(None, err, inl)
    kinv = np.linalg.inv(k)
    for _ in range(irls_iters):
        z = np.einsum("nij,j->ni", r, x)[:, 2] + t[:, 2]
        en = err / gate
        hub = np.where(en <= huber, 1.0, huber / np.maximum(en, _EPS))
        w = np.where(inl & (z > _EPS), np.sqrt(hub) / np.maximum(z, _EPS), 0.0)
        x_new = weighted_dlt(r, t, kinv, uv, w)
        if x_new is None:
            break
        err_new = residuals(x_new[None], r, t, k, uv, size)[0]
        inl_new = err_new <= gate
        if inl_new.sum() < 2:
            break
        x, err, inl = x_new, err_new, inl_new
    return RobustFit(x, err, inl)


# ---------------------------------------------------------------------------------- pose refinement
@dataclass
class PoseRefinement:
    r: np.ndarray  # refined world->camera rotations (V,3,3), normalised frame
    t: np.ndarray  # refined translations (V,3)
    rot_deg: np.ndarray  # per-view rotation correction, degrees
    centre_shift: np.ndarray  # per-view centre correction, normalised units
    cost_before: float  # robust cost (box-size residuals, Huber) at the start
    cost_after: float
    n_tracks: int
    n_obs: int


def refine_poses(
    r: np.ndarray,
    t: np.ndarray,
    k: np.ndarray,
    tracks: Sequence[Sequence[int]],
    box_view: np.ndarray,
    uv: np.ndarray,
    size: np.ndarray,
    x0: np.ndarray,
    *,
    huber: float = 0.5,
    prior_rot_deg: float = 5.0,
    prior_centre: float = 0.05,
    max_nfev: int = 60,
) -> PoseRefinement:
    """Robust bundle adjustment over per-view (rotation, centre) corrections and track points.

    ``tracks`` lists box indices (into ``box_view``/``uv``/``size``) per track, ``x0`` (T,3) the
    tracks' initial points. Residuals: reprojection error per box coordinate in box sizes
    (Huber, scale ``huber``), plus priors on each correction (``prior_rot_deg`` degrees,
    ``prior_centre`` of the normalised camera spread). ``least_squares`` applies one loss to every
    residual, so the priors are Gaussian only within ``huber`` prior-sigmas and linear beyond.
    The priors fix the gauge (a global rotation or shift of everything leaves the reprojections
    unchanged) and keep views with few tracks where they were.
    """
    v_n = len(r)
    t_n = len(tracks)
    obs_track = np.concatenate([np.full(len(tr), i) for i, tr in enumerate(tracks)]).astype(int)
    obs_box = np.concatenate([np.asarray(tr, int) for tr in tracks])
    obs_view = box_view[obs_box]
    obs_uv = uv[obs_box]
    obs_size = np.maximum(size[obs_box], _EPS)
    centres = -np.einsum("vji,vj->vi", r, t)
    sig_rot = math.radians(prior_rot_deg)

    def unpack(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            p[: 3 * v_n].reshape(v_n, 3),
            p[3 * v_n : 6 * v_n].reshape(v_n, 3),
            p[6 * v_n :].reshape(t_n, 3),
        )

    def cameras(dw: np.ndarray, dc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rv = Rotation.from_rotvec(dw).as_matrix() @ r
        tv = -np.einsum("vij,vj->vi", rv, centres + dc)
        return rv, tv

    def fun(p: np.ndarray) -> np.ndarray:
        dw, dc, x = unpack(p)
        rv, tv = cameras(dw, dc)
        cam = np.einsum("oij,oj->oi", rv[obs_view], x[obs_track]) + tv[obs_view]
        pix = np.einsum("oij,oj->oi", k[obs_view], cam)
        z = pix[:, 2]
        zs = np.where(z > _EPS, z, _EPS)
        res = (pix[:, :2] / zs[:, None] - obs_uv) / obs_size[:, None]
        res = np.where((z > _EPS)[:, None], res, 10.0)  # behind the camera: a large constant
        return np.concatenate([res.ravel(), (dw / sig_rot).ravel(), (dc / prior_centre).ravel()])

    n_obs = len(obs_box)
    n_par = 6 * v_n + 3 * t_n
    sp = lil_matrix((2 * n_obs + 6 * v_n, n_par), dtype=int)
    rows = np.arange(n_obs)
    for c in range(3):
        for off in (0, 1):
            sp[2 * rows + off, 3 * obs_view + c] = 1
            sp[2 * rows + off, 3 * v_n + 3 * obs_view + c] = 1
            sp[2 * rows + off, 6 * v_n + 3 * obs_track + c] = 1
    for j in range(6 * v_n):
        sp[2 * n_obs + j, j] = 1
    p0 = np.concatenate([np.zeros(6 * v_n), np.asarray(x0, float).ravel()])

    def robust_cost(p: np.ndarray) -> float:
        f = fun(p)[: 2 * n_obs]
        a = np.abs(f)
        return float(np.sum(np.where(a <= huber, 0.5 * a * a, huber * (a - 0.5 * huber))))

    sol = least_squares(
        fun,
        p0,
        jac_sparsity=sp.tocsr(),
        loss="huber",
        f_scale=huber,
        x_scale="jac",
        method="trf",
        max_nfev=max_nfev,
    )
    dw, dc, _ = unpack(sol.x)
    rv, tv = cameras(dw, dc)
    return PoseRefinement(
        r=rv,
        t=tv,
        rot_deg=np.degrees(np.linalg.norm(dw, axis=1)),
        centre_shift=np.linalg.norm(dc, axis=1),
        cost_before=robust_cost(p0),
        cost_after=robust_cost(sol.x),
        n_tracks=t_n,
        n_obs=n_obs,
    )
