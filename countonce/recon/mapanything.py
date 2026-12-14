"""MapAnything reconstruction backbone (Keetha et al., 3DV 2026, arXiv 2509.13414).

Why: VGGT gives cameras and depth up to an unknown scale and its licence restricts commercial
use; MapAnything regresses **metric** geometry (cameras, depth, world points) in one feed-forward
pass, and the ``facebook/map-anything-apache`` checkpoint is Apache-2.0 (code too), which is the
commercial path. ``facebook/map-anything`` is CC-BY-NC-4.0: benchmark-only. Metric output lets
counts report object sizes in metres and makes every "object size" threshold physically
checkable.

API, verified against facebookresearch/map-anything on 2026-12-12::

    from mapanything.models import MapAnything
    model = MapAnything.from_pretrained("facebook/map-anything-apache").to("cuda")
    preds = model.infer(views, memory_efficient_inference=True, use_amp=True, amp_dtype="bf16",
                        apply_mask=True, mask_edges=True)   # list, one dict per view
    # per view: camera_poses (1,4,4) cam2world OpenCV, intrinsics (1,3,3), depth_z (1,H,W,1),
    # pts3d (1,H,W,3) world, conf (1,H,W), mask (1,H,W,1), metric_scaling_factor (1,)

Each input view is the dict ``mapanything.utils.image.load_images`` builds: ``img`` (1,3,H,W)
DINOv2-normalised, ``true_shape``, ``idx``, ``instance``, ``data_norm_type=["dinov2"]``. We build
it ourselves from VGGT's crop preprocessing at 518 px (``preprocess_mode = "crop"``: width 518,
height rounded to the 14 px patch grid, centre crop), because the pipeline maps detection boxes
onto the reconstruction grid through ``backbone_grid_map(..., "crop")``; MapAnything's own
``fixed_mapping`` resize picks one aspect bucket for the whole set, which that map cannot
express. 518 x 14-px patches is MapAnything's native resolution.

VRAM: about 9 GB for 16-24 views with ``memory_efficient_inference`` (README profiling plot), so
on the 8 GB laptop RTX 5070 run k <= 10 per call or set ``minibatch_size`` (passed through).
Confidence values are MapAnything's own scale, not VGGT's (>= 1), so the
``low_depth_confidence`` warning threshold is not calibrated for this backbone yet.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from countonce.recon.result import Recon

APACHE_CHECKPOINT = "facebook/map-anything-apache"
NC_CHECKPOINT = "facebook/map-anything"
DEFAULT_CHECKPOINT = APACHE_CHECKPOINT  # Apache-2.0 code and weights: the commercial-safe default
# Short names accepted in ``backbone_options.checkpoint``; resolved before anything is stored, so
# the recon cache key is the same whichever spelling a config uses.
CHECKPOINT_ALIASES = {
    "apache": APACHE_CHECKPOINT,
    "map-anything-apache": APACHE_CHECKPOINT,
    "commercial": APACHE_CHECKPOINT,
    "nc": NC_CHECKPOINT,
    "map-anything": NC_CHECKPOINT,
    "cc-by-nc": NC_CHECKPOINT,
}
SIZE = 518
DINO_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
DINO_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _np(x: Any) -> np.ndarray:
    """torch tensor or array -> float numpy array (no torch import needed for arrays)."""
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x)


def cam2world_to_extrinsics(c2w: np.ndarray) -> np.ndarray:
    """(N,4,4) camera-to-world -> (N,3,4) world-to-camera [R | t], OpenCV axes."""
    c2w = np.asarray(c2w, float)
    r = np.transpose(c2w[:, :3, :3], (0, 2, 1))
    t = -np.einsum("nij,nj->ni", r, c2w[:, :3, 3])
    return np.concatenate([r, t[:, :, None]], axis=2)


def preds_to_recon(
    preds: Sequence[Mapping[str, Any]],
    image_paths: Sequence[Path],
    *,
    method: str = "mapanything",
    conf_percentile: float = 30.0,
    max_points: int = 200_000,
    seed: int = 0,
) -> Recon:
    """MapAnything's per-view output dicts -> ``countonce.recon.result.Recon`` (pure numpy)."""
    if len(preds) != len(image_paths):
        raise ValueError(f"{len(preds)} prediction dicts for {len(image_paths)} images")
    c2w = np.concatenate([_np(p["camera_poses"]).reshape(-1, 4, 4) for p in preds])
    intr = np.concatenate([_np(p["intrinsics"]).reshape(-1, 3, 3) for p in preds])
    depth = np.stack([_np(p["depth_z"]).reshape(_np(p["depth_z"]).shape[1:3]) for p in preds])
    conf = np.stack([_np(p["conf"]).reshape(depth.shape[1:]) for p in preds])
    pts = np.stack([_np(p["pts3d"]).reshape(*depth.shape[1:], 3) for p in preds])
    if "mask" in preds[0]:
        valid = np.stack([_np(p["mask"]).reshape(depth.shape[1:]) > 0.5 for p in preds])
    else:
        valid = np.ones(depth.shape, bool)
    valid &= np.isfinite(depth) & (depth > 0)
    # invalid pixels: depth 0 and confidence 0, which the lift and depth tests already skip
    depth = np.where(valid, depth, 0.0)
    conf = np.where(valid, conf, 0.0)

    flat = pts.reshape(-1, 3)
    c = conf.reshape(-1)
    keep = valid.reshape(-1) & np.isfinite(flat).all(axis=1)
    if keep.any():
        keep &= c >= np.percentile(c[keep], conf_percentile)
    points = flat[keep]
    if len(points) > max_points:
        idx = np.random.default_rng(seed).choice(len(points), max_points, replace=False)
        points = points[np.sort(idx)]
    scale = [
        float(_np(p["metric_scaling_factor"]).reshape(-1)[0])
        for p in preds
        if "metric_scaling_factor" in p
    ]
    n = len(image_paths)
    return Recon(
        method=method,
        image_paths=[Path(p) for p in image_paths],
        image_hw=(int(depth.shape[1]), int(depth.shape[2])),
        extrinsics=cam2world_to_extrinsics(c2w),
        intrinsics=intr.astype(float),
        registered=np.ones(n, bool),  # feed-forward: every image gets a camera
        points=points.astype(np.float32),
        colors=np.full((len(points), 3), 200, np.uint8),
        depth=depth.astype(np.float32),
        depth_conf=conf.astype(np.float32),
        extra={
            "metric_scale": True,
            "metric_scaling_factor": scale,
            "conf_semantics": "mapanything",
        },
    )


class MapAnythingMethod:
    """``ReconMethod`` for MapAnything. Inject ``model`` (any object with ``infer``) in tests."""

    name = "mapanything"
    preprocess_mode = "crop"  # see the module docstring: exact box -> grid mapping

    def __init__(
        self,
        checkpoint: str = DEFAULT_CHECKPOINT,
        device: str = "cuda",
        memory_efficient: bool = True,
        minibatch_size: int | None = None,
        amp_dtype: str = "bf16",
        conf_percentile: float = 30.0,
        max_points: int = 200_000,
        seed: int = 0,
        model: Any = None,
        require_commercial_licence: bool = False,
    ) -> None:
        checkpoint = CHECKPOINT_ALIASES.get(str(checkpoint).strip().lower(), checkpoint)
        if checkpoint not in (APACHE_CHECKPOINT, NC_CHECKPOINT) and not Path(checkpoint).exists():
            raise ValueError(f"unknown MapAnything checkpoint {checkpoint!r}")
        if require_commercial_licence and checkpoint == NC_CHECKPOINT:
            raise ValueError(
                f"{NC_CHECKPOINT} is CC-BY-NC-4.0 (benchmark only); use {APACHE_CHECKPOINT}"
            )
        self.checkpoint = checkpoint
        self.device = device
        self.memory_efficient = memory_efficient
        self.minibatch_size = minibatch_size
        self.amp_dtype = amp_dtype
        self.conf_percentile = conf_percentile
        self.max_points = max_points
        self.seed = seed
        self.model = model

    @property
    def licence(self) -> str:
        return "CC-BY-NC-4.0" if self.checkpoint == NC_CHECKPOINT else "Apache-2.0"

    @property
    def commercial_safe(self) -> bool:
        """True for the Apache-2.0 checkpoint (a local path is assumed to be the user's own)."""
        return self.checkpoint != NC_CHECKPOINT

    def config(self) -> dict[str, Any]:
        """Settings that change the output (recon cache key)."""
        return {
            "checkpoint": self.checkpoint,
            "input_size": SIZE,
            "preprocess": "crop@518, dinov2 norm",
            "memory_efficient": self.memory_efficient,
            "minibatch_size": self.minibatch_size,
            "amp_dtype": self.amp_dtype,
            "apply_mask": True,
            "mask_edges": True,
            "conf_percentile": self.conf_percentile,
            "max_points": self.max_points,
        }

    def load(self) -> None:
        if self.model is not None:
            return
        from mapanything.models import MapAnything  # type: ignore[import-not-found]

        self.model = MapAnything.from_pretrained(self.checkpoint).to(self.device).eval()

    def views(self, image_paths: Sequence[Path]) -> list[dict[str, Any]]:
        """VGGT crop preprocessing at 518 px, DINOv2-normalised, in MapAnything's view schema."""
        from countonce.recon.vggt import load_images_at  # torch is imported here, lazily

        imgs = load_images_at([Path(p) for p in image_paths], SIZE)  # (S,3,H,W) in [0,1]
        mean = imgs.new_tensor(DINO_MEAN).view(1, 3, 1, 1)
        std = imgs.new_tensor(DINO_STD).view(1, 3, 1, 1)
        imgs = (imgs - mean) / std
        h, w = int(imgs.shape[-2]), int(imgs.shape[-1])
        return [
            {
                "img": imgs[i : i + 1].to(self.device),
                "true_shape": np.array([[h, w]], np.int32),
                "idx": i,
                "instance": [str(i)],
                "data_norm_type": ["dinov2"],
            }
            for i in range(len(image_paths))
        ]

    def reconstruct(self, image_paths: list[Path]) -> Recon:
        self.load()
        assert self.model is not None
        paths = [Path(p) for p in image_paths]
        t0 = time.perf_counter()
        views = self.views(paths)
        preprocess_s = time.perf_counter() - t0
        try:
            t1 = time.perf_counter()
            preds = self.model.infer(
                views,
                memory_efficient_inference=self.memory_efficient,
                minibatch_size=self.minibatch_size,
                use_amp=True,
                amp_dtype=self.amp_dtype,
                apply_mask=True,
                mask_edges=True,
            )
            forward_s = time.perf_counter() - t1
        except Exception as exc:  # noqa: BLE001 - OOM/driver errors become a failed recon
            if "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError":
                return Recon.failure(self.name, paths, "cuda_oom")
            raise
        recon = preds_to_recon(
            preds,
            paths,
            method=self.name,
            conf_percentile=self.conf_percentile,
            max_points=self.max_points,
            seed=self.seed,
        )
        recon.runtime_s = forward_s
        recon.timings = {"preprocess_s": preprocess_s, "forward_s": forward_s}
        recon.extra["config"] = self.config()
        recon.extra["licence"] = self.licence
        return recon
