"""End-to-end pipeline: ingest -> detect -> recon -> lift -> associate -> export (PLAN 8.11)."""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from countonce.confidence import k_grid, sensitivity_range, threshold_grid
from countonce.config import Config
from countonce.conformal import CalibrationArtifact, interval_from_artifact, resolve_method
from countonce.detect.base import (
    Detector,
    Exemplar,
    filter_by_exemplar_size,
    filter_by_score,
    nms_per_frame,
)
from countonce.detect.cache import CachedDetector, DetectionCache
from countonce.detect.masks import MaskCache, SamMaskProducer, attach_masks, build_mask_producer
from countonce.detect.prompts import (
    ParsedPrompt,
    detect_with_negatives,
    negatives_supported,
    parse_prompt,
    with_exclusions,
)
from countonce.errors import ErrorCode, MediaError, MovingSceneError
from countonce.explain import build_camera_records, build_detection_records
from countonce.export import export_all
from countonce.ingest.frames import IMAGE_EXTS, drop_blurry, extract_frames
from countonce.ingest.privacy import (
    PrivacyRegionDetector,
    blur_image_file,
    build_privacy_detector,
)
from countonce.ingest.sanitize import SanitizeReport, sanitize_image, validate_video
from countonce.ingest.select import cap_frames, drop_near_duplicates
from countonce.lift import LiftKwargs, apply_lift_region, compute_scene_scale, lift_detections
from countonce.merge.appearance import load_extractor
from countonce.merge.base import Associator
from countonce.merge.cluster import V1Associator
from countonce.merge.match import V2Associator, V2Config
from countonce.merge.sync import SyncAssociator
from countonce.merge.visibility import SingletonPruneConfig, SingletonPruningAssociator
from countonce.monitor import tracing
from countonce.oom import Attempt, RungUnavailable, free_cache, run_with_oom_ladder
from countonce.optim import check_sdpa, configure_inference, wrap_detector
from countonce.provenance import run_metadata
from countonce.recon.base import Reconstructor
from countonce.recon.cache import CachedReconstructor, ReconCache
from countonce.recon.chunked import ChunkedReconstructor
from countonce.storage.factory import cache_kwargs
from countonce.types import (
    CountResult,
    Detection,
    Frame,
    Interval,
    LiftedDetection,
    ModelVersions,
)
from countonce.types import Recon as DenseRecon
from countonce.uncertainty import annotate as annotate_uncertainty
from countonce.warnings import (
    assess_quality,
    moving_scene_check,
    negatives_ignored_warning,
    zero_count_warning,
)

log = logging.getLogger(__name__)

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def collect_paths(
    inputs: list[Path] | Path,
    out_dir: Path,
    fps: float,
    report: SanitizeReport | None = None,
) -> list[Path]:
    """Expand a directory, video file or list of images into an ordered image list.

    Images are re-written without EXIF/GPS into ``out_dir/sanitized`` before anything else sees
    them (PLAN 14.8); videos are probed first. Typed ``MediaError`` on bad media.
    """
    items = [Path(inputs)] if isinstance(inputs, (str, Path)) else [Path(p) for p in inputs]
    clean_root = out_dir / "sanitized"
    paths: list[Path] = []
    for i, item in enumerate(items):
        if item.is_dir():
            for p in sorted(p for p in item.iterdir() if p.suffix.lower() in IMAGE_EXTS):
                paths.append(sanitize_image(p, clean_root / str(i), report=report))
        elif not item.exists():
            raise FileNotFoundError(f"missing input: {item}")
        elif item.suffix.lower() in VIDEO_EXTS:
            validate_video(item, report=report)
            paths += extract_frames(item, out_dir / "frames", fps)
        else:  # images, and anything unsupported -> ERR_UNSUPPORTED_MEDIA
            paths.append(sanitize_image(item, clean_root / str(i), report=report))
    if not paths:
        raise MediaError("no input images found", code=ErrorCode.ERR_TOO_FEW_FRAMES)
    return paths


def apply_privacy_blur(
    paths: list[Path], config: Config, out_dir: Path, detector: PrivacyRegionDetector | None = None
) -> tuple[list[Path], dict[Path, np.ndarray]]:
    """Blur face/plate regions (after sanitization); returns new paths and ``path -> mask``."""
    det = detector if detector is not None else build_privacy_detector(config.privacy_model_path)
    new_paths, masks = [], {}
    for p in paths:
        dest, mask = blur_image_file(p, out_dir / "privacy", det, config.privacy_blur_sigma)
        new_paths.append(dest)
        masks[dest] = mask
    return new_paths, masks


def make_frames(
    paths: list[Path],
    preprocess_mode: str | None = None,
    masks: dict[Path, np.ndarray] | None = None,
) -> list[Frame]:
    """Frames at native size. With a backbone ``preprocess_mode`` ("crop"/"pad") each frame also
    gets the exact `GridMap` onto that backbone's input grid (PLAN 8.1)."""
    from PIL import Image

    from countonce.ingest.frames import backbone_grid_map

    frames = []
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            w, h = im.size
        gm = backbone_grid_map(w, h, preprocess_mode) if preprocess_mode else None
        pm = masks.get(p) if masks else None
        frames.append(
            Frame(id=i, path=p, width=w, height=h, sha256=_sha256(p), privacy_mask=pm, grid_map=gm)
        )
    return frames


def regrid_frames(frames: list[Frame], mode: str | None, rec: object) -> list[Frame]:
    """Frames whose ``grid_map`` matches the reconstructor's current (lowered) input tier."""
    target = getattr(rec, "grid_target", None)
    if not mode or target is None:
        return frames
    from countonce.ingest.frames import backbone_grid_map

    return [replace(f, grid_map=backbone_grid_map(f.width, f.height, mode, target)) for f in frames]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exemplar_only(prompt: str, config: Config) -> bool:
    return config.exemplar is not None and not prompt.strip()


def check_query(prompt: str, config: Config) -> None:
    """A run needs a text prompt, an exemplar box, or both."""
    if not prompt.strip() and config.exemplar is None:
        raise ValueError(
            "nothing to count: give a text prompt, an exemplar box (photo_index + box), or both"
        )


def build_exemplar_detector(config: Config) -> Detector:
    """Detector for an exemplar-only query: always an image-guided one (OWLv2)."""
    if config.tile_size > 0:
        raise ValueError("tiling is not supported for an exemplar-only query (tile_size: 0)")
    if config.detector == "owlv2":
        return _build_base_detector(config)
    # the configured text detector cannot take an exemplar alone
    from countonce.detect.owlv2 import Owlv2Detector

    log.info("exemplar-only query: using owlv2 image-guided detection, not %s", config.detector)
    return Owlv2Detector()  # type: ignore[return-value]


def build_detector(config: Config) -> Detector:
    det = _build_base_detector(config)
    if config.tile_size <= 0:
        return det
    from countonce.detect.tiling import TiledDetector

    return TiledDetector(  # type: ignore[return-value]
        det, tile_size=config.tile_size, tile_overlap=config.tile_overlap, merge=config.tile_merge
    )


def _build_base_detector(config: Config) -> Detector:
    if config.detector in ("gdino", "groundingdino"):
        from countonce.detect.groundingdino import GroundingDinoDetector

        return GroundingDinoDetector(**config.detector_options)
    if config.detector == "owlv2":
        from countonce.detect.owlv2 import Owlv2Detector

        return Owlv2Detector(**config.detector_options)  # type: ignore[return-value]
    if config.detector == "countgdpp":
        # CountGD++ (MIT, HF nikigoli/CountGDPlusPlus): native negative text + visual exemplars.
        from countonce.detect.countgdpp import CountGDPPDetector

        return CountGDPPDetector(**config.detector_options)
    if config.detector == "countgd":
        from countonce.errors import PlannedComponentError

        raise PlannedComponentError(
            "detector 'countgd' is planned, not implemented (the forward pass is a stub); use "
            "'countgdpp' (CountGD++) or 'gdino' (the default). See docs/STATUS.md."
        )
    if config.detector == "sam3":
        # SAM 3 (facebook/sam3, gated, SAM License): noun-phrase + in-image exemplar boxes, masks.
        from countonce.detect.sam3 import Sam3Detector

        return Sam3Detector(**config.detector_options)  # type: ignore[return-value]
    if config.detector == "color_blob":  # test backend only (docs/DEVIATIONS.md)
        from countonce.detect.color_blob import ColorBlobDetector

        return ColorBlobDetector(**config.detector_options)
    if config.detector == "oracle":  # evaluation only: true boxes from a file (bench.oracle)
        from countonce.detect.oracle import OracleDetector

        return OracleDetector(**config.detector_options)
    raise NotImplementedError(f"detector {config.detector!r} is not implemented yet")


def build_reconstructor(config: Config) -> Reconstructor:
    if config.backbone in ("vggt", "colmap", "mapanything"):
        from countonce.recon.adapter import load_method

        return load_method(config.backbone, **config.backbone_options)
    if config.backbone == "fixture":  # test backend only (docs/DEVIATIONS.md)
        from countonce.recon.fixture import FixtureReconstructor

        if "scene" not in config.backbone_options:
            raise ValueError("backbone 'fixture' needs backbone_options.scene (a scene.json path)")
        return FixtureReconstructor(**config.backbone_options)
    raise NotImplementedError(f"backbone {config.backbone!r} is not implemented yet")


def _chunk_cap(config: Config) -> int | None:
    """Frames per chunk: explicit ``chunk_size``, else the memory-guard calibration, else None."""
    if config.chunk_size > 0:
        return config.chunk_size
    from countonce.recon.profiling import max_frames_from_profile

    dtype = config.backbone_options.get("weights_dtype", "bf16")
    return max_frames_from_profile(dtype)


def _make_associator(config: Config, k: float) -> Associator:
    """Associator at strictness ``k``, wrapped by the motion filter and then the Gate G-A
    singleton pruning when they are enabled (pruning outermost, so its audit survives)."""
    inner = _make_base_associator(config, k)
    if config.motion_filter:
        from countonce.merge.motion import MotionAwareAssociator, MotionConfig

        cfg = MotionConfig(
            residual_norm=config.motion_residual_norm,
            min_agree=config.motion_min_agree,
            min_views=config.motion_min_views,
            conf_factor=config.motion_conf_factor,
        )
        inner = MotionAwareAssociator(inner, cfg)
    prune = singleton_prune_config(config)
    if not prune.active:
        return inner
    return SingletonPruningAssociator(inner, prune)


def singleton_prune_config(config: Config) -> SingletonPruneConfig:
    """``Config`` -> the Gate G-A pruning settings (inactive unless switched on)."""
    return SingletonPruneConfig(
        prune_unoccluded_singletons=config.prune_unoccluded_singletons,
        min_clear_views=config.prune_min_clear_views,
        occlusion_tol=config.prune_occlusion_tol,
        detection_radius=config.prune_detection_radius,
        max_support_frac=config.prune_max_support_frac,
        min_views=config.min_views,
        min_views_by_k=dict(config.min_views_by_k) or None,
    )


def _make_base_associator(config: Config, k: float) -> Associator:
    """Associator at strictness ``k``: v1 uses it directly, v2 scales its reprojection gate."""
    if config.assoc == "v1":
        return V1Associator(k=k, cannot_link=config.cannot_link)
    base = V2Config()
    gate0 = config.v2_gate if config.v2_gate is not None else base.max_reproj_norm
    gate = gate0 * k / config.merge_k
    v2cfg = V2Config(
        **{
            **base.__dict__,
            "max_reproj_norm": gate,
            "depth_tol": config.v2_depth_tol if config.v2_depth_tol is not None else base.depth_tol,
            "cannot_link": config.cannot_link,
            "use_appearance": config.appearance,
            "hallucination": config.hallucination,
            "hallucination_min_expected": config.hallucination_min_expected,
            "hallucination_max_views": config.hallucination_max_views,
        }
    )
    extractor = None
    if config.appearance and config.appearance_model is not None:
        extractor = load_extractor(config.appearance_model)
    if config.assoc == "v3":
        from countonce.merge.v3 import V3Associator, load_cached

        # k is the sensitivity grid's merge strictness: larger k merges more, so the match
        # probability threshold drops (0.5 at the configured merge_k).
        thr = min(max(1.0 - 0.5 * k / config.merge_k, 0.05), 0.95)
        return V3Associator(model=load_cached(config.v3_checkpoint), threshold=thr)
    if config.assoc == "v4":
        from countonce.merge.triangulate import V4Associator, V4Config

        scale = k / config.merge_k  # larger k merges more: both relative radii scale with it
        return V4Associator(
            V4Config(
                epi_thr=config.v4_epi_thr * scale,
                sim_weight=config.v4_sim_weight,
                support_weight=config.v4_support_weight,
                reproj_thr=config.v4_reproj_thr,
                merge_radius=config.v4_merge_radius * scale,
                moving_resid=config.v4_moving_resid,
                trim_frac=config.v4_trim_frac,
                centre=config.v4_centre,
                cannot_link=config.cannot_link,
                use_appearance=config.appearance,
                depth_pregate=config.depth_pregate,
                pregate_radius=config.depth_pregate_radius,
            ),
            extractor,
        )
    if config.assoc == "learned":
        return _make_learned_associator(config, k)
    if config.assoc == "v6":
        from countonce.merge.v6 import V6Associator, V6Config

        scale = k / config.merge_k  # as v4: larger k merges more
        return V6Associator(
            V6Config(
                epi_thr=config.v4_epi_thr * scale,
                sim_weight=config.v4_sim_weight,
                support_weight=config.v4_support_weight,
                reproj_thr=config.v4_reproj_thr,
                merge_radius=config.v4_merge_radius * scale,
                moving_resid=config.v4_moving_resid,
                cannot_link=config.cannot_link,
                use_appearance=config.appearance,
                refine_poses=config.v6_refine_poses,
                gate_mode=config.v6_gate_mode,
                alpha=config.v6_alpha,
                gate_cap=config.v6_gate_cap,
                robust=config.v6_robust,
                outlier_frac=config.v6_outlier_frac,
                attach_ejected=config.v6_attach_ejected,
                depth_pregate=config.depth_pregate,
                pregate_radius=config.depth_pregate_radius,
            ),
            extractor,
        )
    if config.assoc == "sync":
        return SyncAssociator(v2_config=v2cfg, extractor=extractor)
    if config.assoc == "cdog":
        # comparison baseline kept under bench/ (re-implemented from the paper; the original has
        # no licence), imported only when selected. Like the other gates, tau scales with k.
        from bench.baselines_cdog import CDOGAssociator, CDOGConfig

        return CDOGAssociator(
            CDOGConfig(
                tau_px=config.cdog_tau_px * k / config.merge_k,
                delta=config.cdog_delta,
                iqr_alpha=config.cdog_iqr_alpha,
            ),
            v2_config=v2cfg,
        )
    return V2Associator(v2cfg, extractor)


def _make_learned_associator(config: Config, k: float) -> Associator:
    """``assoc: learned``: v4 with ``score_pairs`` probabilities as the pair cost.

    Candidate gating, union-find, one box per photo and the track checks are v4's, with the same
    k scaling. The probability threshold is ``learned_matcher.threshold`` at ``merge_k`` and drops
    as ``k`` grows (larger k merges more), clipped to [0.05, 0.95] off the default cell.
    """
    from countonce.merge.learned import score as learned_score
    from countonce.merge.learned.associator import LearnedAssociator
    from countonce.merge.triangulate import V4Config

    spec = config.learned_matcher
    checkpoint = learned_score.require_checkpoint(spec.checkpoint)
    scale = k / config.merge_k
    thr = spec.threshold
    if scale != 1.0:
        thr = min(max(1.0 - (1.0 - spec.threshold) * scale, 0.05), 0.95)

    def scorer(pairs: Sequence[learned_score.CandidatePair]) -> np.ndarray:
        # looked up at call time so tests can monkeypatch ``score.score_pairs``
        return learned_score.score_pairs(pairs, checkpoint)

    return LearnedAssociator(
        scorer,
        threshold=thr,
        config=V4Config(
            epi_thr=config.v4_epi_thr * scale,
            reproj_thr=config.v4_reproj_thr,
            merge_radius=config.v4_merge_radius * scale,
            moving_resid=config.v4_moving_resid,
            trim_frac=config.v4_trim_frac,
            centre=config.v4_centre,
            cannot_link=config.cannot_link,
            depth_pregate=config.depth_pregate,
            pregate_radius=config.depth_pregate_radius,
        ),
    )


def make_count_at(
    config: Config,
    raw_detections: list[Detection],
    lifted: list[LiftedDetection],
    default_count: int,
    recon: DenseRecon,
    frame_map: dict[int, Frame],
    lift_kw: LiftKwargs,
) -> Callable[[float, float], int]:
    """``count_at(k, threshold)`` for the sensitivity sweep, without repeated work.

    Lifting a detection does not depend on the score threshold, so each detection is lifted at most
    once (the default-threshold ``lifted`` list seeds the cache) and every threshold just selects
    from it. Counts are memoised per ``(k, threshold)`` and the default cell is the count the
    pipeline already computed, so the sweep never re-associates it. Results equal
    ``make_count_at_reference`` exactly (``tests/test_confidence_sweep_equiv.py``).
    """
    lift_cache: dict[tuple[int, str], LiftedDetection] = {
        (ld.det.frame_id, ld.det.id): ld for ld in lifted
    }
    by_thr: dict[float, list[LiftedDetection]] = {config.score_threshold: lifted}
    counts: dict[tuple[float, float], int] = {
        (float(config.merge_k), float(config.score_threshold)): default_count
    }

    def lifted_at(thr: float) -> list[LiftedDetection]:
        if thr not in by_thr:
            kept = apply_lift_region(filter_by_score(raw_detections, thr), config.lift_region)[0]
            missing = [d for d in kept if (d.frame_id, d.id) not in lift_cache]
            for ld in lift_detections(missing, recon, frame_map, **lift_kw):
                lift_cache[(ld.det.frame_id, ld.det.id)] = ld
            by_thr[thr] = [lift_cache[(d.frame_id, d.id)] for d in kept]
        return by_thr[thr]

    def count_at(k: float, thr: float) -> int:
        key = (float(k), float(thr))
        if key not in counts:
            assoc = _make_associator(config, k)
            counts[key] = len(assoc.associate(lifted_at(thr), recon, frame_map).instances)
        return counts[key]

    return count_at


def make_count_at_reference(
    config: Config,
    raw_detections: list[Detection],
    lifted: list[LiftedDetection],
    recon: DenseRecon,
    frame_map: dict[int, Frame],
    lift_kw: LiftKwargs,
) -> Callable[[float, float], int]:
    """The original sweep: re-lifts per threshold and re-associates every cell (for tests)."""
    lift_by_thr = {config.score_threshold: lifted}

    def count_at(k: float, thr: float) -> int:
        if thr not in lift_by_thr:
            kept = apply_lift_region(filter_by_score(raw_detections, thr), config.lift_region)[0]
            lift_by_thr[thr] = lift_detections(kept, recon, frame_map, **lift_kw)
        assoc = _make_associator(config, k)
        return len(assoc.associate(lift_by_thr[thr], recon, frame_map).instances)

    return count_at


def lift_kwargs(config: Config, recon: DenseRecon) -> LiftKwargs:
    """Lift thresholds from the config; sparse (COLMAP) input gets a lower pixel floor."""
    sparse = recon.backbone == "colmap"
    kw: LiftKwargs = {}
    min_px = config.lift_min_pixels
    if min_px is None and sparse:
        min_px = 3
    pct = config.lift_conf_percentile
    if pct is None and sparse:
        pct = 0.0
    if min_px is not None:
        kw["min_pixels"] = min_px
    if pct is not None:
        kw["conf_percentile"] = pct
    return kw


_STAGES = (
    ("ingest", "ingest"),
    ("detect", "detect"),
    ("recon", "reconstruct"),
    ("associate", "associate"),
    ("confidence", "confidence"),
)  # CountResult.timings key -> span name


class _Marks:
    """The ``timings`` dict plus tracing: each stage is timed once, and that reading is the span."""

    def __init__(self, t0: float) -> None:
        self.timings: dict[str, float] = {}
        self.cursor = t0  # end of the last finished stage

    def mark(self, key: str, start: float) -> None:
        end = time.perf_counter()
        self.timings[key] = end - start
        tracing.record_span(dict(_STAGES)[key], start, end)
        self.cursor = end

    def fail(self, exc: BaseException) -> None:
        """Attribute an exception to the first stage that never finished."""
        for key, name in _STAGES:
            if key not in self.timings:
                tracing.record_span(name, self.cursor, time.perf_counter(), error=exc)
                return


def run(
    inputs: list[Path] | Path,
    prompt: str,
    config: Config,
    *,
    detector: Detector | None = None,
    reconstructor: Reconstructor | None = None,
    export: bool = True,
    privacy_detector: PrivacyRegionDetector | None = None,
    negatives: Sequence[str] = (),
) -> CountResult:
    """Count distinct instances of ``prompt`` in the images/video at ``inputs``.

    ``detector`` / ``reconstructor`` override the config-selected backends (tests, notebooks);
    ``privacy_detector`` likewise overrides the model-file detector used when ``privacy_blur``.
    ``negatives`` are explicit "do not count" phrases: they join any written in the prompt and a
    box better explained by one of them is dropped before the 3D merge. The phrases actually
    applied are reported in ``CountResult.negative_prompts`` (empty when the detector cannot
    score phrases; a ``negative_prompts_ignored`` warning says so).
    With tracing active (a worker trace, or ``config.tracing``) the stages become spans.
    """
    cfg = tracing.TracingConfig.from_dict(config.tracing)
    with tracing.trace(Path(config.out_dir).name or "run", cfg, name="pipeline.run"):
        marks = _Marks(time.perf_counter())
        try:
            return _run(
                inputs,
                prompt,
                config,
                marks,
                detector,
                reconstructor,
                export,
                privacy_detector,
                negatives,
            )
        except BaseException as exc:
            marks.fail(exc)
            raise


def _run(
    inputs: list[Path] | Path,
    prompt: str,
    config: Config,
    marks: _Marks,
    detector: Detector | None,
    reconstructor: Reconstructor | None,
    export: bool,
    privacy_detector: PrivacyRegionDetector | None,
    negatives: Sequence[str] = (),
) -> CountResult:
    check_query(prompt, config)
    if config.assoc not in ("v1", "v2", "v3", "v4", "v6", "sync", "cdog", "learned"):
        raise NotImplementedError(f"associator {config.assoc!r} is not implemented yet")
    if config.assoc == "v3":
        from countonce.merge.v3 import require_checkpoint

        require_checkpoint(config.v3_checkpoint)  # fail before any expensive stage
    if config.assoc == "learned":
        from countonce.merge.learned.score import require_checkpoint as require_learned

        require_learned(config.learned_matcher.checkpoint)  # fail before any expensive stage
    timings = marks.timings
    t0 = time.perf_counter()

    # Ingest
    out_dir = Path(config.out_dir)
    sanitize_report = SanitizeReport()
    paths = collect_paths(inputs, out_dir, config.fps, sanitize_report)
    exemplar_path: Path | None = None
    if config.exemplar is not None:
        if config.exemplar.photo_index >= len(paths):
            raise ValueError(
                f"exemplar photo_index {config.exemplar.photo_index} is out of range "
                f"({len(paths)} input photos)"
            )
        exemplar_path = paths[config.exemplar.photo_index]
    if config.blur_threshold > 0:
        paths, _ = drop_blurry(paths, config.blur_threshold)
    if config.dedup_threshold > 0:
        n_before = len(paths)
        paths, _ = drop_near_duplicates(paths, config.dedup_threshold)
        if n_before > 1 and len(paths) == 1:
            log.warning(
                "near-duplicate filter kept 1 of %d frames; multi-view geometry is unused "
                "(lower dedup_threshold, or 0 to disable, if the views differ)",
                n_before,
            )
    if config.max_frames > 0:
        paths = cap_frames(paths, config.max_frames)
    if not paths:
        raise ValueError("no frames left after filtering")
    privacy_masks = None
    if config.privacy_blur:
        paths, privacy_masks = apply_privacy_blur(paths, config, out_dir, privacy_detector)
    rec = reconstructor if reconstructor is not None else build_reconstructor(config)
    configure_inference(rec, config, "recon")
    if config.sdpa_check:
        check_sdpa("reconstructor")
    frames = make_frames(paths, getattr(rec, "preprocess_mode", None), privacy_masks)
    exemplars: list[Exemplar] | None = None
    if config.exemplar is not None:
        ex_frame = next((f for f in frames if f.path == exemplar_path), None)
        if ex_frame is None:
            raise ValueError(
                f"exemplar photo {exemplar_path} was dropped by blur/duplicate/frame-cap "
                "filtering; pick another photo or relax the filters"
            )
        x0, y0, x1, y1 = config.exemplar.box
        if x1 > ex_frame.width or y1 > ex_frame.height:
            raise ValueError(
                f"exemplar box {config.exemplar.box} lies outside photo "
                f"{config.exemplar.photo_index} ({ex_frame.width}x{ex_frame.height})"
            )
        exemplars = [Exemplar(ex_frame.id, (x0, y0, x1, y1), ex_frame.path, ex_frame.sha256)]
    marks.mark("ingest", t0)

    # Detect
    t = time.perf_counter()
    if detector is not None:
        det = detector
    elif exemplar_only(prompt, config):
        det = build_exemplar_detector(config)
    else:
        det = build_detector(config)
    configure_inference(det, config, "detector")
    base_det = det  # wrappers hide capability flags
    det = wrap_detector(det, config)
    if config.cache_dir is not None:
        det = CachedDetector(
            det, DetectionCache(Path(config.cache_dir) / "detect", **cache_kwargs("detect"))
        )

    if not prompt.strip():
        parsed = ParsedPrompt([], [], "")  # exemplar-only
    elif config.negative_prompts:
        parsed = parse_prompt(prompt)
    else:
        parsed = ParsedPrompt([prompt], [], prompt)
    parsed = with_exclusions(parsed, negatives)
    neg_warnings: list[dict[str, str]] = []
    use_negatives = parsed.has_negatives
    if use_negatives and not negatives_supported(base_det):
        log.warning(
            "detector %s has no phrase scores; ignoring negative prompts %s",
            base_det.name,
            parsed.negatives,
        )
        neg_warnings.append(negatives_ignored_warning(base_det.name, parsed.negatives))
        use_negatives = False
    detect_prompt = parsed.positive_prompt if parsed.has_negatives else prompt
    if not use_negatives and parsed.has_negatives:
        detect_prompt = prompt  # nothing is stripped when negatives cannot be applied

    def run_detect(fr: list[Frame]) -> list[Detection]:
        if use_negatives:
            return detect_with_negatives(det, fr, parsed, config.negative_margin, exemplars)
        if exemplars:
            return det.detect(fr, detect_prompt, exemplars)
        return det.detect(fr, detect_prompt)

    def detect_stage(att: Attempt) -> list[Detection]:
        if att.resolution_scale < 1.0:
            raise RungUnavailable("detectors have no resolution control")
        if att.chunk_size is None:
            return run_detect(frames)
        out: list[Detection] = []  # smaller detector batch; free memory between batches
        for i in range(0, len(frames), att.chunk_size):
            out.extend(run_detect(frames[i : i + att.chunk_size]))
            free_cache()
        return out

    raw_detections = run_with_oom_ladder(
        detect_stage, stage_name="detect", n_frames=len(frames), resolution_tiers=()
    ).value
    if config.masks != "none":
        producer = build_mask_producer(config.masks, config.mask_checkpoint, config.mask_max_side)
        if isinstance(producer, SamMaskProducer):
            producer.model_cfg = producer.version = config.mask_model_cfg
        if producer is not None:
            mask_cache = MaskCache(Path(config.cache_dir) / "masks") if config.cache_dir else None
            # all raw detections, so the sensitivity sweep over thresholds also has masks
            raw_detections = attach_masks(
                raw_detections, frames, producer, f"{det.name}@{det.version}", mask_cache
            )
    if exemplars and config.exemplar_size_band is not None:
        raw_detections = filter_by_exemplar_size(
            raw_detections, exemplars[0].box_xyxy, config.exemplar_size_band
        )
    raw_detections = nms_per_frame(raw_detections, config.nms_iou)
    detections = filter_by_score(raw_detections, config.score_threshold)
    marks.mark("detect", t)

    # Reconstruct, under the OOM degradation ladder (rung 0 = the configured run, unchanged)
    t = time.perf_counter()
    with_raising = getattr(rec, "with_oom_raising", None)
    base_rec = with_raising() if with_raising is not None else rec  # OOM must reach the ladder
    cache_dir = Path(config.cache_dir) if config.cache_dir is not None else None

    def recon_stage(att: Attempt) -> tuple[DenseRecon, str | None, bool, list[Frame]]:
        r = base_rec
        stage_frames = frames
        if att.resolution_scale < 1.0:
            with_res = getattr(r, "with_resolution_scale", None)
            if with_res is None:
                raise RungUnavailable("backbone has no resolution control")
            r = with_res(att.resolution_scale)
            stage_frames = regrid_frames(frames, getattr(rec, "preprocess_mode", None), r)
        if att.chunk_size is not None:
            # a ladder chunk can be smaller than the configured overlap; keep overlap < chunk
            overlap = max(2, min(config.chunk_overlap, att.chunk_size - 1))
            r = ChunkedReconstructor(r, att.chunk_size, overlap, config.chunk_stitch)
        elif config.chunked_recon:
            cap = _chunk_cap(config)
            if cap is not None:
                r = ChunkedReconstructor(r, cap, config.chunk_overlap, config.chunk_stitch)
        if cache_dir is not None:
            got = CachedReconstructor(
                r, ReconCache(cache_dir / "recon", **cache_kwargs("recon")), "0"
            ).reconstruct_cached(stage_frames)
            return got.recon, got.key, got.hit, stage_frames
        return r.reconstruct(stage_frames), None, False, stage_frames

    ladder = run_with_oom_ladder(recon_stage, stage_name="recon", n_frames=len(frames))
    recon, cache_key, cache_hit, frames = ladder.value
    marks.mark("recon", t)

    # Lift + associate
    t = time.perf_counter()
    lift_kw = lift_kwargs(config, recon)
    detections, lift_fallbacks = apply_lift_region(detections, config.lift_region)
    lifted = lift_detections(detections, recon, {f.id: f for f in frames}, **lift_kw)
    frame_map = {f.id: f for f in frames}
    clustered = _make_associator(config, config.merge_k).associate(lifted, recon, frame_map)
    marks.mark("associate", t)

    # Sensitivity range: re-count over a grid of merge strictness and detector threshold.
    t = time.perf_counter()
    count_at = make_count_at(
        config, raw_detections, lifted, len(clustered.instances), recon, frame_map, lift_kw
    )

    sens = sensitivity_range(
        count_at,
        k_grid(config.merge_k),
        threshold_grid(config.score_threshold),
        config.merge_k,
        config.score_threshold,
    )
    interval = sens.to_interval()
    interval_warnings: list[dict[str, str]] = []
    if config.interval_method != "sensitivity":
        art = _load_calibration(config)
        res = resolve_method(config.interval_method, art)
        if res.warning:
            interval_warnings.append(res.warning)
        if res.method != "sensitivity" and art is not None:
            lo, hi = interval_from_artifact(
                res.method,
                art,
                len(clustered.instances),
                sens.low,
                sens.high,
                config.interval_level,
                mu_at=lambda theta: _mu_at(art, theta, config, count_at),
            )
            interval = Interval(lo, hi, config.interval_level, res.method, art.n_calibration)
    marks.mark("confidence", t)

    per_frame: dict[int, int] = {f.id: 0 for f in frames}
    for ld in lifted:
        if ld.ok:
            per_frame[ld.det.frame_id] += 1

    count = len(clustered.instances)
    view_coverage = annotate_uncertainty(clustered.instances, recon.extrinsics)
    moving_warn, refuse_moving = (
        moving_scene_check(clustered.instances, config.warning_thresholds())
        if config.static_check != "off"
        else (None, False)
    )
    if refuse_moving and config.static_check == "refuse" and moving_warn is not None:
        raise MovingSceneError(moving_warn["message"], tip=moving_warn["fix"])
    quality = assess_quality(
        n_frames=len(frames),
        count=count,
        instances=clustered.instances,
        lifted=lifted,
        recon=recon,
        interval_low=sens.low,
        interval_high=sens.high,
        thresholds=config.warning_thresholds(),
    )
    zero_warn, below = zero_count_warning(
        prompt=prompt,
        count=count,
        interval_low=interval.low,
        raw_detections=raw_detections,
        threshold=config.score_threshold,
        thresholds=config.warning_thresholds(),
    )
    result = CountResult(
        prompt=prompt,
        negative_prompts=list(parsed.negatives) if use_negatives else [],
        count=count,
        interval=interval,
        confidence_method="sensitivity",
        warnings=quality
        + ([moving_warn] if moving_warn else [])
        + neg_warnings
        + interval_warnings
        + ([zero_warn] if zero_warn else []),
        model_versions=ModelVersions(
            detector=f"{det.name}@{det.version}", backbone=recon.backbone, associator=config.assoc
        ),
        input_hash=_input_hash(frames),
        recon_cache_key=cache_key,
        recon_cache_hit=cache_hit,
        zero_count=count == 0,
        instances=clustered.instances,
        coverage=view_coverage,
        per_frame_counts=per_frame,
        detection_status=clustered.detection_status,
        reject_reasons=clustered.reject_reasons,
        match_evidence=clustered.evidence,
        detections=build_detection_records(lifted, recon, frame_map, config.store_features),
        cameras=build_camera_records(recon),
        timings=timings,
        oom_fallback_rung=ladder.rung,
        peak_vram_mb=recon.peak_vram_mb,
        config={
            **run_metadata(config.to_dict()),
            "lift_fallbacks": lift_fallbacks,
            **({"pruning_audit": clustered.pruning_audit} if clustered.pruning_audit else {}),
            **({"below_threshold": below} if zero_warn else {}),
            "exif_stripped": sanitize_report.to_dict()["exif_stripped"],
            "sanitize": sanitize_report.to_dict(),
        },
    )
    timings["total"] = time.perf_counter() - t0

    if export:
        with tracing.span("export"):
            export_all(
                result,
                out_dir,
                frames=frames,
                detections=detections,
                scene_scale=compute_scene_scale(recon),
            )
    return result


def _load_calibration(config: Config) -> CalibrationArtifact | None:
    if config.calibration_path is None:
        return None
    return CalibrationArtifact.load(config.calibration_path)


def _mu_at(
    art: CalibrationArtifact, theta: float, config: Config, count_at: Callable[[float, float], int]
) -> float:
    """Count under the Jackknife+ tuned parameter (``k``: factor of ``merge_k``; ``scale``:
    multiplier of the default count)."""
    if art.tuned == "k":
        return float(count_at(config.merge_k * theta, config.score_threshold))
    if art.tuned == "scale":
        return theta * count_at(config.merge_k, config.score_threshold)
    raise ValueError(f"unknown tuned parameter {art.tuned!r}")


def _input_hash(frames: list[Frame]) -> str:
    from countonce.recon.cache import input_hash

    return input_hash(frames)
