"""Typed run configuration (docs/archive/PLAN.md section 8.11), loadable from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

if TYPE_CHECKING:
    from countonce.warnings import WarningThresholds

# "oracle" serves ground-truth boxes from a file (evaluation only: bench.oracle, docs/REPORT.md Q4)
DetectorName = Literal[
    "countgd", "gdino", "groundingdino", "countgdpp", "color_blob", "owlv2", "oracle", "sam3"
]
BackboneName = Literal["vggt", "vggt_omega", "vggt_t3", "colmap", "fixture", "mapanything"]
# "learned" is a plug-in point only (countonce/merge/learned/score.py): v1.0 counts with v4.
AssocName = Literal["v1", "v2", "v3", "v4", "v6", "sync", "cdog", "learned"]
HallucinationMode = Literal["off", "downweight", "drop"]
LiftRegion = Literal["mask", "box"]
MasksMode = Literal["none", "box_fill", "sam", "sam3"]
CompileModeName = Literal["off", "default", "reduce-overhead"]
IntervalMethodName = Literal["sensitivity", "conformal", "jackknife_plus"]


class ExemplarSpec(BaseModel):
    """A visual exemplar: an xyxy pixel box on one of the input photos.

    ``photo_index`` counts the collected input photos in sorted order, before blur / duplicate /
    frame-cap filtering; the box is in that photo's native pixels.
    """

    model_config = ConfigDict(extra="forbid")

    photo_index: int = Field(ge=0)
    box: tuple[float, float, float, float]

    @field_validator("box")
    @classmethod
    def _check_box(cls, v: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        if v[0] < 0 or v[1] < 0 or v[2] <= v[0] or v[3] <= v[1]:
            raise ValueError("exemplar box must be xyxy with 0 <= x0 < x1 and 0 <= y0 < y1")
        return v


class LearnedMatcherSpec(BaseModel):
    """``learned_matcher:`` block, read only by ``assoc: learned``.

    ``checkpoint`` is handed to ``countonce.merge.learned.score.score_pairs``; candidate pairs
    whose probability is at least ``threshold`` (at ``merge_k``; it drops as the sensitivity
    sweep's ``k`` grows) go on to v4's one-to-one assignment and union-find.
    """

    model_config = ConfigDict(extra="forbid")

    checkpoint: Path | None = None
    threshold: float = Field(0.5, ge=0, le=1)


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    detector: DetectorName = "gdino"
    backbone: BackboneName = "vggt"
    # PLAN 0.1 rule 1; chosen on Fuji-SfM validation windows (docs/DEVIATIONS.md).
    assoc: AssocName = "v2"

    # Ablation switches (PLAN 9.6). Defaults reproduce the shipped behaviour.
    cannot_link: bool = True  # v1/v2: never merge two detections from the same frame
    appearance: bool = True  # v2/sync: use Detection.feature (cost, gate, split check)
    # v2/sync: embed detections that carry no feature with this DINOv2 model. None (default)
    # computes nothing, so no detector in the repo gives the associator any appearance.
    appearance_model: Literal["dinov2_vits14"] | None = None
    # Natural-language prompts (PLAN 15): "red apples, not leaves" -> positives + negatives.
    # Off passes the prompt to the detector verbatim. A box is dropped when its best negative
    # phrase score exceeds its positive score by more than ``negative_margin``.
    negative_prompts: bool = True
    negative_margin: float = Field(0.0, ge=0)
    # Exemplar query (A3): count things that look like the boxed one. Alone (empty prompt) it
    # routes to the OWLv2 image-guided detector; with a prompt both are used. Detections whose
    # linear size (sqrt of box area) is outside ``exemplar_size_band`` x the exemplar's are dropped;
    # None disables the filter. Perspective changes apparent size, so the band is wide.
    exemplar: ExemplarSpec | None = None
    exemplar_size_band: tuple[float, float] | None = (0.5, 2.0)
    hallucination: HallucinationMode = "downweight"  # v2/sync: one-view ghost filter
    hallucination_min_expected: int = Field(2, ge=1)  # ghost: unmatched in >= this many views
    hallucination_max_views: int = Field(1, ge=1)  # ghost: seen in <= this many views
    lift_region: LiftRegion = "mask"  # "mask": use Detection.mask when present; "box": box centre
    # Mask producer run after detection (PLAN 8.2 masks.py): "none" leaves Detection.mask unset
    # (lifting falls back to the central box region), "box_fill" fills each box, "sam" prompts SAM 2
    # with each box and needs ``mask_checkpoint`` (and the ``sam2`` package), "sam3" prompts the
    # SAM 3 box head (facebook/sam3, gated) with each box; masks get long side <= mask_max_side.
    masks: MasksMode = "none"
    mask_max_side: int = Field(512, ge=64)  # "sam3" only: mask grid long side (memory bound)
    mask_checkpoint: Path | None = None
    mask_model_cfg: str = "sam2_hiera_s.yaml"
    # Dynamic-object residual filter (PLAN 8.3b): flag detections that do not reproject onto a
    # detection in the other views, downweight them and merge moving-object ghosts.
    motion_filter: bool = False
    motion_residual_norm: float = Field(0.5, gt=0)  # view agrees if residual / box size <= this
    motion_min_agree: float = Field(0.5, ge=0, le=1)  # flag if agreeing share of views is below
    motion_min_views: int = Field(2, ge=1)  # checked views needed before flagging
    motion_conf_factor: float = Field(0.5, ge=0, le=1)  # conf multiplier, fully flagged instance
    # C-DOG comparison baseline (assoc: cdog, bench/baselines_cdog.py): epipolar distance gate in
    # recon-grid pixels, neighbourhood-overlap threshold, IQR multiplier of the outlier filter.
    cdog_tau_px: float = Field(4.0, gt=0)
    cdog_delta: float = Field(0.5, ge=0, lt=1)
    cdog_iqr_alpha: float = Field(2.0, gt=0)

    # Ingest
    fps: float = Field(2.0, gt=0)  # video sampling rate
    max_frames: int = Field(32, ge=0)  # 0 = no cap
    dedup_threshold: float = Field(0.02, ge=0)  # near-duplicate frame filter; 0 = off
    blur_threshold: float = Field(0.0, ge=0)  # Laplacian variance floor; 0 = off

    # Chunked reconstruction (PLAN 8.3): stitch overlapping chunks when frames exceed the cap
    chunked_recon: bool = False
    chunk_size: int = Field(0, ge=0)  # 0 = use the memory-guard calibration (no chunking if none)
    chunk_overlap: int = Field(4, ge=2)  # shared frames between adjacent chunks
    chunk_stitch: Literal["chain", "pose_graph"] = "chain"  # pose_graph: global Sim(3) sync

    # Detect / lift / associate
    score_threshold: float = Field(0.3, ge=0, le=1)
    # Per-frame box NMS on raw detections (IoU above this drops the lower score); 0 = off.
    nms_iou: float = Field(0.0, ge=0, le=1)
    merge_k: float = Field(0.5, gt=0)  # v1 distance threshold, in object sizes
    # Lift rules; None = dense defaults (5 pixels, 30th percentile) or, for the sparse COLMAP
    # backbone, 3 pixels and no percentile cut.
    lift_min_pixels: int | None = Field(None, ge=1)
    lift_conf_percentile: float | None = Field(None, ge=0, le=100)
    # v2 reprojection gate in object sizes (V2Config.max_reproj_norm) at merge_k; None = 0.5.
    v2_gate: float | None = Field(None, gt=0)
    # v2 visibility depth-test tolerance in object sizes (V2Config.depth_tol); None = 1.0.
    v2_depth_tol: float | None = Field(None, gt=0)
    # v4 (triangulated association, countonce/merge/triangulate.py), all relative to box size.
    v4_epi_thr: float = Field(0.5, gt=0)  # epipolar distance gate at merge_k
    v4_sim_weight: float = Field(0.5, ge=0)  # DINOv2 crop dissimilarity weight in the pair cost
    v4_support_weight: float = Field(0.5, ge=0)  # third-view support weight in the pair cost
    v4_reproj_thr: float = Field(0.5, gt=0)  # track triangulation check
    v4_merge_radius: float = Field(0.5, gt=0)  # track-track merge radius in object sizes
    # v5 candidate: drop the worst floor(n * frac) boxes of a track of >= 4 before the reprojection
    # check (configs/pivot_a_v5.yaml); 0 = v4 behaviour.
    v4_trim_frac: float = Field(0.0, ge=0, lt=0.5)
    v4_moving_resid: float = Field(0.3, gt=0)  # A4: flag tracks with reprojection error / size >=
    # Q6: the 2D point v4 triangulates. "box" = box centre (v4 as shipped); "mask" = centroid of
    # Detection.mask where it is non-empty (box centre otherwise). Box size stays the scale.
    v4_centre: Literal["box", "mask"] = "box"
    # v6 (countonce/merge/v6.py): v4's pair matching plus four switches, each an ablation axis.
    # All four off = v4's union rule. Defaults are fixed a priori (docs/ABLATIONS_V6.md).
    v6_refine_poses: bool = True  # robust per-view camera refinement from 3+-view tracks
    v6_gate_mode: Literal["fixed", "noise"] = "noise"  # per-view gate from the fitted noise
    v6_alpha: float = Field(0.01, gt=0, lt=1)  # false-refusal rate the calibrated gate allows
    v6_gate_cap: float = Field(1.0, gt=0)  # box sizes; identifiability cap of the gate
    v6_robust: Literal["none", "msac"] = "msac"  # consensus track check instead of the max rule
    v6_outlier_frac: float = Field(0.25, ge=0, lt=0.5)  # most of a merged track ejected
    v6_attach_ejected: bool = True  # an ejected box left alone is a duplicate, not a new object
    # Gate G-A (countonce/merge/visibility.py), wraps any associator; everything off by default.
    # Visibility-gated singleton pruning: a one-view instance whose depth-lifted point lies in
    # clear, detection-free view of >= ``prune_min_clear_views`` other cameras is dropped as a
    # detector false positive (audited in result.json ``config.pruning_audit``). Occluded or
    # out-of-frame singletons are kept. Tolerances are in object sizes.
    prune_unoccluded_singletons: bool = False
    prune_min_clear_views: int = Field(3, ge=1)
    prune_occlusion_tol: float = Field(1.0, ge=0)
    prune_detection_radius: float = Field(1.0, gt=0)
    # prune only if at most this fraction of the clear views hold a nearby detection (v7 tunes it)
    prune_max_support_frac: float = Field(0.35, ge=0, lt=1)
    # Blunt view floor for ablations: drop instances seen in fewer views. ``min_views_by_k`` maps
    # the scene's view count to a floor (largest key <= n_views wins) and overrides ``min_views``.
    min_views: int = Field(1, ge=1)
    min_views_by_k: dict[int, int] = Field(default_factory=dict)
    # v4/v6: lift box centres by median box depth and refuse candidate pairs whose 3D points are
    # more than ``depth_pregate_radius`` object sizes apart before epipolar matching.
    depth_pregate: bool = False
    depth_pregate_radius: float = Field(2.0, gt=0)
    # Static-scene check (A4): "refuse" raises ERR_MOVING_SCENE above
    # ``warnings.moving_refuse_fraction`` flagged objects, "warn" only adds the warning, "off"
    # skips it. Benchmarks that must always produce a count can set "warn".
    static_check: Literal["refuse", "warn", "off"] = "refuse"
    interval_level: float = Field(0.9, gt=0, lt=1)
    # Interval method (PLAN 8.8). "conformal"/"jackknife_plus" need a calibration artifact
    # (bench.calibration + countonce.conformal.CalibrationArtifact JSON).
    interval_method: IntervalMethodName = "sensitivity"
    calibration_path: Path | None = None
    # Quality-warning threshold overrides (PLAN 8.9), keyed by WarningThresholds field name, e.g.
    # ``warnings: {min_frames: 4}``. configs/warnings.yaml (bench.tune_warnings) has the same shape.
    warnings: dict[str, float] = Field(default_factory=dict)
    # Pre-flight capture-check threshold overrides (countonce.ingest.preflight), PROVISIONAL.
    preflight: dict[str, float] = Field(default_factory=dict)
    # Stage tracing (countonce.monitor.tracing): {exporter: none|jsonl|otlp, dir: runs/traces}.
    # Empty means off. Not a result input; a worker traces by its own settings instead.
    tracing: dict[str, str] = Field(default_factory=dict)
    # Trained CountOnce-Match checkpoint (match.model.save_checkpoint); required for assoc: v3.
    v3_checkpoint: Path | None = None
    # Learned pair matcher (assoc: learned): a plug-in point, not implemented in v1.0. v1.0 uses
    # geometric matching (v4); a learned matcher is in progress (docs/REPORT.md, Q8).
    learned_matcher: LearnedMatcherSpec = Field(default_factory=LearnedMatcherSpec)

    # Persist Detection.feature vectors in result.json (schema 1.1) so "explain" can report the
    # appearance cosine. Off by default: embeddings are large.
    store_features: bool = False

    # Face/plate blur (PLAN 14.8). Off by default so bench pixels are untouched; when on, a
    # model file (OpenCV .xml cascade or .onnx face model) must be supplied: nothing is downloaded.
    privacy_blur: bool = False
    privacy_model_path: Path | None = None
    privacy_blur_sigma: float = Field(12.0, gt=0)

    # Backend options passed to the real detector / reconstructor (paths, device, ...)
    detector_options: dict[str, Any] = Field(default_factory=dict)
    # Tiled detection (countonce/detect/tiling.py): 0 = whole frame. Otherwise overlapping
    # ``tile_size`` px crops (plus the full frame), merged across seams by NMS or WBF.
    tile_size: int = Field(0, ge=0)
    tile_overlap: float = Field(0.2, ge=0, lt=1)
    tile_merge: Literal["nms", "wbf"] = "nms"
    backbone_options: dict[str, Any] = Field(default_factory=dict)

    # Inference optimization (PLAN 13 items 2-5). Defaults reproduce the shipped eager behaviour;
    # all switches are no-ops without CUDA.
    compile_reconstructor: CompileModeName = "off"  # torch.compile mode for the backbone
    compile_detector: CompileModeName = "off"
    detector_batch_size: int = Field(0, ge=0)  # frames per detector call; 0 = all at once
    preload_workers: int = Field(0, ge=0)  # frame-loader threads; 0 = load serially
    pin_memory: bool = False  # pin preloaded frame tensors (CUDA only)
    sdpa_check: bool = False  # log the attention kernel in use; warn on the math fallback

    # Output / caching
    out_dir: Path = Path("results")
    cache_dir: Path | None = None  # None = no stage caching

    @field_validator("exemplar_size_band")
    @classmethod
    def _check_band(cls, v: tuple[float, float] | None) -> tuple[float, float] | None:
        if v is not None and not 0 < v[0] <= v[1]:
            raise ValueError("exemplar_size_band must satisfy 0 < low <= high")
        return v

    @field_validator("warnings")
    @classmethod
    def _check_warning_keys(cls, v: dict[str, float]) -> dict[str, float]:
        from countonce.warnings import WarningThresholds

        bad = set(v) - set(WarningThresholds.__dataclass_fields__)
        if bad:
            raise ValueError(f"unknown warning threshold(s): {sorted(bad)}")
        return v

    @field_validator("preflight")
    @classmethod
    def _check_preflight_keys(cls, v: dict[str, float]) -> dict[str, float]:
        from countonce.ingest.preflight import PreflightThresholds

        bad = set(v) - set(PreflightThresholds.__dataclass_fields__)
        if bad:
            raise ValueError(f"unknown preflight threshold(s): {sorted(bad)}")
        return v

    @field_validator("tracing")
    @classmethod
    def _check_tracing(cls, v: dict[str, str]) -> dict[str, str]:
        from countonce.monitor.tracing import TracingConfig

        TracingConfig.from_dict(v)  # raises ValueError on a bad exporter or unknown key
        return v

    def warning_thresholds(self) -> WarningThresholds:
        """Default thresholds with this config's ``warnings:`` overrides applied."""
        from countonce.warnings import WarningThresholds

        return WarningThresholds.from_overrides(self.warnings)

    @classmethod
    def from_yaml(cls, path: Path | str) -> Config:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"{path}: expected a YAML mapping at the top level")
        return cls(**raw)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def with_overrides(self, **overrides: Any) -> Config:
        """Copy with non-None overrides applied (used by the CLI)."""
        data = self.model_dump()
        data.update({k: v for k, v in overrides.items() if v is not None})
        return Config(**data)
