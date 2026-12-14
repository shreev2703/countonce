"""Strict, versioned wire schemas (docs/archive/PLAN.md section 8.10).

Every persisted ``result.json`` / ``markers.json`` carries ``schema_version``.
Readers accept every older version through the ``UPGRADERS`` registry, so old
shared links and historical jobs keep loading after the pipeline moves on.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

CURRENT_VERSION = "1.2"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IntervalModel(_Strict):
    low: int
    high: int
    level: float = Field(gt=0.0, lt=1.0)
    method: str
    n_calibration: int | None = None


class ModelVersionsModel(_Strict):
    detector: str
    backbone: str
    associator: str
    calibration: str | None = None


class InstanceModel(_Strict):
    id: int
    xyz: tuple[float, float, float]
    size: float
    members: list[str]
    n_views: int
    conf: float = Field(ge=0.0, le=1.0)
    possibly_moving: bool = False
    tri_angle_deg: float | None = None
    reproj_err_rel: float | None = None
    seen_once: bool = False


class CoverageModel(_Strict):
    score: float = Field(ge=0.0, le=1.0)
    n_azimuth: int
    n_elevation: int
    bins_hit: int
    n_cameras: int


class MatchEvidenceModel(_Strict):
    det_a: str
    det_b: str
    dist_3d_norm: float
    reproj_error_px: float
    appearance_sim: float
    match_prob: float
    merged: bool
    reason: str


class DetectionRecordModel(_Strict):
    id: str
    frame_id: int
    view: int
    xyz: tuple[float, float, float] | None = None
    size: float | None = None
    uv: tuple[float, float] | None = None
    feature: list[float] | None = None


class CameraRecordModel(_Strict):
    view: int
    intrinsics: list[list[float]]
    extrinsics: list[list[float]]


class WarningModel(_Strict):
    code: str
    message: str
    fix: str | None = None


class ResultV1(_Strict):
    schema_version: str = "1.0"
    prompt: str
    negative_prompts: list[str] = []
    count: int = Field(ge=0)
    zero_count: bool = False
    interval: IntervalModel
    confidence_method: str
    model_versions: ModelVersionsModel
    input_hash: str
    recon_cache_key: str | None = None
    recon_cache_hit: bool = False
    oom_fallback_rung: int = 0
    peak_vram_mb: float = 0.0
    timings: dict[str, float] = {}
    config: dict[str, Any] = {}
    instances: list[InstanceModel] = []
    per_frame_counts: dict[str, int] = {}
    detection_status: dict[str, str] = {}
    reject_reasons: dict[str, str] = {}
    match_evidence: list[MatchEvidenceModel] = []
    warnings: list[WarningModel] = []


class ResultV11(ResultV1):
    """1.1 adds per-detection geometry and cameras (append-only)."""

    schema_version: str = "1.1"
    detections: list[DetectionRecordModel] = []
    cameras: list[CameraRecordModel] = []


class ResultV12(ResultV11):
    """1.2: A4 ``moving_objects`` warning / ERR_MOVING_SCENE refusal, A6 uncertainty fields.

    Additive and optional: per-instance ``tri_angle_deg``, ``reproj_err_rel``, ``seen_once`` and
    scene ``coverage`` (absent in older files, defaults apply).
    """

    schema_version: str = "1.2"
    coverage: CoverageModel | None = None


class MarkerModel(_Strict):
    id: int
    xyz: tuple[float, float, float]
    size: float
    conf: float = Field(ge=0.0, le=1.0)
    n_views: int
    members: list[str]
    possibly_moving: bool = False
    tri_angle_deg: float | None = None
    reproj_err_rel: float | None = None
    seen_once: bool = False


class MarkersV1(_Strict):
    schema_version: str = "1.2"
    count: int = Field(ge=0)
    interval_low: int
    interval_high: int
    scene_scale: float | None = None
    markers: list[MarkerModel] = []


# version -> function upgrading a raw dict of that version to the next one.
# Add an entry (and a stored example under tests/data/) with every version bump.
def _upgrade_1_0(raw: dict[str, Any]) -> dict[str, Any]:
    """1.0 -> 1.1: results gain empty ``detections``/``cameras``; markers only change version."""
    raw["schema_version"] = "1.1"
    if "instances" in raw:
        raw.setdefault("detections", [])
        raw.setdefault("cameras", [])
    return raw


def _upgrade_1_1(raw: dict[str, Any]) -> dict[str, Any]:
    """1.1 -> 1.2: version only (new fields are optional with defaults)."""
    raw["schema_version"] = "1.2"
    return raw


UPGRADERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "1.0": _upgrade_1_0,
    "1.1": _upgrade_1_1,
}

_RESULT_MODELS: dict[str, type[BaseModel]] = {"1.0": ResultV1, "1.1": ResultV11, "1.2": ResultV12}
_MARKER_MODELS: dict[str, type[BaseModel]] = {"1.0": MarkersV1, "1.1": MarkersV1, "1.2": MarkersV1}


def _upgrade(raw: dict[str, Any]) -> dict[str, Any]:
    version = raw.get("schema_version")
    if not isinstance(version, str):
        raise ValueError("missing schema_version")
    seen = set()
    while version != CURRENT_VERSION:
        if version in seen or version not in UPGRADERS:
            raise ValueError(f"unsupported schema_version {version!r}")
        seen.add(version)
        raw = UPGRADERS[version](dict(raw))
        version = raw.get("schema_version")
    return raw


def load_result(raw: dict[str, Any]) -> ResultV12:
    """Validate (and upgrade, if old) a raw ``result.json`` dict."""
    return ResultV12.model_validate(_upgrade(raw))


def load_markers(raw: dict[str, Any]) -> MarkersV1:
    """Validate (and upgrade, if old) a raw ``markers.json`` dict."""
    return MarkersV1.model_validate(_upgrade(raw))
