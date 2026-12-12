"""Versioned SparseCount submission format (``bench/schemas/sparsecount_submission.schema.json``).

    {"schema_version": "sparsecount-submission/1", "method": "my-method",
     "predictions": {"<scene_id>": {"count": 12.0, "interval": [10, 14]}}}

``count`` is a non-negative finite number; ``interval`` is optional.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

SCHEMA_VERSION = "sparsecount-submission/1"
SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / "sparsecount_submission.schema.json"


class SubmissionError(ValueError):
    """The submission file is unreadable or invalid; the message says what to fix."""


class ScenePred(BaseModel):
    model_config = ConfigDict(extra="forbid")
    count: float = Field(ge=0)
    interval: tuple[float, float] | None = None

    @field_validator("count")
    @classmethod
    def _finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("count must be finite")
        return v

    @model_validator(mode="after")
    def _ordered(self) -> ScenePred:
        if self.interval is not None:
            lo, hi = self.interval
            if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
                raise ValueError("interval must be finite with low <= high")
        return self


class Submission(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str
    method: str = Field(min_length=1)
    description: str | None = None
    code_url: str | None = None
    notes: str | None = None
    predictions: dict[str, ScenePred] = Field(min_length=1)

    @field_validator("schema_version")
    @classmethod
    def _version(cls, v: str) -> str:
        if v != SCHEMA_VERSION:
            raise ValueError(
                f"unsupported schema_version {v!r}; this evaluator reads {SCHEMA_VERSION!r}"
            )
        return v


def json_schema() -> dict[str, Any]:
    return Submission.model_json_schema()


def parse(doc: Any, source: str = "submission") -> Submission:
    try:
        return Submission.model_validate(doc)
    except ValidationError as e:
        lines = [
            f"  {'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
            for err in e.errors()
        ]
        raise SubmissionError(
            f"{source} is not a valid SparseCount submission:\n" + "\n".join(lines[:20])
        ) from e


def load(path: Path) -> Submission:
    try:
        text = Path(path).read_text()
    except OSError as e:
        raise SubmissionError(f"cannot read {path}: {e.strerror or e}") from e
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as e:
        raise SubmissionError(f"{path} is not valid JSON: {e}") from e
    return parse(doc, str(path))
