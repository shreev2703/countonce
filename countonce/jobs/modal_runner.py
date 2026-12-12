"""Queue-worker runner that counts on the Modal L4 endpoint (``deploy/modal_worker.py``).

``countonce worker --runner modal`` claims jobs from the queue like the local runner, but sends
the (already sanitised) photos to the Modal web URL (``COUNTONCE_MODAL_URL``, bearer
``COUNTONCE_MODAL_TOKEN`` = the worker's ``WORKER_TOKEN``) and stores the returned ``result.json``.
Modal errors map to the typed error codes, so the queue's retry policy applies (a busy 429 or a
5xx is retried, a guardrail 4xx is permanent).
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from countonce.errors import CountOnceError, ErrorCode
from countonce.types import CountResult, Interval, ModelVersions

Post = Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]


@dataclass
class RemoteCountResult(CountResult):
    """A ``CountResult`` rebuilt from the worker's JSON; ``to_dict`` returns that JSON verbatim."""

    raw: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return self.raw if self.raw is not None else super().to_dict()


class ModalError(CountOnceError):
    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code


def _http_post(
    url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float
) -> dict[str, Any]:
    req = urllib.request.Request(
        url, json.dumps(payload).encode(), {"content-type": "application/json", **headers}, "POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (operator URL)
            return json.loads(resp.read())  # type: ignore[no-any-return]
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        if exc.code in (429, 502, 503, 504):
            raise ModalError(
                ErrorCode.ERR_STORAGE_TRANSIENT, f"modal busy ({exc.code}): {detail}"
            ) from exc
        if exc.code in (401, 403):
            raise ModalError(
                ErrorCode.ERR_INVALID_INPUT, "modal rejected the worker token"
            ) from exc
        raise ModalError(ErrorCode.ERR_INVALID_INPUT, f"modal {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise ModalError(ErrorCode.ERR_WORKER_TIMEOUT, f"modal unreachable: {exc}") from exc


def result_from_payload(raw: dict[str, Any]) -> RemoteCountResult:
    itv = raw["interval"]
    mv = raw["model_versions"]
    return RemoteCountResult(
        prompt=raw.get("prompt", ""),
        count=int(raw["count"]),
        interval=Interval(
            int(itv["low"]),
            int(itv["high"]),
            float(itv["level"]),
            itv["method"],
            itv.get("n_calibration"),
        ),
        model_versions=ModelVersions(
            mv.get("detector", ""),
            mv.get("backbone", ""),
            mv.get("associator", ""),
            mv.get("calibration"),
        ),
        input_hash=raw.get("input_hash", ""),
        schema_version=raw.get("schema_version", "1.2"),
        zero_count=bool(raw.get("zero_count", False)),
        warnings=list(raw.get("warnings") or []),
        recon_cache_hit=bool(raw.get("recon_cache_hit", False)),
        oom_fallback_rung=int(raw.get("oom_fallback_rung", 0)),
        peak_vram_mb=float(raw.get("peak_vram_mb", 0.0)),
        raw=raw,
    )


def modal_runner(
    url: str | None = None,
    token: str | None = None,
    *,
    post: Post = _http_post,
    timeout_s: float = 900.0,
) -> Callable[..., CountResult]:
    url = url or os.environ.get("COUNTONCE_MODAL_URL")
    token = token if token is not None else os.environ.get("COUNTONCE_MODAL_TOKEN")
    if not url:
        raise ValueError("modal runner needs COUNTONCE_MODAL_URL (the `modal deploy` web URL)")

    def _run(
        job: dict[str, Any], inputs: list[Path], progress: Callable[[str, float], None]
    ) -> CountResult:
        options = json.loads(job.get("options_json") or "{}")
        payload: dict[str, Any] = {
            "prompt": job["prompt"],
            "frames_b64": [base64.b64encode(p.read_bytes()).decode() for p in inputs],
        }
        if options.get("assoc"):
            payload["assoc"] = options["assoc"]
        progress("modal", 0.1)
        headers = {"authorization": f"Bearer {token}"} if token else {}
        raw = post(url, payload, headers, timeout_s)
        progress("modal", 0.95)
        return result_from_payload(raw)

    return _run
