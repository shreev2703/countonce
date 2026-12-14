"""FastAPI app factory over the sqlite job store (PLAN 14.2, 14.8 idempotency).

Backend only: sqlite stands in for Postgres, local disk for R2 signed URLs, and per-user API keys
(``Authorization: Bearer co_...`` or ``X-API-Key``) for Google sign-in; see docs/DEVIATIONS.md.

Job lifecycle over HTTP: ``POST /jobs`` creates a ``draft`` job; files are attached through the
chunked-upload endpoints (``/uploads``); ``POST /jobs/{id}/submit`` queues it. A worker (a separate
process on the same database) claims and completes it. Error bodies are
``{"error": {"code", "message", "tip", "retryable"}}`` with the status from ``HTTP_STATUS``.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from pydantic import BaseModel, Field, model_validator

from countonce.api.guardrails import GuardrailConfig, GuardrailError, Guardrails, TokenBucket
from countonce.errors import CountOnceError, ErrorCode, is_retryable, user_tip
from countonce.jobs.store import TERMINAL, RateLimitError, SqliteJobStore
from countonce.jobs.uploads import UploadLimits, UploadService
from countonce.monitor import tracing
from countonce.storage import BlobStore, LocalBlobStore

HTTP_STATUS: dict[ErrorCode, int] = {
    ErrorCode.ERR_INVALID_INPUT: 400,
    ErrorCode.ERR_UNSUPPORTED_MEDIA: 415,
    ErrorCode.ERR_UNSUPPORTED_CODEC: 415,
    ErrorCode.ERR_FILE_TOO_LARGE: 413,
    ErrorCode.ERR_CORRUPT_MEDIA: 422,
    ErrorCode.ERR_CHUNK_CORRUPT: 422,
    ErrorCode.ERR_TOO_FEW_FRAMES: 422,
    ErrorCode.ERR_NO_RECON: 422,
    ErrorCode.ERR_NO_OVERLAP: 422,
    ErrorCode.ERR_INVALID_CORRECTION: 422,
    ErrorCode.ERR_CANNOT_LINK: 409,
    ErrorCode.ERR_MOVING_SCENE: 422,
    ErrorCode.ERR_UPLOAD_INCOMPLETE: 409,
    ErrorCode.ERR_GPU_OOM: 503,
    ErrorCode.ERR_STORAGE_TRANSIENT: 503,
    ErrorCode.ERR_WORKER_TIMEOUT: 504,
}

WORKER_ONLINE_S = 120.0  # same window as the heartbeat timeout
PUBLIC_JOB_FIELDS = (
    "id",
    "prompt",
    "status",
    "stage",
    "progress",
    "error_code",
    "error_message",
    "attempts",
    "site_id",
    "captured_at",
    "created_at",
    "started_at",
    "finished_at",
)


class ApiError(Exception):
    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        tip: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.tip = tip
        self.headers = headers or {}


def _error_body(code: str, message: str, tip: str | None, retryable: bool) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, "tip": tip, "retryable": retryable}}


class ExemplarIn(BaseModel):
    """Count things that look like ``box`` (xyxy pixels) on the ``photo_index``-th input photo."""

    photo_index: int = Field(ge=0)
    box: tuple[float, float, float, float]

    @model_validator(mode="after")
    def _check_box(self) -> ExemplarIn:
        x0, y0, x1, y1 = self.box
        if x0 < 0 or y0 < 0 or x1 <= x0 or y1 <= y0:
            raise ValueError("box must be xyxy with 0 <= x0 < x1 and 0 <= y0 < y1")
        return self


class JobCreate(BaseModel):
    prompt: str = ""
    exemplar: ExemplarIn | None = None
    negative_prompts: list[str] = []
    options: dict[str, Any] = {}
    site_id: str | None = None
    captured_at: float | None = None

    @model_validator(mode="after")
    def _need_query(self) -> JobCreate:
        if not self.prompt.strip() and self.exemplar is None:
            raise ValueError("give a text prompt, an exemplar (photo_index + box), or both")
        return self


class SpotIn(BaseModel):
    model_count: float = Field(ge=0)
    model_sd: float = Field(default=0, ge=0)


class CalibrationSpotIn(SpotIn):
    hand_count: float = Field(ge=0)


class CollectionTotalIn(BaseModel):
    """Total over ``n_spots`` spots from the counted ``sampled`` spots (A9, see docs)."""

    n_spots: int = Field(ge=1)
    sampled: list[SpotIn] = Field(min_length=1)
    calibration: list[CalibrationSpotIn] = []
    level: float = Field(default=0.9, ge=0.5, lt=1)


class FeedbackIn(BaseModel):
    correct: bool
    user_count: int | None = None
    comment: str | None = None


class AuthExchange(BaseModel):
    provider: str = Field(min_length=1, max_length=32)
    subject: str = Field(min_length=1, max_length=256)


class CorrectionIn(BaseModel):
    action: str
    detection_ids: list[str] = Field(min_length=1)
    consent: bool = False


class UploadCreate(BaseModel):
    filename: str
    total_bytes: int
    sha256: str
    chunk_size: int


class FinalizeIn(BaseModel):
    job_id: str | None = None
    prompt: str | None = None


class _RequestLimiter:
    """In-memory token bucket per user for all authenticated requests (None = unlimited)."""

    def __init__(self, per_window: int | None, window_s: float, clock: Callable[[], float]) -> None:
        self._bucket = TokenBucket(per_window, window_s, clock)

    def check(self, user_id: str) -> None:
        wait = self._bucket.take(user_id)
        if wait is not None:
            raise _rate_limited(wait)


def _rate_limited(retry_after_s: float) -> ApiError:
    return ApiError(
        429,
        "ERR_RATE_LIMITED",
        f"rate limit exceeded; retry in {retry_after_s:.1f}s",
        "Slow down and retry after the Retry-After interval.",
        {"Retry-After": str(max(1, int(retry_after_s + 0.999)))},
    )


def _job_view(job: dict[str, Any]) -> dict[str, Any]:
    out = {k: job.get(k) for k in PUBLIC_JOB_FIELDS}
    out["negative_prompts"] = json.loads(job.get("negative_prompts") or "[]")
    out["options"] = json.loads(job.get("options_json") or "{}")
    if job.get("error_code"):
        out["tip"] = user_tip(job["error_code"])
    return out


def _result_view(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    for key in ("result_json", "warnings_json", "model_versions_json"):
        if isinstance(out.get(key), str):
            out[key] = json.loads(out[key])
    return out


class TraceMiddleware:
    """Pure-ASGI request span: continues an incoming ``traceparent``, tags method/route/status and
    echoes the request span as a ``traceparent`` response header. The span is current while the
    route runs, so ``submit`` can store its context on the job for the worker to continue."""

    def __init__(self, app: Any, cfg: tracing.TracingConfig) -> None:
        self.app, self.cfg = app, cfg

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
        parent = tracing.parse_traceparent(headers.get("traceparent"))
        method = scope["method"]
        with tracing.trace(
            f"req-{uuid.uuid4().hex[:12]}",
            self.cfg,
            f"{method} {scope['path']}",
            parent=parent,
            **{"http.method": method},
        ) as root:

            async def send_wrapped(message: Any) -> None:
                if root is not None and message["type"] == "http.response.start":
                    root.attrs["http.status_code"] = message["status"]
                    if message["status"] >= 500:
                        root.status = "error"
                    tp = tracing.format_traceparent(root.trace_id, root.span_id)
                    message = {
                        **message,
                        "headers": [*message["headers"], (b"traceparent", tp.encode())],
                    }
                await send(message)

            try:
                await self.app(scope, receive, send_wrapped)
            finally:
                if root is not None:
                    route = scope.get("route")
                    path = getattr(route, "path", None)
                    if path:  # the route template, not the raw path (no ids in span names)
                        root.name = f"{method} {path}"
                        root.attrs["http.route"] = path


def create_app(
    store: SqliteJobStore,
    uploads: UploadService | None = None,
    *,
    request_rate_limit: int | None = None,
    request_rate_window_s: float = 60.0,
    worker_online_s: float = WORKER_ONLINE_S,
    sse_poll_s: float = 0.5,
    sse_max_s: float = 3600.0,
    auth_secret: str | None = None,
    tracing_cfg: tracing.TracingConfig | None = None,
    public_api: Any = None,
    guardrails: GuardrailConfig | None = None,
    guardrail_clock: Callable[[], float] | None = None,
) -> FastAPI:
    """Build the app. ``store.rate_limit`` limits job *submits*; ``request_rate_limit`` limits all
    authenticated requests per user (both give 429 with ``Retry-After``). ``public_api`` is a
    ``countonce.api.v1.PublicApiConfig`` for ``/v1`` (default: from ``COUNTONCE_V1_*``).
    ``guardrails`` adds invite codes, a daily job quota, per-IP limits and a photo-count cap
    (default: all off; ``open_app`` reads them from the environment)."""
    svc = uploads or UploadService(store, limits=UploadLimits())
    limiter = _RequestLimiter(request_rate_limit, request_rate_window_s, time.time)
    guard = Guardrails(guardrails or GuardrailConfig(), store, guardrail_clock)
    app = FastAPI(title="CountOnce API", version="0.1.0")
    if tracing_cfg is not None and tracing_cfg.enabled:
        app.add_middleware(TraceMiddleware, cfg=tracing_cfg)

    # -- errors ---------------------------------------------------------------------------
    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(
            _error_body(exc.code, exc.message, exc.tip, exc.status in (429, 503, 504)),
            status_code=exc.status,
            headers=exc.headers,
        )

    @app.exception_handler(CountOnceError)
    async def _typed_error(_: Request, exc: CountOnceError) -> JSONResponse:
        return JSONResponse(
            _error_body(exc.code.value, str(exc), exc.tip, exc.retryable),
            status_code=HTTP_STATUS[exc.code],
        )

    @app.exception_handler(GuardrailError)
    async def _guardrail(_: Request, exc: GuardrailError) -> JSONResponse:
        return JSONResponse(exc.body(), status_code=exc.status, headers=exc.headers)

    @app.exception_handler(RateLimitError)
    async def _rate(_: Request, exc: RateLimitError) -> JSONResponse:
        err = _rate_limited(exc.retry_after_s)
        return await _api_error(_, err)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        msg = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors())
        code = ErrorCode.ERR_INVALID_INPUT
        return JSONResponse(_error_body(code.value, msg, user_tip(code), False), status_code=400)

    # -- auth -----------------------------------------------------------------------------
    def current_user(
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
    ) -> str:
        key = x_api_key
        if key is None and authorization and authorization.lower().startswith("bearer "):
            key = authorization[7:].strip()
        user = store.verify_api_key(key) if key else None
        if user is None:
            raise ApiError(
                401, "ERR_UNAUTHENTICATED", "missing or invalid API key",
                "Send a live key as 'Authorization: Bearer <key>' or 'X-API-Key'.",
                {"WWW-Authenticate": "Bearer"},
            )  # fmt: skip
        limiter.check(user)
        return user

    User = Depends(current_user)

    def own_job(job_id: str, user: str) -> dict[str, Any]:
        job = store.get(job_id)
        if job is None or job["user_id"] != user or job["status"] == "deleted":
            raise ApiError(404, "ERR_NOT_FOUND", f"no such job: {job_id}")
        return job

    def own_session(session_id: str, user: str) -> None:
        if svc.owner(session_id) != user:
            raise ApiError(404, "ERR_NOT_FOUND", f"no such upload session: {session_id}")

    # -- sign-in --------------------------------------------------------------------------
    @app.post("/auth/exchange")
    def auth_exchange(
        body: AuthExchange, x_auth_secret: str | None = Header(default=None)
    ) -> dict[str, Any]:
        """Trusted web server -> API key for an identity it already verified (Google OAuth).

        Off (404) unless ``auth_secret`` is set. The web server keeps the key in an encrypted
        httpOnly cookie, so the browser never sees it. Every sign-in mints a fresh key.
        """
        if not auth_secret:
            raise ApiError(404, "ERR_NOT_FOUND", "sign-in exchange is not enabled")
        if not x_auth_secret or not hmac.compare_digest(x_auth_secret, auth_secret):
            raise ApiError(401, "ERR_UNAUTHENTICATED", "bad auth secret")
        user = f"{body.provider}:{body.subject}"
        store.ensure_user(user)
        _, key = store.create_api_key(user)
        return {"user_id": user, "api_key": key}

    @app.get("/me")
    def me(user: str = User) -> dict[str, Any]:
        return {"user_id": user}

    @app.post("/collections/total")
    def collection_total(body: CollectionTotalIn, user: str = User) -> dict[str, Any]:
        """Collection total and interval from sampled spots (stateless; B5 stores collections)."""
        from countonce.collection import (
            CalibrationSpot,
            CollectionError,
            SpotCount,
            estimate_total,
        )

        try:
            est = estimate_total(
                [SpotCount(s.model_count, s.model_sd) for s in body.sampled],
                body.n_spots,
                [
                    CalibrationSpot(c.model_count, c.hand_count, c.model_sd)
                    for c in body.calibration
                ],
                body.level,
            )
        except CollectionError as e:
            raise ApiError(400, ErrorCode.ERR_INVALID_INPUT.value, str(e)) from e
        return est.to_dict()

    # -- jobs -----------------------------------------------------------------------------
    @app.post("/jobs", status_code=201)
    def create_job(
        body: JobCreate,
        request: Request,
        response: Response,
        user: str = User,
        idempotency_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        guard.check_ip(request, "jobs")
        guard.check_invite(request)
        guard.check_quota()  # fail before any upload, not only at submit
        options = dict(body.options)
        if body.exemplar is not None:  # runs as Config.exemplar in the worker
            options["exemplar"] = body.exemplar.model_dump(mode="json")
        job_id, created = store.create_draft(
            user,
            body.prompt,
            options=options,
            negative_prompts=body.negative_prompts,
            idempotency_key=idempotency_key,
            site_id=body.site_id,
            captured_at=body.captured_at,
        )
        if not created:
            response.status_code = 200
        return {
            "id": job_id,
            "status": own_job(job_id, user)["status"],
            "idempotent_replay": not created,
            "upload": {"create_session": "/uploads", "attach_with": {"job_id": job_id}},
            "submit": f"/jobs/{job_id}/submit",
        }

    @app.post("/jobs/{job_id}/submit")
    def submit_job(
        job_id: str,
        request: Request,
        user: str = User,
        idempotency_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        guard.check_ip(request, "jobs")
        guard.check_invite(request)
        job = own_job(job_id, user)
        if job["status"] == "draft":
            files = store.job_files(job_id)
            if not files:
                raise ApiError(
                    400, ErrorCode.ERR_INVALID_INPUT.value, "the job has no uploaded files",
                    "Upload at least one photo or video before submitting.",
                )  # fmt: skip
            guard.check_photos([f["key"] for f in files])
            guard.check_quota()
            # RateLimitError -> 429. False means a concurrent duplicate submit won the
            # draft -> queued transition, so this response is a replay (found by loadtest-api).
            replay = not store.queue_draft(job_id, tracing.current_traceparent())
        else:
            replay = True  # queue_draft is a state transition: a retry never queues twice
        return {
            **_job_view(own_job(job_id, user)),
            "idempotent_replay": replay,
            "idempotency_key": idempotency_key,
        }

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str, user: str = User) -> dict[str, Any]:
        view = _job_view(own_job(job_id, user))
        view["files"] = len(store.job_files(job_id))
        return view

    @app.get("/jobs/{job_id}/events")
    async def job_events(job_id: str, user: str = User) -> StreamingResponse:
        own_job(job_id, user)

        async def stream() -> AsyncIterator[str]:
            last: tuple[Any, ...] | None = None
            deadline = time.monotonic() + sse_max_s
            while time.monotonic() < deadline:
                job = store.get(job_id)
                if job is None:
                    break
                state = (job["status"], job["stage"], job["progress"], job["error_code"])
                if state != last:
                    last = state
                    event = "done" if job["status"] in TERMINAL else "progress"
                    yield f"event: {event}\ndata: {json.dumps(_job_view(job))}\n\n"
                    if job["status"] in TERMINAL:
                        return
                else:
                    yield ": keep-alive\n\n"
                await asyncio.sleep(sse_poll_s)

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    @app.get("/jobs/{job_id}/result")
    def get_result(job_id: str, user: str = User) -> Any:
        job = own_job(job_id, user)
        if job["status"] == "done":
            outputs = store.job_files(job_id, "output")
            return {
                "job": _job_view(job),
                "result": _result_view(store.get_result(job_id) or {}),
                "outputs": [
                    {"id": f["id"], "name": Path(f["key"]).name, "bytes": f["bytes"],
                     "url": f"/jobs/{job_id}/files/{f['id']}"}
                    for f in outputs
                ],
            }  # fmt: skip
        if job["error_code"]:
            code = ErrorCode(job["error_code"])
            return JSONResponse(
                _error_body(code.value, job["error_message"] or "", user_tip(code),
                            is_retryable(code)),
                status_code=HTTP_STATUS[code],
            )  # fmt: skip
        raise ApiError(
            409, "ERR_NOT_READY", f"job is {job['status']}", "Wait for the job to finish."
        )

    @app.get("/jobs/{job_id}/files/{file_id}")
    def get_file(job_id: str, file_id: str, user: str = User) -> Response:
        own_job(job_id, user)
        blobs = store.blobs
        for f in store.job_files(job_id, "output"):
            if f["id"] != file_id:
                continue
            if blobs is not None and not isinstance(blobs, LocalBlobStore):
                # object storage: hand out a short-lived signed URL, never proxy or expose keys
                if blobs.exists(f["key"]):
                    return RedirectResponse(blobs.presign_get(f["key"]), status_code=307)
            elif Path(f["key"]).is_file():
                return FileResponse(f["key"], filename=Path(f["key"]).name)
        raise ApiError(404, "ERR_NOT_FOUND", f"no such output file: {file_id}")

    @app.post("/jobs/{job_id}/feedback", status_code=201)
    def post_feedback(job_id: str, body: FeedbackIn, user: str = User) -> dict[str, Any]:
        job = own_job(job_id, user)
        if job["status"] != "done":
            raise ApiError(409, "ERR_NOT_READY", "feedback needs a finished job")
        fid = store.add_feedback(job_id, user, body.correct, body.user_count, body.comment)
        return {"id": fid}

    @app.post("/jobs/{job_id}/corrections")
    def post_correction(job_id: str, body: CorrectionIn, user: str = User) -> dict[str, Any]:
        """Split / merge / reject ("not one") / add ("missed one") on a finished job.

        Replayed on the stored result, so the original is never changed; a repeat of the same
        action is a no-op."""
        from countonce.corrections import Correction, apply_corrections
        from countonce.errors import CorrectionError
        from countonce.schemas import load_result

        job = own_job(job_id, user)
        res = store.get_result(job_id) if job["status"] == "done" else None
        if res is None:
            raise ApiError(409, "ERR_NOT_READY", "corrections need a finished job")
        try:
            corr = Correction(
                job_id, body.action, tuple(body.detection_ids), user, consent=body.consent
            )
            raw = _result_view(res)["result_json"]
            existing = [
                Correction(job_id, c["action"], tuple(c["detection_ids"]))
                for c in store.corrections(job_id)
            ]
            apply_corrections(load_result(raw), [*existing, corr])  # validates before storing
        except CorrectionError as exc:
            raise ApiError(422, exc.code.value, str(exc), user_tip(exc.code)) from exc
        except (ValueError, KeyError) as exc:
            raise ApiError(422, ErrorCode.ERR_INVALID_CORRECTION.value, str(exc)) from exc
        cid, created = store.add_correction(
            job_id, user, corr.key, corr.action, list(corr.detection_ids), body.consent
        )
        return {"id": cid, "idempotent_replay": not created, **_corrected(job_id, raw)}

    def _corrected(job_id: str, raw: dict[str, Any]) -> dict[str, Any]:
        from countonce.corrections import Correction, apply_corrections, correction_summary
        from countonce.schemas import load_result

        items = [
            Correction(job_id, c["action"], tuple(c["detection_ids"]))
            for c in store.corrections(job_id)
        ]
        original = load_result(raw)
        out = apply_corrections(original, items)
        return {**correction_summary(original, out), "corrections": len(items)}

    @app.get("/jobs/{job_id}/corrections")
    def get_corrections(job_id: str, user: str = User) -> dict[str, Any]:
        job = own_job(job_id, user)
        rows = store.corrections(job_id)
        out: dict[str, Any] = {"corrections": rows, "corrected_count": None}
        res = store.get_result(job_id) if job["status"] == "done" else None
        if res is not None and rows:
            try:
                summary = _corrected(job_id, _result_view(res)["result_json"])
                out.update({k: v for k, v in summary.items() if k != "corrections"})
            except (ValueError, KeyError):
                pass  # a result without detections (older schema) has nothing to correct
        return out

    @app.get("/jobs/{job_id}/corrections/coco")
    def get_corrections_coco(job_id: str, user: str = User) -> dict[str, Any]:
        """The caller's consented tap corrections as COCO JSON (see ``export_coco``)."""
        from countonce.corrections import Correction, export_coco
        from countonce.schemas import load_result

        job = own_job(job_id, user)
        res = store.get_result(job_id) if job["status"] == "done" else None
        if res is None:
            raise ApiError(409, "ERR_NOT_READY", "corrections need a finished job")
        items = [
            Correction(
                job_id,
                c["action"],
                tuple(c["detection_ids"]),
                c["user_id"],
                datetime.fromtimestamp(c["created_at"], UTC).isoformat(timespec="seconds"),
                consent=c["consent"],
            )
            for c in store.corrections(job_id)
        ]
        try:
            result = load_result(_result_view(res)["result_json"])
        except (ValueError, KeyError) as exc:
            raise ApiError(422, ErrorCode.ERR_INVALID_CORRECTION.value, str(exc)) from exc
        return export_coco(items, {job_id: result})

    @app.delete("/jobs/{job_id}")
    def delete_job(job_id: str, user: str = User) -> dict[str, Any]:
        own_job(job_id, user)
        try:
            store.delete_job(job_id)
        except ValueError as exc:
            raise ApiError(409, "ERR_JOB_RUNNING", str(exc), "Wait for the job to finish.") from exc
        return {"id": job_id, "status": "deleted"}

    @app.get("/jobs")
    def list_jobs(status: str | None = None, user: str = User) -> dict[str, Any]:
        rows = [j for j in store.list_jobs(status) if j["user_id"] == user]
        rows = [j for j in rows if j["status"] != "deleted" or status == "deleted"]
        return {"jobs": [_job_view(j) for j in rows]}

    # -- sharing --------------------------------------------------------------------------
    @app.post("/jobs/{job_id}/share", status_code=201)
    def create_share(job_id: str, user: str = User) -> dict[str, Any]:
        own_job(job_id, user)
        token = store.create_share_token(job_id)
        return {"token": token, "url": f"/share/{token}"}

    @app.get("/share/{token}")
    def get_share(token: str) -> dict[str, Any]:
        view = store.resolve_share_token(token)
        if view is None:
            raise ApiError(404, "ERR_NOT_FOUND", "unknown or revoked share link")
        res = view["result"]
        return {"job": view["job"], "result": _result_view(res) if res else None}

    @app.delete("/share/{token}")
    def revoke_share(token: str, user: str = User) -> dict[str, Any]:
        view = store.resolve_share_token(token)
        if view is None or own_job(view["job"]["id"], user) is None:
            raise ApiError(404, "ERR_NOT_FOUND", "unknown or revoked share link")
        store.revoke_share_token(token)
        return {"token": token, "revoked": True}

    # -- chunked uploads ------------------------------------------------------------------
    @app.post("/uploads", status_code=201)
    def create_upload(body: UploadCreate, request: Request, user: str = User) -> dict[str, Any]:
        guard.check_ip(request, "uploads")
        guard.check_invite(request)
        return svc.create_session(
            user, body.filename, body.total_bytes, body.sha256, body.chunk_size
        )

    @app.get("/uploads/{session_id}")
    def upload_status(session_id: str, user: str = User) -> dict[str, Any]:
        own_session(session_id, user)
        return svc.status(session_id)

    @app.put("/uploads/{session_id}/chunks/{index}")
    async def put_chunk(
        session_id: str,
        index: int,
        request: Request,
        user: str = User,
        x_chunk_sha256: str | None = Header(default=None),
    ) -> dict[str, Any]:
        own_session(session_id, user)
        data = await request.body()
        return svc.put_chunk(session_id, index, data, x_chunk_sha256)

    @app.post("/uploads/{session_id}/finalize")
    def finalize_upload(
        session_id: str, body: FinalizeIn, request: Request, user: str = User
    ) -> dict[str, Any]:
        own_session(session_id, user)
        st = svc.status(session_id)
        if st["status"] == "open":  # a repeat finalize just replays the original result
            if body.job_id is not None:
                job = store.get(body.job_id)
                if job is not None and job["user_id"] == user:  # finalize reports the rest
                    keys = [f["key"] for f in store.job_files(body.job_id)]
                    guard.check_room_for(keys, st["filename"])
            elif body.prompt:  # this queues a one-file job directly: same gates as submit
                guard.check_ip(request, "jobs")
                guard.check_invite(request)
                guard.check_photos([st["filename"]])
                guard.check_quota()
        out = svc.finalize(session_id, body.job_id, body.prompt)
        out.pop("path", None)  # server-local path: not for clients
        return out

    # -- public /v1 API (B1) ----------------------------------------------------------------
    from countonce.api.v1 import PublicApiConfig, install_v1

    v1_cfg = public_api or PublicApiConfig.from_env()
    app.state.spend = install_v1(app, store, svc, v1_cfg, job_view=_job_view, guard=guard)
    app.state.guardrails = guard

    # -- health ---------------------------------------------------------------------------
    @app.get("/status")
    def public_status() -> dict[str, Any]:
        """Public, read-only: worker and queue state plus timings of recently finished jobs.
        No ids, users, prompts or worker names."""
        rows = store._query(
            "SELECT status, created_at, started_at, finished_at FROM jobs "
            "WHERE status IN ('done', 'failed', 'dead_letter') AND finished_at IS NOT NULL "
            "ORDER BY finished_at DESC LIMIT 10",
            (),
        )
        recent = []
        for r in rows:
            start = r["started_at"]
            recent.append(
                {
                    "status": r["status"],
                    "finished_at": r["finished_at"],
                    "wait_s": None if start is None else max(0.0, start - r["created_at"]),
                    "run_s": None if start is None else max(0.0, r["finished_at"] - start),
                }
            )
        from countonce import ops

        state = health()
        worker = ops.worker_status(store, worker_online_s)
        spend = ops.spend_status(store, app.state.spend, v1_cfg)
        return {
            **{k: state[k] for k in ("workers_online", "processing_paused", "queue")},
            "worker": worker,
            "spend": spend,
            "alerts": ops.alerts(worker, spend),
            "public_url": os.environ.get("COUNTONCE_PUBLIC_URL", "").strip().rstrip("/") or None,
            "recent": recent,
        }

    @app.head("/health", include_in_schema=False)
    @app.get("/health")
    def health() -> dict[str, Any]:
        cutoff = store.clock() - worker_online_s
        workers = store._query(
            "SELECT id, name, kind, last_heartbeat FROM workers WHERE last_heartbeat >= ?",
            (cutoff,),
        )
        counts = store.counts()
        return {
            "status": "ok",
            "workers_online": len(workers),
            "processing_paused": len(workers) == 0,
            "workers": [{"id": w["id"], "name": w["name"], "kind": w["kind"]} for w in workers],
            "queue": {"queued": counts.get("queued", 0), "running": counts.get("running", 0)},
        }

    return app


def open_app(
    db: Path,
    upload_root: Path | None = None,
    *,
    rate_limit: int | None = None,
    request_rate_limit: int | None = None,
    auth_secret: str | None = None,
    limits_path: Path | None = None,
    store_kind: str = "sqlite",
    pg_url: str | None = None,
    blobs: BlobStore | None = None,
    tracing_cfg: tracing.TracingConfig | None = None,
    sse_max_s: float | None = None,
    guardrails: GuardrailConfig | None = None,
) -> FastAPI:
    """App for a job database; upload limits from ``configs/uploads.yaml``.

    ``store_kind="postgres"`` uses ``pg_url`` / ``COUNTONCE_PG_URL``; ``db`` then only anchors the
    local ``outputs`` and ``uploads`` folders. Guard rails default to ``GuardrailConfig.from_env``.
    """
    from countonce.jobs.store import open_store
    from countonce.resources import resolve_config

    store = open_store(
        store_kind,
        db,
        pg_url=pg_url,
        rate_limit=rate_limit,
        output_root=Path(db).parent / "outputs",
        blobs=blobs,
    )
    limits = UploadLimits.from_yaml(resolve_config(limits_path or Path("configs/uploads.yaml")))
    return create_app(
        store,
        UploadService(store, upload_root, limits),
        request_rate_limit=request_rate_limit,
        auth_secret=auth_secret or os.environ.get("COUNTONCE_AUTH_SECRET"),
        tracing_cfg=tracing_cfg,
        sse_max_s=sse_max_s
        if sse_max_s is not None
        else float(os.environ.get("COUNTONCE_SSE_MAX_S") or 3600.0),
        guardrails=guardrails if guardrails is not None else GuardrailConfig.from_env(),
    )
