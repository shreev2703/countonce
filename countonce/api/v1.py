"""Public ``/v1`` Count API (B1): jobs, live-count sessions, per-key limits and a daily spend cap.

Mounted by ``create_app``. It reuses the job store, API keys (``Authorization: Bearer co_...`` or
``X-API-Key``), upload sanitising and the queue worker; only the surface and the guard rails are
new:

* ``POST /v1/jobs``: one-shot count. JSON body with base64 photos (``photos_b64``) or the id of a
  session; returns ``202`` with the job id. ``GET /v1/jobs/{id}`` polls it (result when done).
* ``POST /v1/sessions``, ``POST /v1/sessions/{id}/photos`` (raw image bytes as the request body),
  ``GET /v1/sessions/{id}``, ``POST /v1/sessions/{id}/finish``: guided capture. Each photo queues a
  recount job over the photos so far; ``GET`` returns the latest finished count.
* Guard rails, all with typed errors (``{"error": {"code", "message", "tip", "retryable"}}``):
  per-key request rate limit (429 ``ERR_RATE_LIMITED``, ``Retry-After``), photo count and size caps,
  and a per-key (optionally global) daily spend cap in USD (429 ``ERR_DAILY_SPEND_CAP``, with the
  seconds until the UTC day rolls over).

Spend is an *estimate* charged up front from the config below (``usd_per_job`` +
``usd_per_photo``), not the Modal invoice; set the rates from the measured L4 cost. The ledger is
a plain table (``api_spend``) so ``SELECT SUM(usd) ... GROUP BY day`` audits it.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import os
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, Header, Request, Response
from pydantic import BaseModel, Field

from countonce.api.guardrails import Guardrails
from countonce.errors import ErrorCode, user_tip
from countonce.ingest.sanitize import sanitize_image
from countonce.jobs.store import RateLimitError, SqliteJobStore
from countonce.jobs.uploads import UploadService

DAY_S = 86400.0
_EXT = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
_CONTENT_EXT = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}

SPEND_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS api_spend (
        id TEXT PRIMARY KEY,
        key_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        day TEXT NOT NULL,
        usd DOUBLE PRECISION NOT NULL,
        ref TEXT,
        created_at DOUBLE PRECISION NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS api_spend_day_idx ON api_spend (day, key_id)",
    """CREATE TABLE IF NOT EXISTS api_sessions (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        key_id TEXT NOT NULL,
        prompt TEXT NOT NULL,
        options_json TEXT NOT NULL DEFAULT '{}',
        status TEXT NOT NULL DEFAULT 'open',
        latest_job_id TEXT,
        created_at DOUBLE PRECISION NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS api_session_photos (
        session_id TEXT NOT NULL REFERENCES api_sessions (id),
        idx INTEGER NOT NULL,
        ref TEXT NOT NULL,
        bytes INTEGER NOT NULL,
        sha256 TEXT NOT NULL,
        PRIMARY KEY (session_id, idx)
    )""",
]


@dataclass(frozen=True)
class PublicApiConfig:
    """Limits and cost model of the public API. Env overrides: ``COUNTONCE_V1_*``."""

    max_photos: int = 32  # same hard cap as the Modal worker (MAX_FRAMES)
    min_photos: int = 2
    max_photo_bytes: int = 10 * 1024 * 1024
    rate_limit_per_min: int | None = 60  # per key, every /v1 request (None = unlimited)
    daily_spend_cap_usd: float | None = 5.0  # per key per UTC day (None = unlimited)
    global_daily_spend_cap_usd: float | None = None  # all keys together
    usd_per_job: float = 0.02  # fixed cost of one count job (cold start share, recon)
    usd_per_photo: float = 0.01  # per photo in the job

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> PublicApiConfig:
        e = os.environ if env is None else env
        d = cls()

        def num(name: str, default: Any, cast: Callable[[str], Any]) -> Any:
            raw = e.get(f"COUNTONCE_V1_{name}")
            if raw is None or raw == "":
                return default
            return None if raw.lower() in ("none", "off", "unlimited") else cast(raw)

        return cls(
            max_photos=num("MAX_PHOTOS", d.max_photos, int),
            min_photos=num("MIN_PHOTOS", d.min_photos, int),
            max_photo_bytes=num("MAX_PHOTO_BYTES", d.max_photo_bytes, int),
            rate_limit_per_min=num("RATE_LIMIT_PER_MIN", d.rate_limit_per_min, int),
            daily_spend_cap_usd=num("DAILY_SPEND_CAP_USD", d.daily_spend_cap_usd, float),
            global_daily_spend_cap_usd=num(
                "GLOBAL_DAILY_SPEND_CAP_USD", d.global_daily_spend_cap_usd, float
            ),
            usd_per_job=num("USD_PER_JOB", d.usd_per_job, float),
            usd_per_photo=num("USD_PER_PHOTO", d.usd_per_photo, float),
        )

    def job_cost(self, n_photos: int) -> float:
        return round(self.usd_per_job + self.usd_per_photo * n_photos, 6)


class ErrorBody(BaseModel):
    code: str = Field(description="Stable machine-readable code, e.g. ERR_DAILY_SPEND_CAP")
    message: str
    tip: str | None = None
    retryable: bool


class ErrorEnvelope(BaseModel):
    error: ErrorBody


class ExemplarV1(BaseModel):
    photo_index: int = Field(ge=0)
    box: tuple[float, float, float, float]


class JobCreateV1(BaseModel):
    prompt: str = ""
    exemplar: ExemplarV1 | None = None
    options: dict[str, Any] = {}
    photos_b64: list[str] = Field(
        default=[], description="Base64 JPEG/PNG/WebP photos (or give session_id)"
    )
    session_id: str | None = Field(default=None, description="Count the photos of this session")


class SessionCreateV1(BaseModel):
    prompt: str = ""
    exemplar: ExemplarV1 | None = None
    options: dict[str, Any] = {}


class JobAccepted(BaseModel):
    id: str
    status: str
    n_photos: int
    cost_usd: float
    idempotent_replay: bool
    poll: str


class JobStatusV1(BaseModel):
    id: str
    status: str
    stage: str | None = None
    progress: float | None = None
    error_code: str | None = None
    error_message: str | None = None
    tip: str | None = None
    result: dict[str, Any] | None = Field(
        default=None, description="count, interval and warnings once status is done"
    )


class SessionOut(BaseModel):
    id: str
    status: str
    n_photos: int
    latest_job_id: str | None = None
    latest: JobStatusV1 | None = None


class PhotoAccepted(BaseModel):
    session_id: str
    photo_index: int
    n_photos: int
    bytes: int
    recount_job_id: str | None = None
    cost_usd: float


def _err(
    status: int,
    code: str,
    message: str,
    tip: str | None = None,
    headers: dict[str, str] | None = None,
) -> Any:
    from countonce.api.app import ApiError

    return ApiError(status, code, message, tip, headers)


def _utc_day(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d")


def _next_day_s(ts: float) -> float:
    return DAY_S - (ts % DAY_S)


class SpendLedger:
    """Atomic ``check then charge`` against the per-key and global daily caps."""

    def __init__(self, store: SqliteJobStore, cfg: PublicApiConfig) -> None:
        self.store, self.cfg = store, cfg
        with store._tx() as conn:
            for stmt in SPEND_SCHEMA:
                conn.execute(stmt)

    def spent(self, key_id: str | None = None, day: str | None = None) -> float:
        day = day or _utc_day(self.store.clock())
        if key_id is None:
            rows = self.store._query(
                "SELECT COALESCE(SUM(usd), 0) AS s FROM api_spend WHERE day = ?", (day,)
            )
        else:
            rows = self.store._query(
                "SELECT COALESCE(SUM(usd), 0) AS s FROM api_spend WHERE day = ? AND key_id = ?",
                (day, key_id),
            )
        return float(rows[0]["s"])

    def today(self) -> str:
        return _utc_day(self.store.clock())

    def max_key_spent(self, day: str | None = None) -> float:
        rows = self.store._query(
            "SELECT COALESCE(MAX(s), 0) AS m FROM "
            "(SELECT SUM(usd) AS s FROM api_spend WHERE day = ? GROUP BY key_id) t",
            (day or self.today(),),
        )
        return float(rows[0]["m"])

    def charge(self, key_id: str, user_id: str, usd: float, ref: str) -> None:
        """Record ``usd`` or raise the 429 ``ERR_DAILY_SPEND_CAP`` error (nothing recorded)."""
        now = self.store.clock()
        day = _utc_day(now)
        with self.store._tx() as conn:
            mine = float(
                conn.execute(
                    "SELECT COALESCE(SUM(usd), 0) AS s FROM api_spend WHERE day = ? AND key_id = ?",
                    (day, key_id),
                ).fetchone()["s"]
            )
            total = float(
                conn.execute(
                    "SELECT COALESCE(SUM(usd), 0) AS s FROM api_spend WHERE day = ?", (day,)
                ).fetchone()["s"]
            )
            cap, gcap = self.cfg.daily_spend_cap_usd, self.cfg.global_daily_spend_cap_usd
            scope = None
            if cap is not None and mine + usd > cap + 1e-9:
                scope = f"this API key has used ${mine:.2f} of its ${cap:.2f} daily budget"
            elif gcap is not None and total + usd > gcap + 1e-9:
                scope = "the service-wide daily budget is used up"
            if scope is not None:
                wait = _next_day_s(now)
                raise _err(
                    429,
                    "ERR_DAILY_SPEND_CAP",
                    f"daily spend cap reached: {scope}; this request would cost about ${usd:.2f}",
                    f"The budget resets at 00:00 UTC (in {int(wait)} s). Nothing was charged.",
                    {"Retry-After": str(int(wait) + 1)},
                )
            conn.execute(
                "INSERT INTO api_spend (id, key_id, user_id, day, usd, ref, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (uuid.uuid4().hex, key_id, user_id, day, usd, ref, now),
            )

    def refund(self, ref: str) -> None:
        with self.store._tx() as conn:
            conn.execute("DELETE FROM api_spend WHERE ref = ?", (ref,))


class _KeyLimiter:
    def __init__(self, per_min: int | None, clock: Callable[[], float]) -> None:
        self.cap, self.clock = per_min, clock
        self._state: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def check(self, key_id: str) -> None:
        if self.cap is None:
            return
        now = self.clock()
        with self._lock:
            tokens, last = self._state.get(key_id, (float(self.cap), now))
            tokens = min(float(self.cap), tokens + (now - last) * self.cap / 60.0)
            if tokens < 1.0:
                self._state[key_id] = (tokens, now)
                wait = (1.0 - tokens) * 60.0 / self.cap
                raise _err(
                    429,
                    "ERR_RATE_LIMITED",
                    f"rate limit of {self.cap} requests/min per API key exceeded",
                    "Slow down and retry after the Retry-After interval.",
                    {"Retry-After": str(max(1, int(wait + 0.999)))},
                )
            self._state[key_id] = (tokens - 1.0, now)


def _sniff(data: bytes) -> str:
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(data)) as img:
            fmt = img.format or ""
    except (UnidentifiedImageError, OSError) as exc:
        raise _err(
            415, ErrorCode.ERR_UNSUPPORTED_MEDIA.value, "photo is not a readable image",
            user_tip(ErrorCode.ERR_UNSUPPORTED_MEDIA),
        ) from exc  # fmt: skip
    if fmt not in _EXT:
        raise _err(
            415, ErrorCode.ERR_UNSUPPORTED_MEDIA.value, f"unsupported image format {fmt or '?'}",
            "Send JPEG, PNG or WebP photos.",
        )  # fmt: skip
    return _EXT[fmt]


def install_v1(
    app: FastAPI,
    store: SqliteJobStore,
    svc: UploadService,
    cfg: PublicApiConfig,
    *,
    job_view: Callable[[dict[str, Any]], dict[str, Any]],
    guard: Guardrails | None = None,
) -> SpendLedger:
    """Add the ``/v1`` routes to ``app``; returns the spend ledger (for admin and tests).

    ``guard`` applies the app's invite codes and daily job quota here too, so ``/v1`` is not a
    way around them. Its per-IP limit and photo-count cap are not used: ``/v1`` has its own."""
    ledger = SpendLedger(store, cfg)
    limiter = _KeyLimiter(cfg.rate_limit_per_min, time.time)
    router = APIRouter(prefix="/v1", tags=["v1"])
    errs: dict[int | str, dict[str, Any]] = {
        c: {"model": ErrorEnvelope, "description": d}
        for c, d in {
            400: "ERR_INVALID_INPUT",
            401: "ERR_UNAUTHENTICATED",
            404: "ERR_NOT_FOUND",
            409: "ERR_SESSION_CLOSED / ERR_NOT_READY",
            413: "ERR_FILE_TOO_LARGE (photo over the size cap)",
            415: "ERR_UNSUPPORTED_MEDIA",
            422: "ERR_TOO_MANY_PHOTOS / ERR_TOO_FEW_FRAMES / ERR_CORRUPT_MEDIA",
            429: "ERR_RATE_LIMITED or ERR_DAILY_SPEND_CAP (both set Retry-After)",
        }.items()
    }

    def key_auth(
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
    ) -> tuple[str, str]:
        key = x_api_key
        if key is None and authorization and authorization.lower().startswith("bearer "):
            key = authorization[7:].strip()
        user = store.verify_api_key(key) if key else None
        if user is None or key is None:
            raise _err(
                401, "ERR_UNAUTHENTICATED", "missing or invalid API key",
                "Send a live key as 'Authorization: Bearer <key>' or 'X-API-Key'.",
                {"WWW-Authenticate": "Bearer"},
            )  # fmt: skip
        key_id = key.split("_", 2)[1]
        limiter.check(key_id)
        return user, key_id

    Auth = Depends(key_auth)

    # -- helpers --------------------------------------------------------------------------
    def clean_photo(data: bytes, session_ref: str, idx: int) -> tuple[str, int, str]:
        """Validate and sanitise (EXIF/GPS stripped) one photo; store it; return (ref, n, sha)."""
        if len(data) > cfg.max_photo_bytes:
            raise _err(
                413, ErrorCode.ERR_FILE_TOO_LARGE.value,
                f"photo is {len(data)} bytes; the cap is {cfg.max_photo_bytes}",
                "Downscale the photo (the long side only needs ~1600 px).",
            )  # fmt: skip
        ext = _sniff(data)
        with tempfile.TemporaryDirectory(prefix="countonce-v1-") as tmp_name:
            tmp = Path(tmp_name)
            raw = tmp / f"in{ext}"
            raw.write_bytes(data)
            final = sanitize_image(raw, tmp / "clean", svc.media_limits)
            clean = final.read_bytes()
        key = f"files/{session_ref}/{idx:04d}{final.suffix}"
        svc.blobs.put(key, clean)
        return svc._local_ref(key), len(clean), hashlib.sha256(clean).hexdigest()

    def query_ok(prompt: str, exemplar: ExemplarV1 | None) -> None:
        if not prompt.strip() and exemplar is None:
            raise _err(
                400, ErrorCode.ERR_INVALID_INPUT.value,
                "give a text prompt, an exemplar (photo_index + box), or both",
            )  # fmt: skip

    def options_of(options: dict[str, Any], exemplar: ExemplarV1 | None) -> dict[str, Any]:
        out = dict(options)
        if exemplar is not None:
            out["exemplar"] = exemplar.model_dump(mode="json")
        return out

    def own_session(session_id: str, user: str) -> dict[str, Any]:
        rows = store._query("SELECT * FROM api_sessions WHERE id = ?", (session_id,))
        if not rows or rows[0]["user_id"] != user:
            raise _err(404, "ERR_NOT_FOUND", f"no such session: {session_id}")
        return rows[0]

    def session_photos(session_id: str) -> list[dict[str, Any]]:
        return store._query(
            "SELECT idx, ref FROM api_session_photos WHERE session_id = ? ORDER BY idx",
            (session_id,),
        )

    def job_status(job_id: str) -> JobStatusV1:
        job = store.get(job_id)
        assert job is not None
        view = job_view(job)
        result = None
        if job["status"] == "done":
            row = store.get_result(job_id) or {}
            result = {
                "count": row.get("count"),
                "interval": {
                    "low": row.get("interval_low"),
                    "high": row.get("interval_high"),
                    "level": row.get("interval_level"),
                    "method": row.get("interval_method"),
                },
                "zero_count": bool(row.get("zero_count")),
                "warnings": json.loads(row.get("warnings_json") or "[]"),
                "schema_version": row.get("schema_version"),
            }
        return JobStatusV1(
            id=job_id,
            status=job["status"],
            stage=view.get("stage"),
            progress=view.get("progress"),
            error_code=view.get("error_code"),
            error_message=view.get("error_message"),
            tip=view.get("tip"),
            result=result,
        )

    def queue_job(
        user: str, key_id: str, prompt: str, options: dict[str, Any], refs: list[str],
        idem: str | None, cost: float, ref: str,
    ) -> tuple[str, bool]:  # fmt: skip
        """Charge, then queue; a rate-limit or store failure refunds the charge."""
        # An idempotent replay must not be charged twice: look for the original first.
        if idem:
            hit = store._query(
                "SELECT id FROM jobs WHERE user_id = ? AND idempotency_key = ?", (user, idem)
            )
            if hit:
                return str(hit[0]["id"]), False
        ledger.charge(key_id, user, cost, ref)
        try:
            job_id, created = store.submit(
                user, prompt, refs, options=options, idempotency_key=idem
            )
        except RateLimitError:
            ledger.refund(ref)
            raise
        except BaseException:
            ledger.refund(ref)
            raise
        if not created:
            ledger.refund(ref)
        return job_id, created

    # -- jobs -----------------------------------------------------------------------------
    @router.post("/jobs", status_code=202, response_model=JobAccepted, responses=errs)
    def create_job(
        body: JobCreateV1,
        request: Request,
        response: Response,
        auth: tuple[str, str] = Auth,
        idempotency_key: str | None = Header(default=None),
    ) -> JobAccepted:
        """Queue a count over ``photos_b64`` or the photos of ``session_id``."""
        user, key_id = auth
        if guard is not None:
            guard.check_invite(request)
            guard.check_quota()
        query_ok(body.prompt, body.exemplar)
        if (not body.photos_b64) == (body.session_id is None):
            raise _err(
                400, ErrorCode.ERR_INVALID_INPUT.value,
                "send exactly one of 'photos_b64' or 'session_id'",
            )  # fmt: skip
        job_ref = uuid.uuid4().hex
        if body.session_id is not None:
            sess = own_session(body.session_id, user)
            refs = [p["ref"] for p in session_photos(sess["id"])]
        else:
            if len(body.photos_b64) > cfg.max_photos:
                raise _err(
                    422, "ERR_TOO_MANY_PHOTOS",
                    f"{len(body.photos_b64)} photos sent; the cap is {cfg.max_photos}",
                    "Send fewer, well-spread photos; more is not more accurate.",
                )  # fmt: skip
            decoded: list[bytes] = []
            for i, item in enumerate(body.photos_b64):
                try:
                    decoded.append(base64.b64decode(item, validate=True))
                except (binascii.Error, ValueError) as exc:
                    raise _err(
                        400, ErrorCode.ERR_INVALID_INPUT.value,
                        f"photos_b64[{i}] is not valid base64",
                    ) from exc  # fmt: skip
        n = len(refs) if body.session_id is not None else len(body.photos_b64)
        if n < cfg.min_photos:
            raise _err(
                422, ErrorCode.ERR_TOO_FEW_FRAMES.value,
                f"need at least {cfg.min_photos} photos, got {n}",
                user_tip(ErrorCode.ERR_TOO_FEW_FRAMES),
            )  # fmt: skip
        if body.session_id is None:
            refs = [clean_photo(d, f"v1-{job_ref}", i)[0] for i, d in enumerate(decoded)]
        cost = cfg.job_cost(n)
        job_id, created = queue_job(
            user, key_id, body.prompt, options_of(body.options, body.exemplar), refs,
            idempotency_key, cost, f"job:{job_ref}",
        )  # fmt: skip
        if not created:
            response.status_code = 200
        return JobAccepted(
            id=job_id,
            status=job_status(job_id).status,
            n_photos=n,
            cost_usd=cost if created else 0.0,
            idempotent_replay=not created,
            poll=f"/v1/jobs/{job_id}",
        )

    @router.get("/jobs/{job_id}", response_model=JobStatusV1, responses=errs)
    def get_job(job_id: str, auth: tuple[str, str] = Auth) -> JobStatusV1:
        job = store.get(job_id)
        if job is None or job["user_id"] != auth[0] or job["status"] == "deleted":
            raise _err(404, "ERR_NOT_FOUND", f"no such job: {job_id}")
        return job_status(job_id)

    # -- sessions -------------------------------------------------------------------------
    @router.post("/sessions", status_code=201, response_model=SessionOut, responses=errs)
    def create_session(
        body: SessionCreateV1, request: Request, auth: tuple[str, str] = Auth
    ) -> SessionOut:
        user, key_id = auth
        if guard is not None:
            guard.check_invite(request)
        query_ok(body.prompt, body.exemplar)
        sid = uuid.uuid4().hex
        with store._tx() as conn:
            conn.execute(
                "INSERT INTO api_sessions (id, user_id, key_id, prompt, options_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    sid, user, key_id, body.prompt,
                    json.dumps(options_of(body.options, body.exemplar), sort_keys=True),
                    store.clock(),
                ),
            )  # fmt: skip
        return SessionOut(id=sid, status="open", n_photos=0)

    def recount(sess: dict[str, Any], user: str, key_id: str, n: int, idem_tag: str) -> str:
        refs = [p["ref"] for p in session_photos(sess["id"])]
        job_id, created = queue_job(
            user, key_id, sess["prompt"], json.loads(sess["options_json"]), refs,
            f"session:{sess['id']}:{idem_tag}", cfg.job_cost(n), f"recount:{sess['id']}:{idem_tag}",
        )  # fmt: skip
        with store._tx() as conn:
            conn.execute(
                "UPDATE api_sessions SET latest_job_id = ? WHERE id = ?", (job_id, sess["id"])
            )
        return job_id

    @router.post(
        "/sessions/{session_id}/photos", status_code=201, response_model=PhotoAccepted,
        responses=errs,
    )  # fmt: skip
    async def add_photo(
        session_id: str,
        request: Request,
        auth: tuple[str, str] = Auth,
        recount_job: bool = True,
    ) -> PhotoAccepted:
        """Body: the raw image bytes (``Content-Type: image/jpeg|png|webp``).

        Charges ``usd_per_photo`` (plus a recount job once ``min_photos`` are in, unless
        ``recount_job=false``). Over the photo cap: 422 ``ERR_TOO_MANY_PHOTOS``."""
        user, key_id = auth
        sess = own_session(session_id, user)
        if sess["status"] != "open":
            raise _err(409, "ERR_SESSION_CLOSED", "the session is finished", "Start a new session.")
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > cfg.max_photo_bytes:
            raise _err(
                413, ErrorCode.ERR_FILE_TOO_LARGE.value,
                f"photo is {declared} bytes; the cap is {cfg.max_photo_bytes}",
                "Downscale the photo (the long side only needs ~1600 px).",
            )  # fmt: skip
        data = await request.body()
        ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if ctype and ctype not in _CONTENT_EXT and ctype != "application/octet-stream":
            raise _err(
                415,
                ErrorCode.ERR_UNSUPPORTED_MEDIA.value,
                f"unsupported content type {ctype}",
                "Send the image bytes as image/jpeg, image/png or image/webp.",
            )
        have = len(session_photos(session_id))
        if guard is not None and recount_job and have + 1 >= cfg.min_photos:
            guard.check_quota()  # before anything is stored or charged
        if have >= cfg.max_photos:
            raise _err(
                422, "ERR_TOO_MANY_PHOTOS",
                f"session already holds the maximum of {cfg.max_photos} photos",
                "Call POST /v1/sessions/{id}/finish for the final count.",
            )  # fmt: skip
        ref, size, digest = clean_photo(data, f"v1s-{session_id}", have)
        cost = cfg.usd_per_photo
        ledger.charge(key_id, user, cost, f"photo:{session_id}:{have}")
        with store._tx() as conn:
            conn.execute(
                "INSERT INTO api_session_photos (session_id, idx, ref, bytes, sha256) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, have, ref, size, digest),
            )
        job_id = None
        if recount_job and have + 1 >= cfg.min_photos:
            job_id = recount(sess, user, key_id, have + 1, str(have + 1))
            cost += cfg.job_cost(have + 1)
        return PhotoAccepted(
            session_id=session_id, photo_index=have, n_photos=have + 1, bytes=size,
            recount_job_id=job_id, cost_usd=round(cost, 6),
        )  # fmt: skip

    def session_out(sess: dict[str, Any]) -> SessionOut:
        latest = sess["latest_job_id"]
        return SessionOut(
            id=sess["id"],
            status=sess["status"],
            n_photos=len(session_photos(sess["id"])),
            latest_job_id=latest,
            latest=job_status(latest) if latest else None,
        )

    @router.get("/sessions/{session_id}", response_model=SessionOut, responses=errs)
    def get_session(session_id: str, auth: tuple[str, str] = Auth) -> SessionOut:
        return session_out(own_session(session_id, auth[0]))

    @router.post("/sessions/{session_id}/finish", response_model=SessionOut, responses=errs)
    def finish_session(session_id: str, auth: tuple[str, str] = Auth) -> SessionOut:
        """Close the session; queues one last count over all photos (idempotent)."""
        user, key_id = auth
        sess = own_session(session_id, user)
        n = len(session_photos(session_id))
        if n < cfg.min_photos:
            raise _err(
                422, ErrorCode.ERR_TOO_FEW_FRAMES.value,
                f"need at least {cfg.min_photos} photos, got {n}",
                user_tip(ErrorCode.ERR_TOO_FEW_FRAMES),
            )  # fmt: skip
        if sess["status"] == "open":
            if guard is not None:
                guard.check_quota()
            recount(sess, user, key_id, n, "final")
            with store._tx() as conn:
                conn.execute(
                    "UPDATE api_sessions SET status = 'finished' WHERE id = ?", (session_id,)
                )
        return session_out(own_session(session_id, user))

    app.include_router(router)
    return ledger
