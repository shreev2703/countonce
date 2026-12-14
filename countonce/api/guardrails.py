"""Guard rails for a public upload preview: invite codes, a global daily job quota, a per-IP rate
limit and a per-job photo-count cap.

Everything is off by default (``GuardrailConfig()``), so ``create_app`` behaves as before unless a
config is passed. ``GuardrailConfig.from_env`` reads the deployment settings:

    COUNTONCE_INVITE_CODES          comma-separated codes; when set, creating or submitting a job
                                    (and opening an upload) needs ``X-Invite-Code``
    COUNTONCE_DAILY_JOB_QUOTA       jobs queued per UTC day across all users (unset: unlimited)
    COUNTONCE_IP_RATE_LIMIT         job create/submit requests per IP per window (unset: off)
    COUNTONCE_IP_UPLOAD_RATE_LIMIT  upload sessions per IP per window
                                    (default: COUNTONCE_IP_RATE_LIMIT x the photo cap)
    COUNTONCE_IP_RATE_WINDOW_S      window for both IP limits, default 3600
    COUNTONCE_TRUST_PROXY=1         take the client IP from the first X-Forwarded-For entry
    COUNTONCE_MIN_PHOTOS            photos per job, default 3 ("off" disables)
    COUNTONCE_MAX_PHOTOS            photos per job, default 20 ("off" disables)

Rejections are ``GuardrailError``s, rendered by the app in the usual error body
``{"error": {"code", "message", "tip", "retryable"}}``. The daily quota is counted from the job
store, so a restart does not reset it; it is checked before the job is queued, not inside the same
transaction, so concurrent submits right at the limit can overshoot it by a few jobs.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any, Literal, Protocol

from countonce.ingest.sanitize import IMAGE_EXTS, VIDEO_EXTS

DAY_S = 86400.0
DEFAULT_MIN_PHOTOS = 3
DEFAULT_MAX_PHOTOS = 20
_OFF = ("off", "none", "unlimited")


class GuardrailError(Exception):
    """A request refused by a guard rail; 429s are retryable."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        tip: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.tip = tip
        self.headers = headers or {}

    @property
    def retryable(self) -> bool:
        return self.status == 429

    def body(self) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "tip": self.tip,
                "retryable": self.retryable,
            }
        }


# -- config ---------------------------------------------------------------------------------


def parse_invite_codes(raw: str | None) -> tuple[str, ...]:
    """Comma-separated codes, whitespace trimmed, empty entries dropped."""
    return tuple(c.strip() for c in (raw or "").split(",") if c.strip())


def _opt_int(env: Mapping[str, str], name: str, default: int | None) -> int | None:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    if raw.lower() in _OFF:
        return None
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be a whole number or 'off', got {raw!r}") from None
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {value}")
    return value


@dataclass(frozen=True)
class GuardrailConfig:
    invite_codes: tuple[str, ...] = ()
    daily_job_quota: int | None = None
    ip_rate_limit: int | None = None
    ip_upload_rate_limit: int | None = None
    ip_rate_window_s: float = 3600.0
    trust_proxy: bool = False
    min_photos: int | None = None
    max_photos: int | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> GuardrailConfig:
        e = os.environ if env is None else env
        ip_limit = _opt_int(e, "COUNTONCE_IP_RATE_LIMIT", None)
        max_photos = _opt_int(e, "COUNTONCE_MAX_PHOTOS", DEFAULT_MAX_PHOTOS)
        # One job opens one upload session per photo, so the upload budget scales with the cap.
        upload_default = None if ip_limit is None else ip_limit * (max_photos or DEFAULT_MAX_PHOTOS)
        window = (e.get("COUNTONCE_IP_RATE_WINDOW_S") or "").strip()
        return cls(
            invite_codes=parse_invite_codes(e.get("COUNTONCE_INVITE_CODES")),
            daily_job_quota=_opt_int(e, "COUNTONCE_DAILY_JOB_QUOTA", None),
            ip_rate_limit=ip_limit,
            ip_upload_rate_limit=_opt_int(e, "COUNTONCE_IP_UPLOAD_RATE_LIMIT", upload_default),
            ip_rate_window_s=float(window) if window else 3600.0,
            trust_proxy=(e.get("COUNTONCE_TRUST_PROXY") or "").strip().lower()
            in ("1", "true", "yes"),
            min_photos=_opt_int(e, "COUNTONCE_MIN_PHOTOS", DEFAULT_MIN_PHOTOS),
            max_photos=max_photos,
        )


# -- pure checks ------------------------------------------------------------------------------


def _digest(s: str) -> bytes:
    return hashlib.sha256(s.encode()).digest()


def check_invite_code(provided: str | None, codes: Sequence[str]) -> None:
    """No-op when ``codes`` is empty. Compares hashes in constant time against every code."""
    if not codes:
        return
    given = (provided or "").strip()
    if not given:
        raise GuardrailError(
            403,
            "ERR_INVITE_REQUIRED",
            "This preview is invite-only. Enter your invite code to upload.",
            "Ask the person who shared this site for a code, then type it in the Invite code box.",
        )
    want = _digest(given)
    ok = False
    for code in codes:
        ok |= hmac.compare_digest(want, _digest(code))
    if not ok:
        raise GuardrailError(
            403,
            "ERR_INVITE_INVALID",
            "That invite code is not valid.",
            "Check it for typos (codes are case-sensitive) and try again.",
        )


def seconds_until_utc_midnight(now: float) -> float:
    return DAY_S - (now % DAY_S)


def _in_words(seconds: float) -> str:
    minutes = max(1, math.ceil(seconds / 60))
    h, m = divmod(minutes, 60)
    if h and m:
        return f"{h} h {m} min"
    return f"{h} h" if h else f"{m} min"


def count_media(keys: Sequence[str]) -> tuple[int, int]:
    """(images, videos) among stored file keys, by extension."""
    images = videos = 0
    for key in keys:
        ext = PurePath(key).suffix.lower()
        if ext in IMAGE_EXTS:
            images += 1
        elif ext in VIDEO_EXTS:
            videos += 1
    return images, videos


def check_photo_count(n_images: int, n_videos: int, lo: int | None, hi: int | None) -> None:
    """At most ``hi`` photos; at least ``lo`` unless the job has a video."""
    if hi is not None and n_images > hi:
        raise GuardrailError(
            422,
            "ERR_TOO_MANY_PHOTOS",
            f"This count has {n_images} photos; the limit is {hi}.",
            f"Start a new count with at most {hi} photos. Keep the sharpest ones that between "
            "them show every object.",
        )
    if lo is not None and n_videos == 0 and n_images < lo:
        raise GuardrailError(
            422,
            "ERR_TOO_FEW_PHOTOS",
            f"This count has {n_images} photo{'' if n_images == 1 else 's'}; "
            f"at least {lo} are needed.",
            "Add more photos taken from different spots around the objects.",
        )


class TokenBucket:
    """In-memory token bucket per key: ``cap`` tokens refilled evenly over ``window_s``.

    ``take`` returns None when a token was spent, else the seconds until one is available.
    ``cap=None`` never limits. State is per process, so each API replica limits on its own.
    """

    def __init__(self, cap: int | None, window_s: float, clock: Callable[[], float]) -> None:
        self.cap = cap
        self.window_s = window_s
        self.clock = clock
        self._state: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def take(self, key: str) -> float | None:
        if self.cap is None:
            return None
        if self.cap <= 0:
            return self.window_s
        now = self.clock()
        with self._lock:
            tokens, last = self._state.get(key, (float(self.cap), now))
            tokens = min(float(self.cap), tokens + max(0.0, now - last) * self.cap / self.window_s)
            if tokens < 1.0:
                self._state[key] = (tokens, now)
                return (1.0 - tokens) * self.window_s / self.cap
            self._state[key] = (tokens - 1.0, now)
            return None


# -- runtime --------------------------------------------------------------------------------


class _Request(Protocol):
    """The parts of a Starlette request the checks read."""

    @property
    def headers(self) -> Mapping[str, str]: ...
    @property
    def client(self) -> Any: ...


class Guardrails:
    """``GuardrailConfig`` bound to a job store. ``clock`` defaults to the store's clock, which
    also stamps the jobs the daily quota counts."""

    def __init__(
        self, cfg: GuardrailConfig, store: Any, clock: Callable[[], float] | None = None
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.clock: Callable[[], float] = clock or store.clock
        self._buckets = {
            "jobs": TokenBucket(cfg.ip_rate_limit, cfg.ip_rate_window_s, self.clock),
            "uploads": TokenBucket(cfg.ip_upload_rate_limit, cfg.ip_rate_window_s, self.clock),
        }

    # -- client identity ------------------------------------------------------------------
    def client_ip(self, request: _Request) -> str:
        if self.cfg.trust_proxy:
            first = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
            if first:
                return first
        client = getattr(request, "client", None)
        return str(getattr(client, "host", None) or "unknown")

    # -- checks ---------------------------------------------------------------------------
    def check_ip(self, request: _Request, scope: Literal["jobs", "uploads"]) -> None:
        wait = self._buckets[scope].take(self.client_ip(request))
        if wait is None:
            return
        raise GuardrailError(
            429,
            "ERR_RATE_LIMITED",
            "Too many requests from your network. Please wait a little and try again.",
            f"You can try again in about {_in_words(wait)}.",
            {"Retry-After": str(max(1, math.ceil(wait)))},
        )

    def check_invite(self, request: _Request) -> None:
        check_invite_code(request.headers.get("x-invite-code"), self.cfg.invite_codes)

    def jobs_today(self, now: float | None = None) -> int:
        """Jobs queued since 00:00 UTC. Drafts never count; neither does a job deleted before it
        started (it used no GPU time)."""
        now = self.clock() if now is None else now
        start = now - (now % DAY_S)
        rows = self.store._query(
            "SELECT COUNT(*) AS n FROM jobs WHERE created_at >= ? AND created_at < ? "
            "AND status <> 'draft' AND NOT (status = 'deleted' AND started_at IS NULL)",
            (start, start + DAY_S),
        )
        return int(rows[0]["n"])

    def check_quota(self) -> None:
        cap = self.cfg.daily_job_quota
        if cap is None:
            return
        now = self.clock()
        if self.jobs_today(now) < cap:
            return
        wait = seconds_until_utc_midnight(now)
        raise GuardrailError(
            429,
            "ERR_DAILY_QUOTA",
            "The preview has reached today's limit of counts. Please come back tomorrow.",
            f"The limit resets at 00:00 UTC, in about {_in_words(wait)}.",
            {"Retry-After": str(max(1, math.ceil(wait)))},
        )

    def check_photos(self, keys: Sequence[str]) -> None:
        images, videos = count_media(keys)
        check_photo_count(images, videos, self.cfg.min_photos, self.cfg.max_photos)

    def check_room_for(self, existing_keys: Sequence[str], filename: str) -> None:
        """Refuse one more photo on a job already at the cap (before it is attached)."""
        hi = self.cfg.max_photos
        if hi is None or PurePath(filename).suffix.lower() not in IMAGE_EXTS:
            return
        images, _ = count_media(existing_keys)
        if images >= hi:
            raise GuardrailError(
                422,
                "ERR_TOO_MANY_PHOTOS",
                f"This count already has {images} photos, the most allowed.",
                f"Start a new count with at most {hi} photos.",
            )


__all__ = [
    "DEFAULT_MAX_PHOTOS",
    "DEFAULT_MIN_PHOTOS",
    "GuardrailConfig",
    "GuardrailError",
    "Guardrails",
    "TokenBucket",
    "check_invite_code",
    "check_photo_count",
    "count_media",
    "parse_invite_codes",
    "seconds_until_utc_midnight",
]
