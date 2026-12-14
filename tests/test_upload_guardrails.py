"""Upload guard rails: invite codes, daily job quota, per-IP limits, photo-count cap."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from httpx import Response  # noqa: E402

from countonce.api.app import create_app, open_app  # noqa: E402
from countonce.api.guardrails import (  # noqa: E402
    GuardrailConfig,
    GuardrailError,
    Guardrails,
    TokenBucket,
    check_photo_count,
    count_media,
    seconds_until_utc_midnight,
)
from countonce.jobs.store import SqliteJobStore  # noqa: E402
from countonce.jobs.uploads import UploadService  # noqa: E402

T0 = datetime(2026, 12, 13, 22, 0, 0, tzinfo=UTC).timestamp()  # 2 h before UTC midnight


class Clock:
    def __init__(self, t: float = T0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def _png(seed: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (seed * 40 % 256, 80, 120)).save(buf, "PNG")
    return buf.getvalue()


class Env:
    def __init__(self, tmp_path: Path, cfg: GuardrailConfig | None = None) -> None:
        self.clock = Clock()
        self.store = SqliteJobStore(
            tmp_path / "jobs.db", output_root=tmp_path / "out", clock=self.clock
        )
        self.uploads = UploadService(self.store, tmp_path / "uploads")
        _, key = self.store.create_api_key("alice")
        self.h = {"Authorization": f"Bearer {key}"}
        self.c = TestClient(create_app(self.store, self.uploads, guardrails=cfg))

    def create(self, headers: dict[str, str] | None = None) -> Response:
        return self.c.post("/jobs", headers={**self.h, **(headers or {})}, json={"prompt": "cups"})

    def upload(
        self, job_id: str | None, seed: int, headers: dict[str, str] | None = None, **body: Any
    ) -> Response:
        h = {**self.h, **(headers or {})}
        data = _png(seed)
        r = self.c.post(
            "/uploads",
            headers=h,
            json={
                "filename": f"p{seed}.png",
                "total_bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "chunk_size": len(data),
            },
        )
        if r.status_code != 201:
            return r
        sid = r.json()["session_id"]
        assert self.c.put(f"/uploads/{sid}/chunks/0", headers=h, content=data).status_code == 200
        return self.c.post(f"/uploads/{sid}/finalize", headers=h, json={"job_id": job_id, **body})

    def draft_with(self, n: int, headers: dict[str, str] | None = None) -> str:
        r = self.create(headers)
        assert r.status_code == 201, r.text
        job_id = str(r.json()["id"])
        for i in range(n):
            assert self.upload(job_id, i, headers).status_code == 200
        return job_id

    def submit(self, job_id: str, headers: dict[str, str] | None = None) -> Response:
        return self.c.post(f"/jobs/{job_id}/submit", headers={**self.h, **(headers or {})})

    def queue_direct(self, n: int) -> None:
        """Jobs queued now without HTTP (as the CLI or /v1 would)."""
        for i in range(n):
            self.store.submit("bob", "x", [f"/tmp/{i}.jpg"])


def err(r: Response, status: int, code: str) -> dict[str, Any]:
    assert r.status_code == status, r.text
    body = r.json()["error"]
    assert body["code"] == code
    assert body["message"] and body["tip"]
    assert set(body) == {"code", "message", "tip", "retryable"}
    return dict(body)


# -- config -----------------------------------------------------------------------------------


def test_defaults_are_all_off(tmp_path: Path) -> None:
    e = Env(tmp_path)
    job = e.draft_with(1)  # one photo is fine when no cap is configured
    assert e.submit(job).status_code == 200
    e.queue_direct(50)
    assert e.create().status_code == 201


def test_from_env_parsing() -> None:
    cfg = GuardrailConfig.from_env(
        {
            "COUNTONCE_INVITE_CODES": " alpha, ,beta ,, ",
            "COUNTONCE_DAILY_JOB_QUOTA": "40",
            "COUNTONCE_IP_RATE_LIMIT": "10",
            "COUNTONCE_TRUST_PROXY": "1",
        }
    )
    assert cfg.invite_codes == ("alpha", "beta")
    assert cfg.daily_job_quota == 40
    assert cfg.ip_rate_limit == 10
    assert cfg.ip_upload_rate_limit == 200  # 10 x the 20-photo cap
    assert cfg.ip_rate_window_s == 3600.0
    assert cfg.trust_proxy is True
    assert (cfg.min_photos, cfg.max_photos) == (3, 20)

    empty = GuardrailConfig.from_env(
        {"COUNTONCE_DAILY_JOB_QUOTA": "", "COUNTONCE_MAX_PHOTOS": "off"}
    )
    assert empty.invite_codes == ()
    assert empty.daily_job_quota is None
    assert empty.ip_rate_limit is None and empty.ip_upload_rate_limit is None
    assert empty.trust_proxy is False
    assert empty.max_photos is None
    with pytest.raises(ValueError, match="COUNTONCE_DAILY_JOB_QUOTA"):
        GuardrailConfig.from_env({"COUNTONCE_DAILY_JOB_QUOTA": "lots"})


def test_open_app_reads_guardrails_from_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COUNTONCE_INVITE_CODES", "zebra")
    monkeypatch.setenv("COUNTONCE_DAILY_JOB_QUOTA", "7")
    app = open_app(tmp_path / "jobs.db", tmp_path / "up")
    cfg = app.state.guardrails.cfg
    assert cfg.invite_codes == ("zebra",) and cfg.daily_job_quota == 7


# -- invite codes -----------------------------------------------------------------------------


def test_invite_required_invalid_and_valid(tmp_path: Path) -> None:
    e = Env(tmp_path, GuardrailConfig(invite_codes=("alpha", "beta")))
    body = err(e.create(), 403, "ERR_INVITE_REQUIRED")
    assert body["message"] == "This preview is invite-only. Enter your invite code to upload."
    assert body["retryable"] is False
    err(e.create({"X-Invite-Code": "   "}), 403, "ERR_INVITE_REQUIRED")
    err(e.create({"X-Invite-Code": "gamma"}), 403, "ERR_INVITE_INVALID")
    err(e.create({"X-Invite-Code": "Alpha"}), 403, "ERR_INVITE_INVALID")  # case-sensitive
    assert e.create({"X-Invite-Code": " beta "}).status_code == 201


def test_invite_gates_uploads_and_submit(tmp_path: Path) -> None:
    e = Env(tmp_path, GuardrailConfig(invite_codes=("alpha",)))
    ok = {"X-Invite-Code": "alpha"}
    job = e.draft_with(1, ok)
    err(e.upload(job, 9), 403, "ERR_INVITE_REQUIRED")
    err(e.submit(job), 403, "ERR_INVITE_REQUIRED")
    assert e.submit(job, ok).status_code == 200


def test_finalize_with_prompt_is_gated_like_submit(tmp_path: Path) -> None:
    cfg = GuardrailConfig(invite_codes=("alpha",), min_photos=3)
    e = Env(tmp_path, cfg)
    h = {**e.h, "X-Invite-Code": "alpha"}
    data = _png(1)
    sess = e.c.post(
        "/uploads",
        headers=h,
        json={
            "filename": "one.png",
            "total_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "chunk_size": len(data),
        },
    ).json()["session_id"]
    e.c.put(f"/uploads/{sess}/chunks/0", headers=h, content=data)
    r = e.c.post(f"/uploads/{sess}/finalize", headers=e.h, json={"prompt": "cups"})
    err(r, 403, "ERR_INVITE_REQUIRED")
    r = e.c.post(f"/uploads/{sess}/finalize", headers=h, json={"prompt": "cups"})
    err(r, 422, "ERR_TOO_FEW_PHOTOS")  # a one-photo job is under the cap
    assert e.store.counts().get("queued", 0) == 0


def test_no_invite_gate_when_unset(tmp_path: Path) -> None:
    e = Env(tmp_path, GuardrailConfig(invite_codes=()))
    assert e.create().status_code == 201


# -- daily quota ------------------------------------------------------------------------------


def test_daily_quota_blocks_until_utc_midnight_then_resets(tmp_path: Path) -> None:
    e = Env(tmp_path, GuardrailConfig(daily_job_quota=2))
    e.queue_direct(2)
    r = e.create()
    body = err(r, 429, "ERR_DAILY_QUOTA")
    assert body["retryable"] is True
    assert r.headers["Retry-After"] == "7200"  # 22:00 UTC -> 00:00 UTC
    assert "00:00 UTC" in body["tip"] and "2 h" in body["tip"]

    e.clock.t = T0 + 7200 + 1  # 00:00:01 UTC the next day
    assert e.create().status_code == 201


def test_daily_quota_is_checked_at_submit(tmp_path: Path) -> None:
    e = Env(tmp_path, GuardrailConfig(daily_job_quota=1))
    job = e.draft_with(1)  # the draft does not use up the quota
    e.queue_direct(1)
    err(e.submit(job), 429, "ERR_DAILY_QUOTA")
    assert e.store.get(job)["status"] == "draft"  # type: ignore[index]
    e.clock.t += 86400
    assert e.submit(job).status_code == 200


def test_quota_counts_from_the_store(tmp_path: Path) -> None:
    e = Env(tmp_path)
    g = Guardrails(GuardrailConfig(daily_job_quota=5), e.store)
    yesterday = Clock(T0 - 86400)
    old = SqliteJobStore(e.store.path, clock=yesterday)
    old.submit("bob", "x", ["/tmp/a.jpg"])  # queued yesterday: not counted
    e.queue_direct(2)
    e.store.create_draft("bob", "draft")  # drafts are not counted
    unstarted, _ = e.store.submit("bob", "x", ["/tmp/b.jpg"])
    e.store.delete_job(unstarted)  # deleted before it ran: no GPU time, not counted
    assert g.jobs_today() == 2
    # a fresh Guardrails (an API restart) sees the same count
    assert Guardrails(GuardrailConfig(daily_job_quota=5), e.store).jobs_today() == 2


def test_quota_zero_closes_uploads(tmp_path: Path) -> None:
    e = Env(tmp_path, GuardrailConfig(daily_job_quota=0))
    err(e.create(), 429, "ERR_DAILY_QUOTA")


def test_seconds_until_utc_midnight() -> None:
    assert seconds_until_utc_midnight(T0) == 7200
    midnight = datetime(2026, 12, 14, tzinfo=UTC).timestamp()
    assert seconds_until_utc_midnight(midnight) == 86400


# -- per-IP limit -----------------------------------------------------------------------------


def test_ip_limit_gives_429_and_refills(tmp_path: Path) -> None:
    e = Env(tmp_path, GuardrailConfig(ip_rate_limit=2, ip_rate_window_s=3600))
    assert e.create().status_code == 201
    assert e.create().status_code == 201
    r = e.create()
    body = err(r, 429, "ERR_RATE_LIMITED")
    assert body["retryable"] is True
    assert r.headers["Retry-After"] == "1800"  # one token per 1800 s
    e.clock.t += 1800
    assert e.create().status_code == 201


def test_ip_buckets_are_independent_and_xff_needs_trust(tmp_path: Path) -> None:
    e = Env(tmp_path, GuardrailConfig(ip_rate_limit=1, trust_proxy=True))
    a = {"X-Forwarded-For": "203.0.113.5, 10.0.0.1"}
    b = {"X-Forwarded-For": "198.51.100.7"}
    assert e.create(a).status_code == 201
    err(e.create({"X-Forwarded-For": "203.0.113.5"}), 429, "ERR_RATE_LIMITED")  # first entry
    assert e.create(b).status_code == 201

    untrusted = Env(tmp_path / "u", GuardrailConfig(ip_rate_limit=1))
    assert untrusted.create(a).status_code == 201
    # without COUNTONCE_TRUST_PROXY the header is ignored: same socket peer, same bucket
    err(untrusted.create(b), 429, "ERR_RATE_LIMITED")


def test_upload_sessions_have_their_own_ip_bucket(tmp_path: Path) -> None:
    e = Env(tmp_path, GuardrailConfig(ip_rate_limit=5, ip_upload_rate_limit=2))
    job = e.create().json()["id"]
    assert e.upload(job, 0).status_code == 200
    assert e.upload(job, 1).status_code == 200
    err(e.upload(job, 2), 429, "ERR_RATE_LIMITED")
    assert e.submit(job).status_code == 200  # job bucket untouched by uploads


def test_token_bucket_unit() -> None:
    clock = Clock(0.0)
    b = TokenBucket(3, 30.0, clock)
    assert [b.take("k") for _ in range(3)] == [None, None, None]
    assert b.take("k") == pytest.approx(10.0)
    assert b.take("other") is None
    clock.t = 10.0
    assert b.take("k") is None
    assert TokenBucket(None, 1.0, clock).take("k") is None


# -- photo count ------------------------------------------------------------------------------


def test_too_few_photos_at_submit(tmp_path: Path) -> None:
    e = Env(tmp_path, GuardrailConfig(min_photos=3, max_photos=4))
    job = e.draft_with(2)
    body = err(e.submit(job), 422, "ERR_TOO_FEW_PHOTOS")
    assert body["message"] == "This count has 2 photos; at least 3 are needed."
    assert body["retryable"] is False
    assert e.upload(job, 7).status_code == 200
    assert e.submit(job).status_code == 200


def test_too_many_photos_on_upload_and_submit(tmp_path: Path) -> None:
    e = Env(tmp_path, GuardrailConfig(min_photos=3, max_photos=4))
    job = e.draft_with(4)
    body = err(e.upload(job, 5), 422, "ERR_TOO_MANY_PHOTOS")
    assert "already has 4 photos" in body["message"]
    # a fifth file attached some other way is still caught at submit
    e.store.record_file(job, "input", str(tmp_path / "extra.jpg"), 1, "0" * 64)
    body = err(e.submit(job), 422, "ERR_TOO_MANY_PHOTOS")
    assert body["message"] == "This count has 5 photos; the limit is 4."
    assert e.store.get(job)["status"] == "draft"  # type: ignore[index]


def test_photo_count_rules() -> None:
    assert count_media(["a/x.JPG", "b.png", "c.mp4", "d.txt"]) == (2, 1)
    check_photo_count(3, 0, 3, 20)
    check_photo_count(20, 0, 3, 20)
    check_photo_count(0, 1, 3, 20)  # one video needs no photos
    check_photo_count(1, 0, None, None)
    with pytest.raises(GuardrailError) as few:
        check_photo_count(1, 0, 3, 20)
    assert few.value.code == "ERR_TOO_FEW_PHOTOS" and "1 photo;" in few.value.message
    with pytest.raises(GuardrailError) as many:
        check_photo_count(21, 1, 3, 20)
    assert many.value.code == "ERR_TOO_MANY_PHOTOS" and many.value.status == 422


# -- /v1 cannot be used to get around the gates -----------------------------------------------


def test_v1_applies_invite_and_quota(tmp_path: Path) -> None:
    e = Env(tmp_path, GuardrailConfig(invite_codes=("alpha",), daily_job_quota=1))
    err(e.c.post("/v1/sessions", headers=e.h, json={"prompt": "cups"}), 403, "ERR_INVITE_REQUIRED")
    ok = {**e.h, "X-Invite-Code": "alpha"}
    assert e.c.post("/v1/sessions", headers=ok, json={"prompt": "cups"}).status_code == 201
    e.queue_direct(1)
    photos = [base64.b64encode(_png(i)).decode() for i in range(3)]
    r = e.c.post("/v1/jobs", headers=ok, json={"prompt": "cups", "photos_b64": photos})
    err(r, 429, "ERR_DAILY_QUOTA")


# -- direct-to-worker mode (deploy/modal_worker.py, modal stubbed) ------------------------------


@pytest.fixture()
def worker(monkeypatch: pytest.MonkeyPatch) -> Any:
    script = Path(__file__).resolve().parents[1] / "deploy" / "modal_worker.py"
    monkeypatch.setitem(sys.modules, "modal", MagicMock())
    spec = importlib.util.spec_from_file_location("modal_worker_guardrails", script)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_worker_invite_check(worker: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import HTTPException

    monkeypatch.delenv("COUNTONCE_INVITE_CODES", raising=False)
    worker.check_invite(None)  # unset: open
    monkeypatch.setenv("COUNTONCE_INVITE_CODES", "alpha,beta")
    worker.check_invite("beta")
    for code, want in ((None, "ERR_INVITE_REQUIRED"), ("nope", "ERR_INVITE_INVALID")):
        with pytest.raises(HTTPException) as exc:
            worker.check_invite(code)
        assert exc.value.status_code == 403
        assert exc.value.detail["code"] == want and exc.value.detail["message"]
