"""Public /v1 API against a fake worker: lifecycle, sessions, keys, rate limit, caps, spend cap."""

import base64
import io
import random
from pathlib import Path

import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from countonce.api.app import create_app  # noqa: E402
from countonce.api.v1 import PublicApiConfig  # noqa: E402
from countonce.jobs.modal_runner import modal_runner  # noqa: E402
from countonce.jobs.store import SqliteJobStore  # noqa: E402
from countonce.jobs.uploads import UploadService  # noqa: E402
from countonce.jobs.worker import Worker  # noqa: E402
from countonce.types import CountResult, Interval, ModelVersions  # noqa: E402


def _img(seed: int = 0, fmt: str = "PNG", size: int = 48) -> bytes:
    rng = random.Random(seed)
    im = Image.new("RGB", (size, size))
    im.putdata(
        [(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(size * size)]
    )
    buf = io.BytesIO()
    im.save(buf, fmt)
    return buf.getvalue()


def _b64(n: int) -> list[str]:
    return [base64.b64encode(_img(i)).decode() for i in range(n)]


def fake_runner(job, inputs, progress):
    """Count = number of photos, like a perfect detector."""
    progress("fake", 0.5)
    n = len(inputs)
    return CountResult(
        prompt=job["prompt"],
        count=n,
        interval=Interval(max(0, n - 1), n + 1, 0.9, "split_conformal"),
        model_versions=ModelVersions("fake", "fake", "v4"),
        input_hash="h",
    )


class Env:
    def __init__(self, tmp: Path, **cfg: object) -> None:
        self.store = SqliteJobStore(tmp / "jobs.db", output_root=tmp / "out")
        self.svc = UploadService(self.store, tmp / "uploads")
        _, k1 = self.store.create_api_key("alice")
        _, k2 = self.store.create_api_key("bob")
        self.h = {"Authorization": f"Bearer {k1}"}
        self.h2 = {"X-API-Key": k2}
        self.app = create_app(
            self.store,
            self.svc,
            public_api=PublicApiConfig(**cfg),  # type: ignore[arg-type]
        )
        self.c = TestClient(self.app)
        self.worker = Worker(self.store, fake_runner)

    def drain(self) -> int:
        return self.worker.run_loop(until_idle=True)

    def photo(self, sid: str, seed: int = 0, h: dict | None = None, q: str = "", **kw):
        return self.c.post(
            f"/v1/sessions/{sid}/photos{q}", headers=h or self.h, content=_img(seed, **kw)
        )


def err(r, status: int, code: str) -> dict:
    assert r.status_code == status, r.text
    body = r.json()["error"]
    assert body["code"] == code and body["message"] and "retryable" in body
    return body


def test_job_lifecycle_with_fake_worker(tmp_path):
    e = Env(tmp_path)
    r = e.c.post("/v1/jobs", headers=e.h, json={"prompt": "apples", "photos_b64": _b64(4)})
    assert r.status_code == 202, r.text
    job = r.json()
    assert job["n_photos"] == 4 and job["cost_usd"] == pytest.approx(0.06)
    assert e.c.get(job["poll"], headers=e.h).json()["status"] == "queued"
    assert e.drain() == 1
    done = e.c.get(job["poll"], headers=e.h).json()
    assert done["status"] == "done", done
    assert done["result"]["count"] == 4
    assert done["result"]["interval"] == {
        "low": 3,
        "high": 5,
        "level": 0.9,
        "method": "split_conformal",
    }
    err(e.c.get(job["poll"], headers=e.h2), 404, "ERR_NOT_FOUND")  # another key cannot see it


def test_idempotent_replay_is_not_charged_twice(tmp_path):
    e = Env(tmp_path)
    h = {**e.h, "Idempotency-Key": "k1"}
    body = {"prompt": "apples", "photos_b64": _b64(3)}
    a = e.c.post("/v1/jobs", headers=h, json=body)
    b = e.c.post("/v1/jobs", headers=h, json=body)
    assert a.status_code == 202 and b.status_code == 200
    assert a.json()["id"] == b.json()["id"] and b.json()["idempotent_replay"]
    assert e.app.state.spend.spent() == pytest.approx(0.05)


def test_session_flow_live_count(tmp_path):
    e = Env(tmp_path)
    sid = e.c.post("/v1/sessions", headers=e.h, json={"prompt": "pears"}).json()["id"]
    assert e.photo(sid, 0).json()["recount_job_id"] is None  # below min_photos
    second = e.photo(sid, 1).json()
    assert second["recount_job_id"] and second["n_photos"] == 2
    e.drain()
    s = e.c.get(f"/v1/sessions/{sid}", headers=e.h).json()
    assert s["n_photos"] == 2 and s["latest"]["status"] == "done"
    assert s["latest"]["result"]["count"] == 2
    e.photo(sid, 2, fmt="JPEG")
    fin = e.c.post(f"/v1/sessions/{sid}/finish", headers=e.h).json()
    assert fin["status"] == "finished"
    e.drain()
    assert e.c.get(f"/v1/sessions/{sid}", headers=e.h).json()["latest"]["result"]["count"] == 3
    again = e.c.post(f"/v1/sessions/{sid}/finish", headers=e.h).json()
    assert again["latest_job_id"] == fin["latest_job_id"]  # idempotent
    err(e.photo(sid, 3), 409, "ERR_SESSION_CLOSED")
    err(e.c.get(f"/v1/sessions/{sid}", headers=e.h2), 404, "ERR_NOT_FOUND")


def test_job_over_session_photos(tmp_path):
    e = Env(tmp_path)
    sid = e.c.post("/v1/sessions", headers=e.h, json={"prompt": "x"}).json()["id"]
    for i in range(3):
        e.photo(sid, i, q="?recount_job=false")
    r = e.c.post("/v1/jobs", headers=e.h, json={"prompt": "x", "session_id": sid})
    assert r.status_code == 202 and r.json()["n_photos"] == 3
    e.drain()
    assert e.c.get(f"/v1/jobs/{r.json()['id']}", headers=e.h).json()["result"]["count"] == 3


def test_auth_and_typed_errors(tmp_path):
    e = Env(tmp_path)
    two = _b64(2)
    err(e.c.post("/v1/jobs", json={"prompt": "x", "photos_b64": two}), 401, "ERR_UNAUTHENTICATED")
    bad = {"X-API-Key": "co_bad_key"}
    err(e.c.post("/v1/jobs", headers=bad, json={}), 401, "ERR_UNAUTHENTICATED")
    err(e.c.post("/v1/jobs", headers=e.h, json={"photos_b64": two}), 400, "ERR_INVALID_INPUT")
    err(e.c.post("/v1/jobs", headers=e.h, json={"prompt": "x"}), 400, "ERR_INVALID_INPUT")
    one = {"prompt": "x", "photos_b64": _b64(1)}
    err(e.c.post("/v1/jobs", headers=e.h, json=one), 422, "ERR_TOO_FEW_FRAMES")
    notb64 = {"prompt": "x", "photos_b64": ["!!"] * 2}
    err(e.c.post("/v1/jobs", headers=e.h, json=notb64), 400, "ERR_INVALID_INPUT")
    junk = base64.b64encode(b"not an image").decode()
    notimg = {"prompt": "x", "photos_b64": [junk, junk]}
    err(e.c.post("/v1/jobs", headers=e.h, json=notimg), 415, "ERR_UNSUPPORTED_MEDIA")
    err(e.c.post("/v1/jobs", headers=e.h, json={"prompt": 3}), 400, "ERR_INVALID_INPUT")
    err(e.c.get("/v1/jobs/nope", headers=e.h), 404, "ERR_NOT_FOUND")


def test_photo_count_and_size_caps(tmp_path):
    e = Env(tmp_path, max_photos=3, max_photo_bytes=10_000)
    r = e.c.post("/v1/jobs", headers=e.h, json={"prompt": "x", "photos_b64": _b64(4)})
    assert "3" in err(r, 422, "ERR_TOO_MANY_PHOTOS")["message"]
    big = base64.b64encode(_img(0, size=200)).decode()
    r = e.c.post("/v1/jobs", headers=e.h, json={"prompt": "x", "photos_b64": [big, big]})
    err(r, 413, "ERR_FILE_TOO_LARGE")
    sid = e.c.post("/v1/sessions", headers=e.h, json={"prompt": "x"}).json()["id"]
    err(e.photo(sid, 0, size=200), 413, "ERR_FILE_TOO_LARGE")
    for i in range(3):
        assert e.photo(sid, i, q="?recount_job=false").status_code == 201
    err(e.photo(sid, 9), 422, "ERR_TOO_MANY_PHOTOS")
    bad = {**e.h, "content-type": "text/plain"}
    r = e.c.post(f"/v1/sessions/{sid}/photos", headers=bad, content=b"x")
    err(r, 415, "ERR_UNSUPPORTED_MEDIA")


def test_per_key_rate_limit(tmp_path):
    e = Env(tmp_path, rate_limit_per_min=3)
    for _ in range(3):
        assert e.c.get("/v1/jobs/none", headers=e.h).status_code == 404
    r = e.c.get("/v1/jobs/none", headers=e.h)
    err(r, 429, "ERR_RATE_LIMITED")
    assert int(r.headers["Retry-After"]) >= 1
    assert e.c.get("/v1/jobs/none", headers=e.h2).status_code == 404  # other key unaffected


def test_daily_spend_cap(tmp_path):
    e = Env(tmp_path, daily_spend_cap_usd=0.10)  # a 4-photo job costs 0.06
    job = {"prompt": "x", "photos_b64": _b64(4)}
    assert e.c.post("/v1/jobs", headers=e.h, json=job).status_code == 202
    r = e.c.post("/v1/jobs", headers=e.h, json=job)
    body = err(r, 429, "ERR_DAILY_SPEND_CAP")
    assert "00:00 UTC" in body["tip"] and "Nothing was charged" in body["tip"]
    assert int(r.headers["Retry-After"]) > 0
    assert e.app.state.spend.spent() == pytest.approx(0.06)  # the rejected job charged nothing
    assert e.c.post("/v1/jobs", headers=e.h2, json=job).status_code == 202  # cap is per key
    assert e.store._query("SELECT COUNT(*) AS n FROM jobs")[0]["n"] == 2


def test_global_spend_cap_and_session_photos(tmp_path):
    e = Env(tmp_path, daily_spend_cap_usd=None, global_daily_spend_cap_usd=0.065)
    first = {"prompt": "x", "photos_b64": _b64(4)}
    assert e.c.post("/v1/jobs", headers=e.h, json=first).status_code == 202
    second = {"prompt": "x", "photos_b64": _b64(2)}
    err(e.c.post("/v1/jobs", headers=e.h2, json=second), 429, "ERR_DAILY_SPEND_CAP")
    sid = e.c.post("/v1/sessions", headers=e.h2, json={"prompt": "x"}).json()["id"]
    err(e.photo(sid, 0, h=e.h2), 429, "ERR_DAILY_SPEND_CAP")
    assert e.c.get(f"/v1/sessions/{sid}", headers=e.h2).json()["n_photos"] == 0


def test_submit_rate_limit_refunds_spend(tmp_path):
    e = Env(tmp_path)
    e.store.rate_limit = 1
    job = {"prompt": "x", "photos_b64": _b64(2)}
    assert e.c.post("/v1/jobs", headers=e.h, json=job).status_code == 202
    before = e.app.state.spend.spent()
    err(e.c.post("/v1/jobs", headers=e.h, json=job), 429, "ERR_RATE_LIMITED")
    assert e.app.state.spend.spent() == before


def test_config_from_env():
    cfg = PublicApiConfig.from_env(
        {"COUNTONCE_V1_MAX_PHOTOS": "8", "COUNTONCE_V1_DAILY_SPEND_CAP_USD": "none"}
    )
    assert cfg.max_photos == 8 and cfg.daily_spend_cap_usd is None


def test_modal_runner_maps_payload_and_errors(tmp_path):
    p = tmp_path / "a.png"
    p.write_bytes(_img(0))
    seen = {}

    def post(url, payload, headers, timeout):
        seen.update(url=url, headers=headers, payload=payload)
        job = {"prompt": payload["prompt"]}
        return fake_runner(job, [p, p, p], lambda *_: None).to_dict()

    run = modal_runner("https://modal.invalid/", "tok", post=post)
    res = run({"prompt": "apples", "options_json": '{"assoc": "v2"}'}, [p, p, p], lambda *_: None)
    assert res.count == 3 and res.to_dict()["count"] == 3
    assert seen["headers"] == {"authorization": "Bearer tok"}
    assert len(seen["payload"]["frames_b64"]) == 3 and seen["payload"]["assoc"] == "v2"
    with pytest.raises(ValueError):
        modal_runner(None, None)
