"""deploy/modal_worker.py input handling, with `modal` stubbed (nothing is deployed)."""

from __future__ import annotations

import base64
import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "modal_worker.py"


@pytest.fixture(scope="module")
def worker():
    saved = sys.modules.get("modal")
    sys.modules["modal"] = MagicMock()
    try:
        spec = importlib.util.spec_from_file_location("modal_worker_under_test", SCRIPT)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.modules.pop("modal_worker_under_test", None)
        if saved is None:
            sys.modules.pop("modal", None)
        else:
            sys.modules["modal"] = saved


def b64(data: bytes = b"\xff\xd8jpeg") -> str:
    return base64.b64encode(data).decode()


def test_base64_frames_are_written_in_order(worker, tmp_path):
    paths = worker.materialize_inputs({"frames_b64": [b64(b"a"), b64(b"b")]}, tmp_path)
    assert [p.name for p in paths] == ["0000.jpg", "0001.jpg"]
    assert [p.read_bytes() for p in paths] == [b"a", b"b"]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"images": ["https://x.test/a.jpg"], "frames_b64": [b64(), b64()]},
        {"frames_b64": [b64()]},  # too few
        {"frames_b64": [b64()] * 65},  # too many
        {"frames_b64": [b64(), 7]},
        {"frames_b64": [b64(), "not base64!!"]},
    ],
)
def test_bad_payloads_raise_value_error(worker, tmp_path, payload):
    with pytest.raises(ValueError):
        worker.materialize_inputs(payload, tmp_path)


def test_oversize_frame_rejected(worker, tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "MAX_IMAGE_BYTES", 4)
    with pytest.raises(ValueError, match="exceeds"):
        worker.materialize_inputs({"frames_b64": [b64(b"12345"), b64()]}, tmp_path)


@pytest.mark.parametrize(
    "url", ["file:///etc/passwd", "ftp://x.test/a.jpg", "http://127.0.0.1/a.jpg", "https:///a.jpg"]
)
def test_non_public_or_non_http_urls_rejected(worker, url):
    with pytest.raises(ValueError):
        worker._check_url(url)


def test_suffix_defaults_to_jpg(worker):
    assert worker._suffix("https://x.test/a.PNG?x=1") == ".png"
    assert worker._suffix("https://x.test/a.bin") == ".jpg"


# ---- E5 cost guardrails: typed rejections -------------------------------------------------------


def _png(w: int, h: int) -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (w, h), (10, 120, 30)).save(buf, "PNG")
    return buf.getvalue()


def test_frame_cap_is_hard_and_typed(worker, tmp_path):
    n = worker.MAX_FRAMES + 1
    with pytest.raises(worker.GuardrailError) as ei:
        worker.materialize_inputs({"frames_b64": [b64()] * n}, tmp_path)
    assert ei.value.code == "too_many_frames" and ei.value.status == 422
    assert not list(tmp_path.iterdir()), "nothing is written for a rejected job"


def test_too_few_frames_typed(worker, tmp_path):
    with pytest.raises(worker.GuardrailError) as ei:
        worker.materialize_inputs({"frames_b64": [b64()]}, tmp_path)
    assert ei.value.code == "too_few_frames"


def test_oversize_image_is_413_typed(worker, tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "MAX_IMAGE_BYTES", 4)
    with pytest.raises(worker.GuardrailError) as ei:
        worker.materialize_inputs({"frames_b64": [b64(b"12345"), b64()]}, tmp_path)
    assert (ei.value.code, ei.value.status) == ("image_too_large", 413)


def test_downscale_caps_long_side(worker, tmp_path):
    from PIL import Image

    p = tmp_path / "a.png"
    p.write_bytes(_png(400, 200))
    assert worker.downscale_image(p, max_side=100) is True
    with Image.open(p) as im:
        assert im.size == (100, 50)
    assert worker.downscale_image(p, max_side=100) is False  # already small


def test_downscale_rejects_unreadable_and_pixel_bombs(worker, tmp_path, monkeypatch):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    with pytest.raises(worker.GuardrailError) as ei:
        worker.downscale_image(bad)
    assert ei.value.code == "image_unreadable"
    big = tmp_path / "big.png"
    big.write_bytes(_png(50, 50))
    monkeypatch.setattr(worker, "MAX_PIXELS", 100)
    with pytest.raises(worker.GuardrailError) as ei:
        worker.downscale_image(big)
    assert ei.value.code == "image_too_many_pixels"


def test_content_length_limit(worker):
    worker.check_content_length(None)
    worker.check_content_length(str(worker.MAX_REQUEST_BYTES))
    with pytest.raises(worker.HTTPException) as ei:
        worker.check_content_length(str(worker.MAX_REQUEST_BYTES + 1))
    assert ei.value.status_code == 413 and ei.value.detail["code"] == "request_too_large"
    with pytest.raises(worker.HTTPException) as ei:
        worker.check_content_length("abc")
    assert ei.value.status_code == 400


def test_concurrency_limit_returns_429_without_running(worker, monkeypatch):
    import threading

    monkeypatch.setattr(worker, "_job_slots", threading.BoundedSemaphore(1))
    assert worker._job_slots.acquire(blocking=False)  # another job holds the only slot
    with pytest.raises(worker.HTTPException) as ei:
        worker.count_payload({"prompt": "apples", "frames_b64": []}, None, (None, None))
    assert ei.value.status_code == 429
    assert ei.value.detail["code"] == "busy"
    assert ei.value.headers == {"Retry-After": "30"}


def test_slot_released_after_rejection(worker, monkeypatch):
    import threading

    sem = threading.BoundedSemaphore(1)
    monkeypatch.setattr(worker, "_job_slots", sem)
    for _ in range(2):  # a rejected job must not leak its slot
        with pytest.raises(worker.HTTPException) as ei:
            worker.count_payload({"prompt": "apples", "frames_b64": [b64()]}, None, (None, None))
        assert ei.value.status_code == 422
        assert ei.value.detail["code"] == "too_few_frames"
    assert sem.acquire(blocking=False)
