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
