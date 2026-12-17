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


def _scene_payload(tmp_path):
    from tests.test_pipeline import make_scene

    img_dir, script = make_scene(tmp_path)
    frames = [b64((img_dir / f"f{i}.png").read_bytes()) for i in range(len(script))]
    return frames, script


def _run_scene(worker, frames, script, **extra):
    from countonce.detect.base import FakeDetector
    from tests.test_pipeline import PlaneRecon

    payload = {"prompt": "widgets", "frames_b64": frames, **extra}
    return worker.count_payload(payload, None, (FakeDetector(script), PlaneRecon()))


def test_frame_boxes_are_opt_in_and_leave_the_count_unchanged(worker, tmp_path, monkeypatch):
    monkeypatch.setenv("COUNTONCE_PRIVACY_BLUR", "0")
    frames, script = _scene_payload(tmp_path)
    plain = _run_scene(worker, frames, script)
    boxed = _run_scene(worker, frames, script, frame_boxes=True)

    assert "frame_boxes" not in plain  # without the flag the response is exactly result.json
    overlay = boxed.pop("frame_boxes")
    for key in (
        "count",
        "interval",
        "instances",
        "detection_status",
        "reject_reasons",
        "detections",
    ):
        assert boxed[key] == plain[key], key
    assert overlay["version"] == 1 and overlay["truncated"] is False
    assert overlay["photos_used"] == list(range(len(script)))


def test_frame_boxes_map_detections_to_photos_and_objects(worker, tmp_path, monkeypatch):
    from tests.test_pipeline import H, W

    monkeypatch.setenv("COUNTONCE_PRIVACY_BLUR", "0")
    frames, script = _scene_payload(tmp_path)
    out = _run_scene(worker, frames, script, frame_boxes=True)
    boxes = out["frame_boxes"]["boxes"]

    assert len(boxes) == sum(len(v) for v in script.values())
    for b in boxes:
        k = int(b["id"].split(":")[1])
        x0, y0, x1, y1, _ = script[b["photo"]][k]
        assert b["box"] == pytest.approx([x0 / W, y0 / H, x1 / W, y1 / H], abs=1e-4)
        assert all(0.0 <= v <= 1.0 for v in b["box"])
        assert b["kept"] is True and b["status"] in ("new", "duplicate")
    objects = {b["object"] for b in boxes}
    assert len(objects) == out["count"]
    # each counted object has exactly one "new" box; its other sightings are duplicates
    assert sorted(b["object"] for b in boxes if b["status"] == "new") == sorted(objects)


def test_frame_boxes_mark_rejected_detections_as_excluded(worker):
    import numpy as np

    from countonce.types import Detection, Frame

    frame = Frame(id=0, path=Path("/x/in/0002.jpg"), width=200, height=100, sha256="s")
    rec = worker.BoxRecorder(MagicMock(), "p")
    det = Detection(id="0:0", frame_id=0, score=0.9, box_xyxy=np.array([20.0, 10.0, 60.0, 90.0]))
    rec.seen["0:0"] = (frame, det)
    rec.frames[0] = frame
    result = MagicMock(
        instances=[], detection_status={"0:0": "rejected"}, reject_reasons={"0:0": "outside_recon"}
    )
    out = worker.frame_boxes_payload(result, rec)
    assert out["photos_used"] == [2]
    assert out["boxes"] == [
        {
            "id": "0:0",
            "photo": 2,
            "box": [0.1, 0.1, 0.3, 0.9],
            "score": 0.9,
            "kept": False,
            "object": None,
            "status": "rejected",
            "reason": "outside_recon",
        }
    ]


def test_box_recorder_forwards_attributes_to_the_detector(worker):
    class Det:
        name, version, supports_negatives, compile_mode = "d", "1", True, None

        def detect(self, frames, prompt, exemplars=None):
            return []

    inner = Det()
    rec = worker.BoxRecorder(inner, "p")
    rec.compile_mode = "max"  # configure_inference sets this; it must reach the real detector
    assert inner.compile_mode == "max"
    assert (rec.name, rec.version, rec.supports_negatives) == ("d", "1", True)
    assert not hasattr(rec, "preload_workers")


def test_exclusions_are_validated_before_any_work(worker):
    assert worker.parse_exclusions(None) == []
    assert worker.parse_exclusions([" Thermos ", "", "thermos", "tumbler"]) == [
        "Thermos",
        "tumbler",
    ]
    for bad, code in [
        ("thermos", "bad_payload"),
        ([1], "bad_payload"),
        ([f"x{i}" for i in range(worker.MAX_EXCLUSIONS + 1)], "too_many_exclusions"),
        (["y" * (worker.MAX_EXCLUSION_CHARS + 1)], "exclusion_too_long"),
    ]:
        with pytest.raises(worker.GuardrailError) as ei:
            worker.parse_exclusions(bad)
        assert ei.value.code == code
    with pytest.raises(worker.HTTPException) as he:
        worker.count_payload({"prompt": "not leaves", "frames_b64": [b64()]}, None, (None, None))
    assert he.value.status_code == 422 and he.value.detail["code"] == "bad_prompt"


def test_exclusions_reach_the_pipeline_and_mark_overlay_boxes(worker, tmp_path, monkeypatch):
    from tests.test_pipeline import OBJECTS, PlaneRecon
    from tests.test_prompts import PhraseFake, _decoy_scene

    monkeypatch.setenv("COUNTONCE_PRIVACY_BLUR", "0")
    img_dir, by_phrase = _decoy_scene(tmp_path)
    frames = [b64((img_dir / f"f{i}.png").read_bytes()) for i in range(len(by_phrase["widgets"]))]
    payload = {
        "prompt": "widgets",
        "frames_b64": frames,
        "negative_prompts": ["thermos", " Thermos "],
        "frame_boxes": True,
    }
    out = worker.count_payload(payload, None, (PhraseFake(by_phrase), PlaneRecon()))

    assert out["count"] == len(OBJECTS) - 2
    assert out["negative_prompts"] == ["thermos"]
    boxes = out["frame_boxes"]["boxes"]
    excluded = [b for b in boxes if b["status"] == "excluded"]
    n_decoy = sum(len(v) for v in by_phrase["thermos"].values())
    assert len(excluded) == n_decoy
    assert all(not b["kept"] and b["reason"] == "matches_exclusion" for b in excluded)
    assert len({b["object"] for b in boxes if b["kept"]}) == out["count"]
