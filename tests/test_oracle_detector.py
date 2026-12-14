"""Oracle detector (Q4 oracle check): exact round-trip, loud failure on a missing frame, wiring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from countonce.config import Config
from countonce.detect.oracle import OracleDetector, pixel_key, write_boxes_file
from countonce.pipeline import build_detector, make_frames

TINY = Path(__file__).resolve().parents[1] / "examples" / "tiny_scene"


def _frames(tmp_path: Path, n: int) -> list[Path]:
    paths = []
    for i in range(n):
        p = tmp_path / f"f{i}.png"
        Image.new("RGB", (40, 30), (10 * i, 20, 30)).save(p)  # distinct content -> distinct sha
        paths.append(p)
    return paths


def test_boxes_round_trip_exactly(tmp_path: Path) -> None:
    frames = make_frames(_frames(tmp_path, 2))
    truth = {
        pixel_key(frames[0].path): [[1.0, 2.0, 5.5, 7.0], [10.0, 10.0, 20.0, 25.0]],
        pixel_key(frames[1].path): [[0.0, 0.0, 3.0, 3.0]],
    }
    det = OracleDetector(write_boxes_file(tmp_path / "oracle_boxes.json", truth), score=0.9)
    out = det.detect(frames, "anything")
    assert [d.id for d in out] == ["0:0", "0:1", "1:0"]
    assert all(d.score == 0.9 for d in out)
    for f in frames:
        got = [d.box_xyxy.tolist() for d in out if d.frame_id == f.id]  # type: ignore[union-attr]
        assert got == truth[pixel_key(f.path)]


def test_frame_with_no_true_objects_gives_no_detections(tmp_path: Path) -> None:
    frames = make_frames(_frames(tmp_path, 1))
    det = OracleDetector(write_boxes_file(tmp_path / "b.json", {pixel_key(frames[0].path): []}))
    assert det.detect(frames, "x") == []


def test_missing_frame_raises_not_zero(tmp_path: Path) -> None:
    frames = make_frames(_frames(tmp_path, 2))
    det = OracleDetector(
        write_boxes_file(tmp_path / "b.json", {pixel_key(frames[0].path): [[0, 0, 1, 1]]})
    )
    with pytest.raises(KeyError, match="no entry"):
        det.detect(frames, "x")


def test_wrong_format_rejected(tmp_path: Path) -> None:
    p = tmp_path / "b.json"
    p.write_text('{"boxes": {}}')
    with pytest.raises(ValueError, match="countonce-oracle-boxes-2"):
        OracleDetector(p)


def test_pixel_key_survives_reencoding(tmp_path: Path) -> None:
    from countonce.ingest.sanitize import sanitize_image

    (src,) = _frames(tmp_path, 1)
    clean = sanitize_image(src, tmp_path / "clean")
    assert clean.read_bytes() != src.read_bytes() or clean != src
    assert pixel_key(clean) == pixel_key(src)


def test_cache_key_follows_content_not_path(tmp_path: Path) -> None:
    a = OracleDetector(write_boxes_file(tmp_path / "a.json", {"s": [[0, 0, 1, 1]]}))
    b = OracleDetector(write_boxes_file(tmp_path / "b.json", {"s": [[0, 0, 1, 1]]}))
    c = OracleDetector(write_boxes_file(tmp_path / "c.json", {"s": [[0, 0, 2, 2]]}))
    assert a.config() == b.config() != c.config()


def test_config_builds_oracle(tmp_path: Path) -> None:
    p = write_boxes_file(tmp_path / "b.json", {})
    det = build_detector(Config(detector="oracle", detector_options={"boxes_file": str(p)}))
    assert isinstance(det, OracleDetector)


class _BoxOnly:
    """Colour-blob detections with masks dropped and score 1: what the oracle should serve."""

    name, version = "box_only_ref", "1"

    def config(self) -> dict[str, object]:
        return {}

    def detect(self, frames, prompt, exemplars=None):  # type: ignore[no-untyped-def]
        from dataclasses import replace

        from countonce.detect.color_blob import ColorBlobDetector

        return [
            replace(d, mask=None, label=None, score=1.0)
            for d in ColorBlobDetector().detect(frames, prompt)
        ]


def test_pipeline_counts_true_boxes_on_tiny_scene(tmp_path: Path) -> None:
    """End to end on CPU through ``Config(detector="oracle")``: the same boxes give the same count
    as when injected directly, so the config path, re-encoding and keys all line up."""
    from countonce import pipeline

    paths = sorted(TINY.glob("view_*.png"))
    frames = make_frames(paths)
    ref_dets = _BoxOnly().detect(frames, "red sphere")
    truth = {
        pixel_key(f.path): [np.asarray(d.box_xyxy).tolist() for d in ref_dets if d.frame_id == f.id]
        for f in frames
    }
    assert sum(map(len, truth.values())) > 0
    boxes = write_boxes_file(tmp_path / "oracle_boxes.json", truth)
    common = {
        "backbone": "fixture",
        "backbone_options": {"scene": str(TINY / "scene.json")},
        "dedup_threshold": 0.0,
        "score_threshold": 0.0,
    }
    ref = pipeline.run(
        paths,
        "red sphere",
        Config(out_dir=str(tmp_path / "ref"), **common),
        detector=_BoxOnly(),
        export=False,  # type: ignore[arg-type]
    )
    got = pipeline.run(
        paths,
        "red sphere",
        Config(
            out_dir=str(tmp_path / "o"),
            detector="oracle",
            detector_options={"boxes_file": str(boxes)},
            **common,
        ),
        export=False,
    )
    assert got.count == ref.count
