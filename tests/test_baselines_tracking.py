"""2D tracking baseline (bench/baselines/tracking.py): deterministic synthetic trajectories."""

from __future__ import annotations

import numpy as np

from bench.baselines import BASELINES
from bench.baselines.tracking import count_unique_tracks


def _box(x: float, y: float = 100.0, s: float = 40.0) -> list[float]:
    return [x, y, x + s, y + s]


def _frame(*boxes: list[float]) -> tuple[np.ndarray, np.ndarray]:
    return np.array(boxes, float).reshape(-1, 4), np.full(len(boxes), 0.9)


def test_moving_object_with_occluded_frame_is_one_track() -> None:
    frames = [_frame(_box(10 + 8 * t)) for t in range(5)]
    frames[2] = _frame()  # occluded
    assert count_unique_tracks(frames) == 1


def test_two_disjoint_objects_are_two_tracks() -> None:
    frames = [_frame(_box(10 + 5 * t), _box(400 - 5 * t, 300)) for t in range(5)]
    assert count_unique_tracks(frames) == 2


def test_sum_overcounts_where_tracking_does_not() -> None:
    frames = [_frame(_box(10 + 5 * t)) for t in range(5)]
    assert BASELINES["sum"]([1] * 5) == 5
    assert count_unique_tracks(frames) == 1


def test_empty_and_roi_filter_and_hook() -> None:
    assert count_unique_tracks([]) == 0
    frames = [_frame(_box(10 + 5 * t), _box(400, 300)) for t in range(3)]
    keep = [[True, False]] * 3
    assert count_unique_tracks(frames, keep=keep) == 1

    def one_id_per_det(fr):  # custom backend hook: every detection is its own track
        return [np.arange(len(b)) + 10 * t for t, (b, _) in enumerate(fr)]

    assert count_unique_tracks(frames, tracker=one_id_per_det) == 6


def test_sweep_tracking_count_uses_detector_boxes(tmp_path) -> None:
    from types import SimpleNamespace

    from bench import sweep
    from countonce.types import Detection

    class FakeDet:
        def detect(self, frames, prompt):
            return [
                Detection(id=f"{f.id}:0", frame_id=f.id, score=0.9,
                          box_xyxy=np.array(_box(10 + 5 * i), float))
                for i, f in enumerate(frames)
            ]  # fmt: skip

    paths = []
    for i in range(4):
        p = tmp_path / f"{i}.png"
        from PIL import Image

        Image.new("RGB", (8, 8)).save(p)
        paths.append(p)
    conf = SimpleNamespace(cache_dir=None, score_threshold=0.3)
    assert sweep.tracking_count(paths, "apple", conf, FakeDet()) == 1.0
