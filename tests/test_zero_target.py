"""Zero-target (gt == 0) scenes: metrics, figures and the tracking baseline never divide by zero."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from bench import figures, metrics
from bench.baselines.tracking import count_unique_tracks
from bench.runner import Job, RunOutput, run_jobs

EMPTY = (np.zeros((0, 4)), np.zeros(0))


def test_tracking_on_all_empty_frames_is_zero() -> None:
    assert count_unique_tracks([EMPTY] * 5) == 0


def test_tracking_empty_frames_between_detections_do_not_crash() -> None:
    box = (np.array([[10.0, 10, 50, 50]]), np.array([0.9]))
    assert count_unique_tracks([EMPTY, box, EMPTY]) == 1


def test_metrics_all_zero_gt_raise_no_warnings_and_are_defined_or_nan() -> None:
    pred, gt = [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert math.isnan(metrics.mape(pred, gt))
        assert metrics.mae(pred, gt) == 1.0
        assert metrics.signed_bias(pred, gt) == 1.0
        assert metrics.within_rate(pred, gt) == pytest.approx(2 / 3)
        z = metrics.zero_count_metrics(pred, gt, [0, 0, 1], [1, 1, 5])
    assert z["false_positive_rate"] == pytest.approx(1 / 3)
    assert z["interval_includes_zero_rate"] == pytest.approx(2 / 3)


def test_zero_count_metrics_without_zero_scenes_is_nan_not_error() -> None:
    z = metrics.zero_count_metrics([4.0], [5.0])
    assert z["n_zero"] == 0 and math.isnan(z["false_positive_rate"])


def test_identity_metrics_with_no_labelled_objects_are_nan() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert math.isnan(metrics.duplicate_rate([], []))
        assert math.isnan(metrics.miss_rate([], [], []))


def _zero_csv(tmp_path):
    path = tmp_path / "zero.csv"
    jobs = [
        Job(f"e{s}", m, n, "even", True, "test", {"tier": "easy"})
        for s in range(3)
        for m in ("co_v2", "sum")
        for n in (3, 10)
    ]
    run_jobs(jobs, lambda j: RunOutput(pred=0.0, gt=0.0, low=0.0, high=1.0), path)
    return path


def test_figures_on_an_all_zero_gt_csv_do_not_divide_by_zero(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    path = _zero_csv(tmp_path)
    rows = figures.load_rows(path)
    assert rows and all(math.isnan(figures.rel_error(r)) for r in rows)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        figures.make_all(path, tmp_path / "figs")
