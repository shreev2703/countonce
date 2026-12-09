"""A-priori validity gate on the Fuji overview camera path, and its use in registration."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from bench import fuji_core as fc
from countonce.recon.align import Sim3

TREES = {f"T{i}": 68.0 + i for i in range(10)}  # 1 m apart along the row, like Fuji-SfM
GT_Y = np.linspace(67.5, 77.5, 200)


def test_good_camera_path_passes() -> None:
    cam_y = np.linspace(67.0, 78.0, 291)
    assert fc.overview_problems(cam_y, GT_Y, TREES) == []


def test_reversed_direction_is_fine() -> None:
    assert fc.overview_problems(np.linspace(78.0, 67.0, 291), GT_Y, TREES) == []


def test_collapsed_path_like_v3_west_fails_every_check() -> None:
    rng = np.random.default_rng(0)
    cam_y = 72.9 + rng.uniform(0, 0.88, 291)  # 0.88 m span, jittering back and forth
    problems = fc.overview_problems(cam_y, GT_Y, TREES)
    assert any("camera span" in p for p in problems)
    assert any("monotonic" in p for p in problems)
    assert any("share a k=10 window" in p for p in problems)


def test_trees_sharing_a_window_fail_even_with_long_monotonic_path() -> None:
    # covers the row and is monotonic, but 280 frames crawl 1 cm, then 11 frames jump 8 m
    cam_y = np.r_[67.0 + np.linspace(0, 0.01, 280), np.linspace(70, 78, 11)]
    problems = fc.overview_problems(cam_y, GT_Y, TREES)
    assert problems and all("share" in p for p in problems)


def test_register_to_gt_prefers_accepted_candidate() -> None:
    rng = np.random.default_rng(1)
    x = rng.gamma(2.0, 1.5, 120)
    gt = np.stack([x, rng.normal(0, 0.8, 120) + 0.2 * x, rng.normal(0, 0.3, 120)], 1) * 2
    rot = Rotation.from_euler("zyx", [40, -25, 70], degrees=True).as_matrix()
    true = Sim3(0.37, rot, np.array([3.0, -2.0, 1.5]))
    src = true.inverse().apply(gt)
    best = fc.register_to_gt(src, gt)
    assert best.sim.s == pytest.approx(true.s, rel=0.02)

    def reject_true(sim: Sim3) -> bool:
        return abs(sim.s - true.s) > 0.02 * true.s or np.linalg.norm(sim.t - true.t) > 0.05

    alt = fc.register_to_gt(src, gt, accept=reject_true)
    assert reject_true(alt.sim) and alt.candidate != best.candidate
    # nothing accepted: fall back to the best overall; the caller's gate reports the failure
    assert fc.register_to_gt(src, gt, accept=lambda s: False).candidate == best.candidate
