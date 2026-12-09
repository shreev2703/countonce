import numpy as np
import pytest

from bench import detector_pr as dp


def test_prf_empty_denominators_are_nan():
    p, r, f = dp.prf(0, 0, 0)
    assert np.isnan(p) and np.isnan(r) and np.isnan(f)
    assert dp.prf(3, 1, 2) == pytest.approx((0.75, 0.6, 2 * 3 / (2 * 3 + 1 + 2)))


def test_toy_frame_known_boxes():
    # 4 in-frame GT apples; the last one is occluded (not visible)
    gt = np.array([[100.0, 100.0], [200.0, 100.0], [300.0, 100.0], [400.0, 100.0]])
    vis = np.array([True, True, True, False])
    dets = np.array(
        [
            [110.0, 105.0],  # TP on GT0 (11 px)
            [200.0, 123.0],  # TP on GT1 (23 px, inside 24)
            [335.0, 100.0],  # 35 px from GT2 -> FP
            [402.0, 100.0],  # on the occluded GT3 -> ignored
            [700.0, 500.0],  # nothing near -> FP
        ]
    )
    s = dp.score_frame(dets, gt, vis)
    assert (s.n_det, s.n_gt) == (5, 3)
    assert (s.tp, s.fp, s.fn, s.ignored) == (2, 2, 1, 1)
    assert s.precision == pytest.approx(2 / 4)
    assert s.recall == pytest.approx(2 / 3)
    assert s.f1 == pytest.approx(2 * 2 / (2 * 2 + 2 + 1))


def test_matching_is_one_to_one():
    gt = np.array([[100.0, 100.0]])
    dets = np.array([[100.0, 100.0], [105.0, 100.0]])  # duplicate on one apple
    s = dp.score_frame(dets, gt, np.array([True]))
    assert (s.tp, s.fp, s.fn) == (1, 1, 0)


def test_closest_pair_wins():
    gt = np.array([[100.0, 100.0], [120.0, 100.0]])
    dets = np.array([[118.0, 100.0]])  # nearer GT1 even though GT0 is also within 24 px
    s = dp.score_frame(dets, gt, np.array([True, True]))
    assert (s.tp, s.fp, s.fn) == (1, 0, 1)


def test_empty_frames():
    s = dp.score_frame(np.zeros((0, 2)), np.array([[1.0, 1.0]]), np.array([True]))
    assert (s.tp, s.fp, s.fn) == (0, 0, 1) and s.recall == 0.0 and np.isnan(s.precision)
    s = dp.score_frame(np.array([[1.0, 1.0]]), np.zeros((0, 2)), np.zeros(0, bool))
    assert (s.tp, s.fp, s.fn) == (0, 1, 0) and s.precision == 0.0 and np.isnan(s.recall)


def test_summarize_and_table():
    rows = [
        {"threshold": 0.2, "tp": 2, "fp": 2, "fn": 1, "precision": 0.5, "recall": 2 / 3, "f1": 0.5},
        {"threshold": 0.2, "tp": 0, "fp": 0, "fn": 0, "precision": float("nan"),
         "recall": float("nan"), "f1": float("nan")},
    ]  # fmt: skip
    s = dp.summarize(rows)
    assert s["P"] == pytest.approx(0.5) and s["F1_macro"] == pytest.approx(0.5)
    assert "| 0.2 | 2 | 2 | 2 | 1 |" in dp.render_table(rows, [0.2])


def test_cache_key_depends_on_every_part():
    base = ("gdino", "apple", 0.2, "off", "Tree09/east/k10")
    keys = {dp.cache_key(*base)}
    for i, alt in enumerate(("sam", "pear", 0.3, "640", "Tree09/west/k10")):
        keys.add(dp.cache_key(*(base[:i] + (alt,) + base[i + 1 :])))
    assert len(keys) == 6


def test_unsupported_tiling_and_split_fail_fast():
    with pytest.raises(SystemExit):
        dp.run_harness(tiling="512")
    with pytest.raises(SystemExit):
        dp.run_harness(split="test")


def test_window_id_changes_with_overview_poses_and_range():
    ext = np.zeros((10, 3, 4))
    a = dp.window_id("Tree09", "west", 10, 0, 10, ext)
    assert a.startswith("Tree09/west/k10/0-10/")
    assert dp.window_id("Tree09", "west", 10, 5, 15, ext) != a
    ext2 = ext.copy()
    ext2[0, 0, 3] = 1.0  # a rebuilt overview moves the window's poses
    assert dp.window_id("Tree09", "west", 10, 0, 10, ext2) != a


def test_default_detector_is_untiled_gdino_tiny():
    import inspect

    sig = inspect.signature(dp.run_harness)
    assert sig.parameters["detector"].default == "gdino-tiny"
    assert sig.parameters["tiling"].default == "off"
    assert dp.DETECTORS["gdino-tiny"][1]["model_id"] == "IDEA-Research/grounding-dino-tiny"
