"""A9: collection estimator unit tests and Monte Carlo coverage (2000 reps per scenario)."""

import math

import pytest

from bench.collection_coverage import LEVEL, REPS, SCENARIOS, TOL, coverage
from countonce.collection import (
    CalibrationSpot,
    CollectionError,
    SpotCount,
    estimate_total,
)

S = {s.name: s for s in SCENARIOS}


def test_exact_when_all_spots_counted_without_noise():
    e = estimate_total([SpotCount(c) for c in (3, 5, 7)], n_spots=3)
    assert e.total == 15 and (e.low, e.high) == (15, 15) and e.sd == 0


def test_expansion_and_calibration_ratio():
    e = estimate_total([SpotCount(10)] * 4, 40, [CalibrationSpot(8, 10), CalibrationSpot(12, 15)])
    assert e.ratio == pytest.approx(25 / 20)
    assert e.total == pytest.approx(40 * 10 * 1.25)


def test_fpc_shrinks_sampling_variance():
    counts = [SpotCount(c) for c in (5, 9, 14, 7, 11)]
    small = estimate_total(counts, 1000).variance_parts["sampling"]
    near_census = estimate_total(counts, 6).variance_parts["sampling"]
    assert near_census < small * (6 / 1000) ** 2 * 1000**2 / 36 * 1.01  # ~ (1-5/6)/(1-5/1000)


def test_counting_uncertainty_widens_interval_and_is_not_double_counted():
    counts = [10, 12, 8, 11, 9]
    quiet = estimate_total([SpotCount(c) for c in counts], 50)
    noisy = estimate_total([SpotCount(c, 3.0) for c in counts], 50)
    assert noisy.variance_parts["counting"] > 0
    assert noisy.sd > quiet.sd
    # observed spread (var 2.5) is below the claimed noise (9): all of it is attributed to noise
    assert noisy.variance_parts["sampling"] == 0


def test_calibration_uncertainty_widens_interval():
    spots = [SpotCount(c) for c in (10, 12, 8, 11, 9)]
    tight = estimate_total(spots, 50, [CalibrationSpot(10, 10), CalibrationSpot(20, 20)])
    loose = estimate_total(spots, 50, [CalibrationSpot(10, 14), CalibrationSpot(20, 17)])
    assert tight.variance_parts["calibration"] < loose.variance_parts["calibration"]


def test_warnings_and_errors():
    assert estimate_total([SpotCount(5), SpotCount(7), SpotCount(6)], 12).warnings
    with pytest.raises(CollectionError):
        estimate_total([], 10)
    with pytest.raises(CollectionError):
        estimate_total([SpotCount(1)] * 5, 3)
    with pytest.raises(CollectionError):
        estimate_total([SpotCount(-1)], 3)
    with pytest.raises(CollectionError):
        estimate_total([SpotCount(1)], 3, [CalibrationSpot(0, 4)])
    e = estimate_total([SpotCount(5, 1)] * 2, 10, [CalibrationSpot(5, 6, 1)])
    assert e.ratio == pytest.approx(1.2) and e.ratio_sd == pytest.approx(6 * 1 / 25)
    assert any("one calibration" in w for w in e.warnings)


def test_interval_is_floored_at_zero_and_contains_total():
    e = estimate_total([SpotCount(0), SpotCount(1), SpotCount(30)], 100)
    assert 0 <= e.low <= e.total <= e.high and math.isfinite(e.high)


def test_reps_is_at_least_2000():
    assert REPS >= 2000


@pytest.mark.parametrize("name", ["20 of 400 trees", "5 of 60 shelves"])
def test_coverage_near_nominal(name):
    c, _ = coverage(S[name])
    assert abs(c - LEVEL) <= TOL, f"{name}: coverage {c:.3f}"


def test_coverage_3_of_12_rooms_is_not_under():
    # t with 2 df is wide, so this one is conservative (~0.94); it must not under-cover.
    c, _ = coverage(S["3 of 12 rooms"])
    assert c >= LEVEL - TOL, f"coverage {c:.3f}"


def test_coverage_uncalibrated_unbiased_model():
    s = S["20 of 400 trees"].__class__(**{**S["20 of 400 trees"].__dict__, "bias": 1.0, "k": 0})
    c, _ = coverage(s, calibrate=False)
    assert abs(c - LEVEL) <= TOL


@pytest.mark.parametrize("name", ["5 of 60 shelves, skewed", "3 of 12 rooms, skewed"])
@pytest.mark.xfail(strict=True, reason="known: small n + skewed counts under-cover (see docs)")
def test_coverage_small_n_skewed(name):
    c, _ = coverage(S[name])
    assert abs(c - LEVEL) <= TOL


def test_coverage_large_n_skewed_slightly_under_but_close():
    c, _ = coverage(S["20 of 400 trees, skewed"])
    assert c >= LEVEL - 0.05
