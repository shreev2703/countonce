"""A9 collection estimator: a total over N spots from n sampled spots.

A *collection* is N spots (trees in an orchard, shelves in a shop, rooms in a house). Counting
every spot is too expensive, so the user counts ``n`` of them (``sampled``) and, optionally,
hand-counts ``k`` extra spots (``calibration``) to learn how the model's count relates to truth.

Estimator (all of it is closed form, no resampling)::

    r      = sum(hand_j) / sum(model_j)             model-vs-hand ratio (1.0 without calibration)
    mbar   = mean(model_i) over the n sampled spots
    total  = N * r * mbar

Variance (delta method, ``r`` and ``mbar`` come from disjoint spots so they are independent)::

    Var(mbar) = (1 - n/N) * v_x / n   +   mean(s_i^2) / n
                 sampling (with FPC)       per-spot counting uncertainty
    Var(r)    = sum((hand_j - r*model_j)^2) / (k-1) / (k * mean(model_j)^2)      (k >= 2)
              = (hand * s / model^2)^2                                         (k == 1, from s)
    Var(total)= N^2 * (r^2 Var(mbar) + mbar^2 Var(r) + Var(r) Var(mbar))

``v_x`` is the between-spot variance of the *true* counts. The observed between-spot variance
already contains the counting noise, so it is removed once (``v_x = max(s_m^2 - mean(s_i^2), 0)``)
to avoid counting the same noise in both terms. Counting errors are assumed independent between
spots. Spots are assumed to be a simple random sample of the collection (the caller's job);
the interval is ``total +- t * sd`` with Satterthwaite degrees of freedom, floored at 0.

Known limits, measured in ``tests/test_collection.py`` and ``docs/COLLECTION_COVERAGE.md``:
with very few sampled spots (3 of 12) and skewed spot counts the interval under-covers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from scipy import stats

DEFAULT_LEVEL = 0.9


class CollectionError(ValueError):
    """Bad input to the estimator (maps to HTTP 400 ``ERR_INVALID_INPUT``)."""


@dataclass(frozen=True)
class SpotCount:
    """One counted spot: the model's count and its 1-sigma counting uncertainty (0 = unknown)."""

    model_count: float
    model_sd: float = 0.0


@dataclass(frozen=True)
class CalibrationSpot:
    """A spot counted by the model and by hand (the hand count is taken as exact)."""

    model_count: float
    hand_count: float
    model_sd: float = 0.0


@dataclass(frozen=True)
class CollectionEstimate:
    total: float
    low: float
    high: float
    level: float
    n_spots: int  # N
    n_sampled: int  # n
    n_calibration: int  # k
    ratio: float  # model-vs-hand correction r (hand / model)
    ratio_sd: float
    sd: float  # standard deviation of the total
    variance_parts: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "interval": {"low": self.low, "high": self.high, "level": self.level},
            "n_spots": self.n_spots,
            "n_sampled": self.n_sampled,
            "n_calibration": self.n_calibration,
            "ratio": self.ratio,
            "ratio_sd": self.ratio_sd,
            "sd": self.sd,
            "variance_parts": dict(self.variance_parts),
            "warnings": list(self.warnings),
        }


def _check(x: float, name: str) -> float:
    if not math.isfinite(x) or x < 0:
        raise CollectionError(f"{name} must be a finite number >= 0, got {x!r}")
    return float(x)


def _ratio(calibration: list[CalibrationSpot]) -> tuple[float, float, list[str]]:
    """Hand / model ratio and its standard deviation."""
    k = len(calibration)
    if k == 0:
        return 1.0, 0.0, []
    sum_m = sum(c.model_count for c in calibration)
    sum_h = sum(c.hand_count for c in calibration)
    if sum_m <= 0:
        raise CollectionError("calibration spots have a model count of 0, so no ratio exists")
    r = sum_h / sum_m
    mbar = sum_m / k
    if k >= 2:
        s2 = sum((c.hand_count - r * c.model_count) ** 2 for c in calibration) / (k - 1)
        return r, math.sqrt(s2 / k) / mbar, []
    c = calibration[0]
    sd = c.hand_count * c.model_sd / c.model_count**2
    return r, sd, ["one calibration spot: the ratio's uncertainty comes from the model sd only"]


def estimate_total(
    sampled: list[SpotCount],
    n_spots: int,
    calibration: list[CalibrationSpot] | None = None,
    level: float = DEFAULT_LEVEL,
) -> CollectionEstimate:
    """Estimate the total count over ``n_spots`` spots from ``sampled`` spots (see module doc)."""
    calibration = list(calibration or [])
    n = len(sampled)
    if n < 1:
        raise CollectionError("need at least one sampled spot")
    if n_spots < n:
        raise CollectionError(f"collection has {n_spots} spots but {n} were sampled")
    if not 0.5 <= level < 1:
        raise CollectionError("level must be in [0.5, 1)")
    for s in sampled:
        _check(s.model_count, "model_count")
        _check(s.model_sd, "model_sd")
    for c in calibration:
        _check(c.model_count, "model_count")
        _check(c.hand_count, "hand_count")
        _check(c.model_sd, "model_sd")

    warnings: list[str] = []
    r, r_sd, w = _ratio(calibration)
    warnings += w
    k = len(calibration)
    counts = [s.model_count for s in sampled]
    mbar = sum(counts) / n
    noise = sum(s.model_sd**2 for s in sampled) / n  # mean per-spot counting variance
    obs_var = sum((x - mbar) ** 2 for x in counts) / (n - 1) if n > 1 else 0.0
    v_x = max(obs_var - noise, 0.0)
    fpc = 1.0 - n / n_spots
    var_sampling = fpc * v_x / n
    var_counting = noise / n
    var_mbar = var_sampling + var_counting
    if n == 1 and n_spots > 1:
        warnings.append(
            "one sampled spot: sampling variance cannot be estimated, interval is too narrow"
        )
    elif n < 5 and n < n_spots:
        warnings.append(f"only {n} sampled spots: the interval is approximate and may under-cover")

    total = n_spots * r * mbar
    var_r = r_sd**2
    parts = {
        "sampling": n_spots**2 * r**2 * var_sampling,
        "counting": n_spots**2 * r**2 * var_counting,
        "calibration": n_spots**2 * (mbar**2 * var_r + var_r * var_mbar),
    }
    var_total = sum(parts.values())
    sd = math.sqrt(var_total)

    # Satterthwaite degrees of freedom: mean part has n-1, ratio part has k-1 (normal if unknown).
    df_mean = max(n - 1, 1)
    v_mean_part = n_spots**2 * r**2 * var_mbar
    v_r_part = parts["calibration"]
    if var_total <= 0:
        df = math.inf
    else:
        denom = v_mean_part**2 / df_mean + (
            v_r_part**2 / (k - 1) if k >= 2 and v_r_part > 0 else 0.0
        )
        df = var_total**2 / denom if denom > 0 else math.inf
    q = stats.t.ppf(0.5 + level / 2, df) if math.isfinite(df) else stats.norm.ppf(0.5 + level / 2)
    low = max(total - float(q) * sd, 0.0)
    high = total + float(q) * sd
    return CollectionEstimate(
        total=total,
        low=low,
        high=high,
        level=level,
        n_spots=n_spots,
        n_sampled=n,
        n_calibration=k,
        ratio=r,
        ratio_sd=r_sd,
        sd=sd,
        variance_parts=parts,
        warnings=warnings,
    )
