"""SparseCount scoring on top of ``bench.metrics`` and ``bench.stats`` (scene = resampling unit)."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from bench import metrics as M
from bench import stats


def _ci(values: np.ndarray, n_boot: int, seed: int) -> dict[str, float] | None:
    v = values[~np.isnan(values)]
    if v.size == 0:
        return None
    c = stats.bootstrap_ci(v, n_boot=n_boot, seed=seed)
    return {"low": c.low, "high": c.high, "level": c.level}


def summarize(
    pred: Sequence[float], gt: Sequence[float], n_boot: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """MAPE (%, zero-count scenes excluded), mean signed error, MAE and scene-bootstrap 95% CIs."""
    signed = M.signed_errors(pred, gt)
    pct = 100.0 * M.pct_errors(pred, gt)
    mp = M.mape(pred, gt)
    return {
        "n": len(signed),
        "mape": None if math.isnan(mp) else mp,
        "mape_ci": _ci(pct, n_boot, seed),
        "signed_error": float(signed.mean()),
        "signed_error_ci": _ci(signed, n_boot, seed),
        "mae": M.mae(pred, gt),
        "mae_ci": _ci(np.abs(signed), n_boot, seed),
    }


def per_domain(
    domains: Sequence[str],
    pred: Sequence[float],
    gt: Sequence[float],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(domains):
        groups[d].append(i)
    p, g = np.asarray(pred, dtype=float), np.asarray(gt, dtype=float)
    return {
        d: summarize(list(p[idx]), list(g[idx]), n_boot, seed) for d, idx in sorted(groups.items())
    }
