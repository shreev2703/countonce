from __future__ import annotations

import numpy as np
import pytest

from bench.order_invariance import ensemble_orders, order_ensemble


def test_orders_deterministic_distinct_and_start_with_identity() -> None:
    a = ensemble_orders(6, 3, seed=1)
    b = ensemble_orders(6, 3, seed=1)
    assert len(a) == 3
    assert list(a[0]) == list(range(6))
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert len({tuple(o.tolist()) for o in a}) == 3


def test_median_and_spread() -> None:
    vals = iter([10, 14, 12])
    res = order_ensemble(5, lambda _o: next(vals))
    assert res.counts == (10, 14, 12)
    assert res.median == 12
    assert res.spread == 4


def test_order_invariant_counter_has_zero_spread() -> None:
    res = order_ensemble(4, lambda o: len(set(o.tolist())))
    assert res.spread == 0 and res.median == 4


def test_small_n_caps_distinct_orders() -> None:
    assert len(ensemble_orders(2, 3)) == 2  # only 2! = 2 orders exist
    with pytest.raises(ValueError):
        ensemble_orders(3, 0)
