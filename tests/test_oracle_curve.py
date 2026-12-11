"""P4 oracle-degradation harness on a tiny synthetic fixture."""

from __future__ import annotations

import numpy as np
import pytest

from bench import failure_sources as fs
from bench import oracle_curve as oc
from bench.figures import fig_oracle_degradation
from synth.geometry import GeometryConfig, generate_episode


@pytest.fixture(scope="module")
def bundle() -> fs.SceneBundle:
    ep = generate_episode(3, GeometryConfig(n_instances=(6, 8), n_views=(4, 5)))
    return fs.synth_bundle(ep, seed=3)


def test_degrade_is_nested_and_seeded(bundle):
    base, _ = fs.oracle_detections(bundle)
    a = oc.degrade(base, bundle.frames, 0.25, 0.0, seed=1)
    b = oc.degrade(base, bundle.frames, 0.5, 0.0, seed=1)
    assert {d.id for d in b.dets} <= {d.id for d in a.dets}
    assert [d.id for d in oc.degrade(base, bundle.frames, 0.25, 0.0, seed=1).dets] == [
        d.id for d in a.dets
    ]
    assert len(oc.degrade(base, bundle.frames, 0.0, 0.0).dets) == len(base)
    f = oc.degrade(base, bundle.frames, 0.0, 0.5)
    assert f.n_spurious == round(0.5 * len(base)) and len(f.dets) == len(base) + f.n_spurious
    assert len({d.id for d in f.dets}) == len(f.dets)


def test_grid_rows_share_inputs_across_methods(bundle):
    rows = oc.run_curve([bundle], drop_rates=(0.0, 0.5), fp_rates=(0.0, 0.5))
    assert len(rows) == 4 * len(oc.METHODS)
    by_cell: dict[tuple[float, float], set[str]] = {}
    for r in rows:
        by_cell.setdefault((r["drop_rate"], r["fp_rate"]), set()).add(r["input_hash"])
    assert all(len(v) == 1 for v in by_cell.values())
    assert len({h for v in by_cell.values() for h in v}) == 4


def test_clean_oracle_is_near_exact_and_sum_inflates(bundle):
    rows = oc.run_curve([bundle], drop_rates=(0.0,), fp_rates=(0.0,), geometry="oracle")
    pred = {r["method"]: r["pred"] for r in rows}
    assert abs(pred["v2_drop"] - bundle.true_count) <= 2
    assert pred["sum"] >= pred["max"]
    assert pred["sum"] > bundle.true_count  # every object is seen in several views


def test_fp_inflates_sum_and_drop_deflates(bundle):
    rows = oc.run_curve([bundle], drop_rates=(0.0, 0.5), fp_rates=(0.0, 0.5))
    p = {(r["method"], r["drop_rate"], r["fp_rate"]): r["pred"] for r in rows}
    assert p[("sum", 0.0, 0.5)] > p[("sum", 0.0, 0.0)]
    assert p[("sum", 0.5, 0.0)] < p[("sum", 0.0, 0.0)]


def test_phase_boundary_and_figure(bundle, tmp_path):
    rows = oc.run_curve([bundle], drop_rates=(0.0, 0.25), fp_rates=(0.0, 0.25))
    gap = oc.phase_boundary(rows)
    assert set(gap) == {(d, f) for d in (0.0, 0.25) for f in (0.0, 0.25)}
    assert all(np.isfinite(v) for v in gap.values())
    png = fig_oracle_degradation(rows, tmp_path / "o.png")
    assert png is not None and png.stat().st_size > 0
    assert fig_oracle_degradation([], tmp_path / "x.png") is None


def test_csv_roundtrip(bundle, tmp_path):
    rows = oc.run_curve([bundle], drop_rates=(0.0,), fp_rates=(0.0,))
    oc.write_csv(tmp_path / "c.csv", rows)
    back = oc.read_csv(tmp_path / "c.csv")
    assert len(back) == len(rows) and not list(tmp_path.glob("*.partial"))


@pytest.mark.parametrize("seed", range(6))
def test_noise_free_oracle_v2_within_one_of_truth(seed):
    """SC1: true cameras + exact full-res depth, 0% drop, 0% false positives => v2 within 1."""
    ep = generate_episode(seed, GeometryConfig(n_instances=(10, 20), n_views=(5, 8)))
    b = fs.synth_bundle(ep, seed=seed, grid=oc.ORACLE_GRID)
    rows = oc.run_curve([b], drop_rates=(0.0,), fp_rates=(0.0,), geometry="oracle")
    pred = {r["method"]: r["pred"] for r in rows}
    assert abs(pred["v2_drop"] - b.true_count) <= 1, (seed, pred, b.true_count)
