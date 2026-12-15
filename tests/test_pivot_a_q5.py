"""Q5 protocol logic: LOSO threshold selection and the Gate G-A part 1 check (no GPU, no data)."""

from __future__ import annotations

from bench.pivot_a_q5 import gate_ga_part1, method_name, parse_method, select_thresholds


def test_method_name_round_trip() -> None:
    assert method_name("v4", 0.1) == "co_v4_vggt__t0.1"
    assert parse_method("co_v6_vggt__t0.3") == ("co_v6_vggt", 0.3)
    assert parse_method("sum__t0.2") == ("sum", 0.2)


def test_select_uses_only_other_scenes_and_ties_go_high() -> None:
    scenes = ["a", "b", "c"]
    grid = [0.1, 0.2]
    ape = {
        ("a", 0.1): 0.0, ("a", 0.2): 9.0,  # a alone strongly prefers 0.1
        ("b", 0.1): 0.5, ("b", 0.2): 0.3,
        ("c", 0.1): 0.5, ("c", 0.2): 0.7,
    }  # fmt: skip
    sel = select_thresholds(ape, scenes, grid)
    # held-out a: b+c -> 0.1: 0.5, 0.2: 0.5 -> tie -> higher threshold, a's own preference unused
    assert sel["a"]["threshold"] == 0.2
    # held-out b: a+c -> 0.1: 0.25, 0.2: 4.85
    assert sel["b"]["threshold"] == 0.1
    assert sel["c"]["threshold"] == 0.1


def _cmp(better: int, lo: float) -> dict:
    return {"scenes_a_better": better, "ci95": [lo, lo + 0.2]}


def test_gate_needs_both_parts() -> None:
    good = {k: {"sum": _cmp(7, 0.01), "max": _cmp(6, 0.02)} for k in (3, 5, 10, 20)}
    assert gate_ga_part1({3: 0.6, 5: 0.5, 10: 0.4, 20: 0.4}, good)["met"]
    # (i) fails: k = 20 above k = 10
    assert not gate_ga_part1({3: 0.6, 5: 0.5, 10: 0.4, 20: 0.41}, good)["met"]
    # (ii) fails on a CI that includes 0, even with most scenes better
    bad = {**good, 20: {"sum": _cmp(7, 0.01), "max": _cmp(7, -0.05)}}
    g = gate_ga_part1({3: 0.6, 5: 0.5, 10: 0.4, 20: 0.3}, bad)
    assert g["i_k20_le_k10"] and not g["ii_pass"] and not g["met"]
    # (ii) fails on fewer than 5 of 9 scenes, even with a positive CI
    few = {**good, 5: {"sum": _cmp(4, 0.01), "max": _cmp(6, 0.02)}}
    assert not gate_ga_part1({3: 0.6, 5: 0.5, 10: 0.4, 20: 0.3}, few)["met"]
    # k = 3 is not part of the rule
    k3 = {**good, 3: {"sum": _cmp(0, -1.0), "max": _cmp(0, -1.0)}}
    assert gate_ga_part1({3: 0.9, 5: 0.5, 10: 0.4, 20: 0.4}, k3)["met"]
