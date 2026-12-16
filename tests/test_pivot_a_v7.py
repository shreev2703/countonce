"""Q9 v7 protocol logic: exact replay of the prune decision, LOSO cell selection, false-drop
classification and the Config plumbing (no GPU, no data)."""

from __future__ import annotations

from typing import Any

import numpy as np

from bench.pivot_a_v7 import (
    cell_name,
    classify_drop,
    grid_cells,
    parse_cell,
    pruned_entries,
    select_cells,
)
from countonce.config import Config
from countonce.merge.visibility import PRUNE_REASON, SingletonPruneConfig, decide
from countonce.pipeline import singleton_prune_config


def _entry(det_id: str, n_empty: int, n_hit: int, reason: str | None = None) -> dict[str, Any]:
    cfg = SingletonPruneConfig(prune_unoccluded_singletons=True)  # the audit cell (3, 0.35)
    decision, why = decide(n_empty, n_hit, cfg)
    return {
        "det_id": det_id,
        "decision": "kept" if reason else decision,
        "reason": reason or why,
        "views": {
            "clear_empty": list(range(n_empty)),
            "clear_hit": list(range(100, 100 + n_hit)),
            "occluded": [],
            "out_of_frustum": [],
            "no_depth": [],
        },
        "box_xyxy": [10.0, 10.0, 20.0, 20.0],
    }


def test_cell_names_round_trip_and_grid_has_off() -> None:
    cells = grid_cells()
    assert cells[0] is None and len(cells) == 1 + 5 * 3
    for c in cells:
        assert parse_cell(cell_name(c)) == c
    assert cell_name((3, 0.35)) == "mcv3_f0.35"


def test_decide_matches_the_documented_rule() -> None:
    cfg = SingletonPruneConfig(prune_unoccluded_singletons=True, min_clear_views=3)
    assert decide(3, 0, cfg) == ("pruned", PRUNE_REASON)
    assert decide(2, 0, cfg) == ("kept", "occluded_or_out_of_frustum")
    # 10 clear views, 0.35 -> 3 supporting views allowed; 4 hits keep it
    assert decide(6, 4, cfg)[0] == "kept"
    assert decide(7, 3, cfg)[0] == "pruned"


def test_replay_at_the_audit_cell_reproduces_the_runs_decisions() -> None:
    audit = [
        _entry("0:1", 5, 0),
        _entry("1:2", 2, 0),
        _entry("2:3", 6, 4),
        _entry("3:4", 12, 2),
        _entry("4:5", 9, 0, reason="no_3d_point"),
    ]
    got = {a["det_id"] for a in pruned_entries(audit, (3, 0.35))}
    assert got == {a["det_id"] for a in audit if a["decision"] == "pruned"} == {"0:1", "3:4"}
    assert pruned_entries(audit, None) == []
    # a looser cell prunes more, never an entry without a 3D point
    loose = {a["det_id"] for a in pruned_entries(audit, (1, 0.95))}
    assert loose == {"0:1", "1:2", "2:3", "3:4"}


def test_select_uses_only_other_scenes_with_registered_tie_breaks() -> None:
    scenes = ["a", "b", "c"]
    cells = ["off", "mcv3_f0.35", "mcv2_f0.35"]
    ape = {
        ("a", "off"): 0.9, ("a", "mcv3_f0.35"): 0.0, ("a", "mcv2_f0.35"): 0.0,
        ("b", "off"): 0.4, ("b", "mcv3_f0.35"): 0.2, ("b", "mcv2_f0.35"): 0.2,
        ("c", "off"): 0.4, ("c", "mcv3_f0.35"): 0.6, ("c", "mcv2_f0.35"): 0.6,
    }  # fmt: skip
    npr = {(s, c): {"off": 0, "mcv3_f0.35": 5, "mcv2_f0.35": 5}[c] for s in scenes for c in cells}
    sel = select_cells(ape, npr, scenes, cells)
    # held-out a: b+c -> off 0.4, both prune cells 0.4 -> tie -> fewer pruned -> off
    assert sel["a"]["cell"] == "off"
    # held-out c: a+b -> prune cells 0.1 tie (same pruned) -> higher min_clear_views
    assert sel["c"]["cell"] == "mcv3_f0.35"
    npr2 = {**npr, ("a", "mcv2_f0.35"): 1, ("b", "mcv2_f0.35"): 1}
    assert select_cells(ape, npr2, scenes, cells)["c"]["cell"] == "mcv2_f0.35"


def test_classify_drop_uses_the_box_centre_on_a_fruit_component() -> None:
    comp = np.zeros((40, 40), bool)
    comp[14:17, 14:17] = True
    assert classify_drop({"box_xyxy": [10, 10, 20, 20]}, [comp]) == "on_fruit"
    assert classify_drop({"box_xyxy": [25, 25, 35, 35]}, [comp]) == "off_fruit"
    assert classify_drop({"box_xyxy": [25, 25, 35, 35]}, []) == "off_fruit"


def test_config_plumbs_max_support_frac_with_unchanged_default() -> None:
    assert singleton_prune_config(Config()).max_support_frac == 0.35
    assert not singleton_prune_config(Config()).active
    p = singleton_prune_config(
        Config(prune_unoccluded_singletons=True, prune_max_support_frac=0.65)
    )
    assert p.active and p.max_support_frac == 0.65
