"""E6 decomposition arithmetic (bench/v4_k20_decompose.py), on a hand-built result."""

from bench.v4_k20_decompose import decompose, mechanism


def _res():
    inst = [
        {"id": 0, "members": ["a", "b", "c"]},  # fruit 1, three views
        {"id": 1, "members": ["d"]},  # fruit 1 again: single-view duplicate
        {"id": 2, "members": ["e", "f"]},  # fruit 2 + fruit 3: one wrong merge
        {"id": 3, "members": ["g", "h"]},  # fruit 2 again: track duplicate (g,h is 2 boxes)
        {"id": 4, "members": ["i"]},  # no label: false positive
    ]
    ev = [
        {"det_a": "a", "det_b": "d", "reason": "reproj_reject"},
        {"det_a": "a", "det_b": "b", "reason": "matched"},
    ]
    dets = [{"id": x} for x in "abcdefghi"]
    return {"instances": inst, "match_evidence": ev, "detections": dets}


LABELS = {"a": 1, "b": 1, "c": 1, "d": 1, "e": 2, "f": 3, "g": 2, "h": 2, "i": -1}


def test_decompose_counts():
    d = decompose(_res(), LABELS, visible={1, 2, 3, 4}, gt=5)
    assert d["pred"] == 5 and d["missed"] == 1  # fruit 4 is visible, never detected
    assert d["n_detected_true"] == 3
    assert d["duplicates"] == 2  # fruit 1: inst 1; fruit 2 (inst 2, 3 tie broken by size)
    assert d["dup_from_singleton"] == 1 and d["dup_from_track"] == 1
    assert d["fp_instances"] == 1 and d["wrong_merges"] == 1
    assert (
        d["pred"] == d["n_detected_true"] + d["duplicates"] + d["fp_instances"] - d["merge_saving"]
    )
    assert d["chains_broken"] == 2  # fruits 1 and 2 are split
    assert d["chains_broken_reproj_refused"] == 1 and d["chains_broken_never_paired"] == 1


def test_mechanism_shares():
    m = mechanism(_res())
    assert m["n_singleton_instances"] == 2 and m["fallback_instance_share"] == 0.4
    assert m["edges_reproj_rejected"] == 1 and m["reproj_reject_share"] == 0.5
