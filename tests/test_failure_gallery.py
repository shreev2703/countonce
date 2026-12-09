"""Failure gallery export (task A7): labels, quota, determinism, no image references."""

import csv
import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "gallery", ROOT / "scripts" / "export_failure_gallery.py"
)
gallery = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gallery)


def _rows():
    with gallery.SRC.open() as f:
        return list(csv.DictReader(f))


def test_select_is_deterministic_and_quota_bounded():
    a, b = gallery.select(_rows()), gallery.select(_rows())
    assert a == b
    assert 8 <= len(a) <= 10
    for label, n in gallery.QUOTA.items():
        assert sum(r["label"] == label for r in a) <= n
    assert len({(r["scene"], r["condition"]) for r in a}) == len(a)


def test_labels_match_counts():
    for r in gallery.select(_rows()):
        label, _ = gallery.classify(r)
        assert label == r["label"]
        if label == "missed":
            assert float(r["missed"]) >= max(float(r["duplicates"]), float(r["false_positives"]))


def test_classify_priority():
    base = {
        "missed": "5",
        "duplicates": "9",
        "false_positives": "1",
        "wrong_merges": "0",
        "n_lift_failed": "0",
    }
    assert gallery.classify(base)[0] == "duplicate"
    assert gallery.classify({**base, "wrong_merges": "1"})[0] == "bad_geometry"
    assert (
        gallery.classify({**base, "missed": "0", "duplicates": "0", "false_positives": "0"}) is None
    )


def test_gallery_doc_has_no_images_and_matches_script():
    text = gallery.OUT_MD.read_text()
    assert not re.search(r"!\[|<img|\.(?:jpg|jpeg|png)\b", text, re.I)
    assert text == gallery.render(gallery.select(_rows()))
