"""scripts/fetch_real_demo_scenes.py: dry run, member selection and safe extraction (no network)."""

from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_real_demo_scenes.py"
spec = importlib.util.spec_from_file_location("fetch_real_demo_scenes", SCRIPT)
assert spec and spec.loader
fetch = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = fetch
spec.loader.exec_module(fetch)

NAMES = [
    "real/tree_01/images/",
    *[f"real/tree_01/images/{i:03d}.jpg" for i in range(10)],
    "real/tree_01/transforms.json",
    "real/tree_02/images/000.png",
    "real/tree_02/masks.npz",
]


def test_dry_run_prints_plan_and_writes_nothing(tmp_path, capsys):
    out = tmp_path / "scenes"
    assert fetch.main(["--dry-run", "--out", str(out), "--scene", "tree_01"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["source"]["license"] == "CC BY 4.0"
    assert info["scene_filter"] == "tree_01"
    assert not out.exists()


def test_select_members_filters_scene_and_strides_images():
    got = fetch.select_members(NAMES, "tree_01", 5)
    images = [n for n in got if n.endswith(".jpg")]
    assert len(images) == 5
    assert images == sorted(images)
    assert "real/tree_01/transforms.json" in got
    assert not any("tree_02" in n for n in got)


def test_select_members_no_cap_and_no_scene():
    got = fetch.select_members(NAMES, None, 0)
    assert sum(n.endswith((".jpg", ".png")) for n in got) == 11
    assert "real/tree_02/masks.npz" not in got


def test_extract_writes_only_selected(tmp_path):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for n in NAMES:
            if not n.endswith("/"):
                zf.writestr(n, b"x")
    members = fetch.select_members(NAMES, "tree_01", 3)
    out = tmp_path / "out"
    written = fetch.extract(archive, out, members)
    assert len(written) == len(members)
    assert all(p.is_file() and p.is_relative_to(out) for p in written)


def test_extract_rejects_path_traversal(tmp_path):
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escape.jpg", b"x")
    with pytest.raises(ValueError, match="unsafe"):
        fetch.extract(archive, tmp_path / "out", ["../escape.jpg"])
    assert not (tmp_path / "escape.jpg").exists()


def test_md5_of(tmp_path):
    f = tmp_path / "f"
    f.write_bytes(b"abc")
    assert fetch.md5_of(f) == "900150983cd24fb0d6963f7d28e17f72"
