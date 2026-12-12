"""B4: the capture PWA's static shell is consistent, and its node unit tests pass."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent.parent / "app"


def test_manifest_is_installable() -> None:
    m = json.loads((APP / "manifest.webmanifest").read_text())
    assert m["display"] in {"fullscreen", "standalone"}
    assert m["start_url"] and m["name"]
    assert {"192x192", "512x512"} <= {i["sizes"] for i in m["icons"]}
    for icon in m["icons"]:
        assert (APP / icon["src"]).is_file()


def test_service_worker_shell_files_exist() -> None:
    shell = re.search(r"const SHELL = \[(.*?)\];", (APP / "sw.js").read_text(), re.S)
    assert shell
    for name in re.findall(r'"([^"]+)"', shell.group(1)):
        if name != "./":
            assert (APP / name).is_file(), name


def test_index_links_manifest_and_uses_safe_area() -> None:
    html = (APP / "index.html").read_text()
    assert 'rel="manifest"' in html
    assert "viewport-fit=cover" in html
    assert 'type="module" src="src/main.js"' in html


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_node_unit_tests_pass() -> None:
    r = subprocess.run(
        ["node", "--test", "test/"], cwd=APP, capture_output=True, text=True, timeout=120
    )
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


def test_collections_page_is_wired_into_the_shell() -> None:
    html = (APP / "collections.html").read_text()
    assert 'src="src/collections-ui.js"' in html
    sw = (APP / "sw.js").read_text()
    for name in (
        "collections.html",
        "collections.css",
        "src/collections.js",
        "src/collections-ui.js",
    ):
        assert name in sw
        assert (APP / name).is_file()


def test_collection_csv_header_matches_documented_columns() -> None:
    js = (APP / "src" / "collections.js").read_text()
    header = re.search(r"CSV_HEADER = \[(.*?)\]", js, re.S)
    assert header
    cols = re.findall(r'"([^"]+)"', header.group(1))
    doc = (APP.parent / "docs" / "COLLECTIONS.md").read_text()
    for c in cols:
        assert f"`{c}`" in doc, c
