"""``.running`` markers: the results guard skips subtrees owned by a live detached run."""

import os
import subprocess
import sys
from pathlib import Path

from countonce.run_marker import MARKER, running_marker
from tests.conftest import _snapshot


def _tree(tmp_path: Path) -> Path:
    (tmp_path / "results" / "run").mkdir(parents=True)
    (tmp_path / "docs").mkdir()
    (tmp_path / "results" / "run" / "a.csv").write_text("1")
    return tmp_path


def test_live_marker_hides_subtree(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    (root / "results" / "run" / MARKER).write_text(f"{os.getpid()}\n")
    assert _snapshot(root) == {}


def test_dead_marker_does_not_hide(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    (root / "results" / "run" / MARKER).write_text(f"{proc.pid}\n")
    assert "results/run/a.csv" in _snapshot(root)


def test_garbage_marker_does_not_hide(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    (root / "results" / "run" / MARKER).write_text("not a pid")
    assert "results/run/a.csv" in _snapshot(root)


def test_context_manager_writes_and_removes(tmp_path: Path) -> None:
    with running_marker(tmp_path / "out"):
        assert (tmp_path / "out" / MARKER).read_text().strip() == str(os.getpid())
    assert not (tmp_path / "out" / MARKER).exists()


def test_gitignore_covers_sqlite() -> None:
    text = (Path(__file__).resolve().parents[1] / ".gitignore").read_text()
    assert "*.db" in text.split()


def test_shared_cache_is_ignored(tmp_path: Path) -> None:
    """``results/cache/`` (content-addressed, no marker) never trips the guard."""
    root = _tree(tmp_path)
    cache = root / "results" / "cache" / "recon"
    cache.mkdir(parents=True)
    (cache / "abc.npz").write_bytes(b"x")
    (root / "results" / "cache_notes.csv").write_text("1")  # sibling with the same prefix
    snap = _snapshot(root)
    assert "results/cache/recon/abc.npz" not in snap
    assert "results/cache_notes.csv" in snap and "results/run/a.csv" in snap
