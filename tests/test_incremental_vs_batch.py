"""E5 harness: refuses to start on a busy GPU (one GPU job at a time)."""

from __future__ import annotations

from bench import incremental_vs_batch as ivb


def test_busy_gpu_leaves_run_pending(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ivb, "gpu_idle", lambda *a, **k: False)
    out = tmp_path / "x.csv"
    assert ivb.main(["--out", str(out)]) == 3
    assert not out.exists()
    assert "GPU busy" in capsys.readouterr().err
