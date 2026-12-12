"""CPU unit tests for ``pick_autocast_dtype`` (no GPU needed)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", exc_type=ImportError)

from countonce.recon import vggt  # noqa: E402


def test_no_cuda_picks_bfloat16(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert vggt.pick_autocast_dtype() == torch.bfloat16


@pytest.mark.parametrize(("major", "expected"), [(7, "float16"), (8, "bfloat16"), (9, "bfloat16")])
def test_cuda_capability_selects_dtype(
    monkeypatch: pytest.MonkeyPatch, major: int, expected: str
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (major, 0))
    assert vggt.pick_autocast_dtype() == getattr(torch, expected)
