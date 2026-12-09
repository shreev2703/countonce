# Ported from vggt-sparse-recon: vggt_bench/plotting.py. Adapted for countonce.
"""Shared figure style so every plot in the README looks consistent."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from matplotlib.figure import Figure


class _LazyPyplot:
    """Import matplotlib on first attribute access so number-only modules never need it."""

    def __getattr__(self, name: str) -> Any:
        import matplotlib

        matplotlib.use("Agg")  # headless: write files, never open windows
        import matplotlib.pyplot as _plt

        return getattr(_plt, name)


plt = _LazyPyplot()

METHOD_COLORS = {"vggt": "#1D9E75", "colmap": "#534AB7"}
METHOD_LABELS = {"vggt": "VGGT (GPU)", "colmap": "COLMAP (CPU SIFT)"}
NEUTRAL = "#5F5E5A"
LIMIT = "#A32D2D"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "legend.frameon": False,
        }
    )


def save(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --- benchmark figures (countonce addition) -------------------------------------------------

_PALETTE = ["#1D9E75", "#534AB7", "#D4761C", "#2B7BB9", "#B8449A", "#8A8A2E", "#A32D2D", "#5F5E5A"]


def color_for(name: str, index: int) -> str:
    """Known methods keep their ported colour; others cycle a fixed palette by index."""
    return METHOD_COLORS.get(name, _PALETTE[index % len(_PALETTE)])
