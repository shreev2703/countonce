"""Published reference numbers (never produced by this repo's code)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_FRUITNERF = Path(__file__).with_name("fruitnerf_published.json")


def load_fruitnerf_published() -> dict[str, Any]:
    """Published FruitNeRF (Meyer et al., IROS 2024, arXiv 2408.06190) Table I rows + citation."""
    data: dict[str, Any] = json.loads(_FRUITNERF.read_text())
    return data


def fruitnerf_reference_rows(mask_source: str = "grounded_sam") -> list[dict[str, Any]]:
    """Plot-ready rows: ``{label, count, gt, source, citation}``, ``count`` = matched fruit.

    ``source='published'`` lets plots style them as reference, not measured.
    """
    return [
        {
            "label": f"FruitNeRF (published, {r['fruit']})",
            "count": r["matched"],
            "gt": r["gt"],
            "source": "published",
            "citation": f"arXiv 2408.06190 {r['table']}, PDF p.{r['pdf_page']}",
        }
        for r in load_fruitnerf_published()["rows"]
        if r["mask_source"] == mask_source
    ]
