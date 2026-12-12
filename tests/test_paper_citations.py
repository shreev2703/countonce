"""Every number paragraph of docs/paper/paper.md cites a committed CSV/JSON."""

import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "docs" / "paper" / "paper.md"
SRC = re.compile(r"<!--[^>]*?\b(results|docs|configs)/")
NUMBER = re.compile(r"\d+\.\d|\d+%|\b\d{3,}\b")
EXEMPT = (
    "#",
    "*Draft",
    "FruitNeRF (arXiv",
    "1. **Detect",
    "2. **Reconstruct",
    "3. **Lift",
    "4. **Associate",
    "5. **Baselines",
)


def test_paper_numbers_cite_results():
    blocks = re.split(r"\n\s*\n", PAPER.read_text())
    bad = []
    for i, block in enumerate(blocks):
        b = block.strip()
        if not b or b.startswith(EXEMPT) or not NUMBER.search(b):
            continue
        nxt = blocks[i + 1] if i + 1 < len(blocks) else ""
        if not SRC.search(b) and not SRC.match(nxt.lstrip()):
            bad.append(b[:70])
    assert not bad, bad


def test_paper_points_at_existing_results():
    text = PAPER.read_text()
    for path in set(re.findall(r"\b(?:results|docs|configs)/[\w./]+\.(?:csv|json|md|yaml)", text)):
        assert (PAPER.parents[2] / path).exists(), path
