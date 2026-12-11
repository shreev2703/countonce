"""X4 prompt audit: the detector prompt recorded in each committed run vs code and docs."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PIVOT_FRUITS = {"apple", "pear", "lemon", "plum", "mango", "peach"}


def pivot_a_prompts() -> Counter:
    return Counter(
        json.loads(p.read_text()).get("prompt")
        for p in (ROOT / "results/pivot_a/runs").glob("*/result.json")
    )


def demo_prompts() -> dict[str, str]:
    return {
        p.parent.name: json.loads(p.read_text())["prompt"]
        for p in (ROOT / "web/public/demo").glob("*/manifest.json")
    }


def fuji_prompt() -> str | None:
    m = re.search(r'^PROMPT = "([^"]+)"', (ROOT / "scripts/run_fuji_core.py").read_text(), re.M)
    return m.group(1) if m else None


def problems(include_runs: bool = True) -> list[str]:
    out: list[str] = []
    if include_runs:
        bad = set(pivot_a_prompts()) - PIVOT_FRUITS
        if bad:
            out.append(f"pivot_a runs with unexpected prompts: {sorted(map(str, bad))}")
    if fuji_prompt() != "apple":
        out.append(f"fuji prompt is {fuji_prompt()!r}, docs say 'apple'")
    for scene, prompt in demo_prompts().items():
        want = "red sphere" if scene == "tiny" else "apple"
        if prompt != want:
            out.append(f"demo {scene}: prompt {prompt!r}, expected {want!r}")
    if 'prompt "fruit"' in (ROOT / "docs/paper/paper.md").read_text():
        out.append('paper.md still says the sweep prompt is "fruit"')
    if 'main config (prompt "fruit"' in (ROOT / "docs/REPORT.md").read_text():
        out.append('REPORT.md still says the main config prompt is "fruit"')
    return out


if __name__ == "__main__":
    found = problems()
    print("\n".join(found) or "prompt audit ok")
    raise SystemExit(1 if found else 0)
