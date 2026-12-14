"""Copy the committed demo scenes into ``space/scenes/`` so the Space folder is self-contained.

    python space/build_scenes.py            # all scenes in web/public/demo/
    python space/build_scenes.py --check    # list what would be copied, copy nothing

Run this before uploading ``space/`` to the Hugging Face Hub. Only the files the replay reads are
copied (manifest, result, comparison, provenance, and the photos or CLI overlays), about 4 MB per
real tree. ``space/scenes/`` is git-ignored: the committed source of truth stays in
``web/public/demo/``. FruitNeRF photos are CC BY 4.0; their attribution travels in
``provenance.json`` and is shown under every scene.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "web" / "public" / "demo"
DST = HERE / "scenes"
FILES = ("manifest.json", "result.json", "comparison.json", "provenance.json")
DIRS = ("photos", "overlays")


def plan(src: Path = SRC) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for scene in sorted(p.parent for p in src.glob("*/manifest.json")):
        rel = scene.name
        pairs += [(scene / f, DST / rel / f) for f in FILES if (scene / f).is_file()]
        for d in DIRS:
            files = [p for p in sorted((scene / d).glob("*")) if p.is_file()]
            pairs += [(p, DST / rel / d / p.name) for p in files]
    return pairs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="print the plan, copy nothing")
    a = ap.parse_args(argv)
    pairs = plan()
    if not pairs:
        print(f"no scenes under {SRC}", file=sys.stderr)
        return 1
    size = sum(s.stat().st_size for s, _ in pairs)
    print(f"{len(pairs)} files, {size / 1e6:.1f} MB from {SRC}")
    if a.check:
        for s, d in pairs:
            print(f"  {s.relative_to(SRC)} -> {d.relative_to(HERE)}")
        return 0
    if DST.exists():
        shutil.rmtree(DST)
    for s, d in pairs:
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, d)
    print(f"wrote {DST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
