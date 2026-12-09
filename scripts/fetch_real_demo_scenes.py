#!/usr/bin/env python3
"""Fetch public real-world multi-view scenes for the demo gallery (no phone capture needed).

Source: FruitNeRF real orchard scenes, Zenodo 10.5281/zenodo.10869455 (CC BY 4.0,
Meyer, Gilson, Schmid, Stamminger). Attribution and size are logged in docs/DATASETS.md.
The raw images land under ``--out`` (default ``data/demo_scenes``), which is gitignored; they must
never be committed.

    scripts/fetch_real_demo_scenes.py --dry-run                 # print the plan, download nothing
    scripts/fetch_real_demo_scenes.py --scene tree_01 --max-images 40

The archive is ~19 GB, so the download is resumable and MD5-checked. Its internal layout is not
assumed: ``--scene`` keeps only archive members whose path contains that substring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
META_NAMES = {"transforms.json", "LICENSE", "LICENSE.txt", "README", "README.md", "readme.txt"}


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    filename: str
    md5: str
    size_bytes: int
    license: str
    citation: str
    record: str


FRUITNERF_REAL = Source(
    name="fruitnerf-real",
    url="https://zenodo.org/api/records/10869455/files/FruitNeRF_Real.zip/content",
    filename="FruitNeRF_Real.zip",
    md5="4f1e48d284cf52c7fedb360123362b20",
    size_bytes=19_063_402_058,
    license="CC BY 4.0",
    citation=(
        "Meyer, Gilson, Schmid, Stamminger. FruitNeRF: A Unified Neural Radiance Field based "
        "Fruit Counting Framework. Zenodo, doi:10.5281/zenodo.10869455"
    ),
    record="https://zenodo.org/records/10869455",
)
SOURCES = {FRUITNERF_REAL.name: FRUITNERF_REAL}


def md5_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def select_members(names: list[str], scene: str | None, max_images: int) -> list[str]:
    """Image files (and small metadata files) under ``scene``, images capped at ``max_images``.

    Images are taken in sorted order, evenly strided when over the cap so the views still span
    the whole capture.
    """
    keep = [n for n in names if not n.endswith("/") and (scene is None or scene in n)]
    images = sorted(n for n in keep if Path(n).suffix.lower() in IMAGE_EXTS)
    if max_images > 0 and len(images) > max_images:
        step = len(images) / max_images
        images = [images[int(i * step)] for i in range(max_images)]
    meta = sorted(n for n in keep if Path(n).name in META_NAMES)
    return images + meta


def _safe_target(out: Path, member: str) -> Path:
    target = (out / member).resolve()
    if not target.is_relative_to(out.resolve()):
        raise ValueError(f"unsafe archive path: {member!r}")
    return target


def extract(archive: Path, out: Path, members: list[str]) -> list[Path]:
    written = []
    with zipfile.ZipFile(archive) as zf:
        for m in members:
            target = _safe_target(out, m)
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as src, target.open("wb") as dst:
                while block := src.read(1 << 20):
                    dst.write(block)
            written.append(target)
    return written


def download(src: Source, dest: Path) -> None:
    """Resumable HTTP download to ``dest`` (appends from the current size via a Range request)."""
    have = dest.stat().st_size if dest.exists() else 0
    if have >= src.size_bytes:
        return
    req = urllib.request.Request(src.url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("ab" if have else "wb") as f:
        while block := resp.read(1 << 20):
            f.write(block)


def plan(src: Source, out: Path, scene: str | None, max_images: int) -> dict[str, object]:
    return {
        "source": asdict(src),
        "archive": str(out / src.filename),
        "scene_filter": scene,
        "max_images": max_images,
        "download_gb": round(src.size_bytes / 1e9, 1),
        "note": "raw images are gitignored (data/); never commit them",
    }


def run(args: argparse.Namespace) -> int:
    src = SOURCES[args.source]
    out = Path(args.out)
    info = plan(src, out, args.scene, args.max_images)
    if args.dry_run:
        print(json.dumps(info, indent=2))
        return 0
    out.mkdir(parents=True, exist_ok=True)
    archive = out / src.filename
    download(src, archive)
    if md5_of(archive) != src.md5:
        print(f"error: MD5 mismatch for {archive}; delete it and retry", file=sys.stderr)
        return 1
    with zipfile.ZipFile(archive) as zf:
        members = select_members(zf.namelist(), args.scene, args.max_images)
    if not members:
        print("error: no archive members matched --scene", file=sys.stderr)
        return 1
    written = extract(archive, out / "scenes", members)
    (out / "SOURCE.json").write_text(json.dumps(info, indent=2))
    print(f"extracted {len(written)} files to {out / 'scenes'} ({src.license}; {src.record})")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--source", choices=sorted(SOURCES), default=FRUITNERF_REAL.name)
    p.add_argument("--out", default="data/demo_scenes", help="output dir (gitignored)")
    p.add_argument("--scene", help="keep only archive paths containing this substring")
    p.add_argument("--max-images", type=int, default=40, help="cap on images; 0 = no cap")
    p.add_argument("--dry-run", action="store_true", help="print the plan; download nothing")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
