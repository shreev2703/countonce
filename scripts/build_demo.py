"""Build the static demo assets under ``web/public/demo/`` (PLAN §0.2, M13).

    PYTHONPATH=. .venv/bin/python scripts/build_demo.py            # tiny scene, CPU, no weights
    PYTHONPATH=. .venv/bin/python scripts/build_demo.py --check    # CI: versions + hashes + schemas
    PYTHONPATH=. .venv/bin/python scripts/build_demo.py --real     # GroundingDINO + VGGT (GPU)

The tiny scene is a synthetic test scene and is labelled as such. Own captures (P4) are added
through ``--scene ID=DIR:PROMPT`` once they exist.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from countonce.export.demo import DemoVersionError, build_scene, check_demo

ROOT = Path(__file__).resolve().parents[1]
FRUITNERF_SOURCE = {
    "dataset": "FruitNeRF",
    "authors": "Lukas Meyer, Andreas Gilson, Ute Schmid, Marc Stamminger",
    "url": "https://meyerls.github.io/fruit_nerf",
    "record": "https://doi.org/10.5281/zenodo.10869455",
    "license": "CC BY 4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "changes": "Subset of photos, downscaled to 1600 px wide, annotated with CountOnce detections.",
}
FRUITNERF_CONFIG = {"dedup_threshold": 0, "score_threshold": 0.35, "nms_iou": 0.7}
TINY = ROOT / "examples" / "tiny_scene"
TINY_LABEL = "synthetic test scene"


# 0-based photo indices that show the ground fiducial marker, not the tree (checked by eye on
# the exported thumbs: trees 1 and 3 open on the marker, tree 2 does not). Flagged in
# comparison.json as `marker_photos`; see contracts/README.md.
FRUITNERF_MARKER_PHOTOS: dict[int, tuple[int, ...]] = {1: (0,), 3: (0,)}


def _stage_photos(src: Path, dst: Path, n: int, width: int = 1600) -> None:
    """Evenly spaced ``n`` photos from ``src``, downscaled, so VGGT and the overlays stay light."""
    from PIL import Image

    files = sorted(p for p in src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    step = max(1, len(files) // n)
    for i, f in enumerate(files[::step][:n]):
        with Image.open(f) as im:
            im = im.convert("RGB")
            im.resize((width, round(im.height * width / im.width))).save(
                dst / f"photo_{i:02d}.jpg", quality=88
            )


def _build_fruitnerf_real(a: argparse.Namespace) -> None:
    """Real hand-counted FruitNeRF trees (Readme.md FruitCount) through GroundingDINO + VGGT."""
    import tempfile

    from bench.datasets.fruitnerf import discover_fruitnerf

    scenes, _ = discover_fruitnerf(a.fruitnerf_real.parent)
    real = {s.scene_id: s for s in scenes if s.tier == "real"}
    for n in a.trees:
        sc = real[f"fruitnerf_real_tree_{n:02d}"]
        with tempfile.TemporaryDirectory() as tmp:
            _stage_photos(Path(sc.frames[0]).parent, Path(tmp), a.views)
            build_scene(
                Path(tmp), a.out, scene_id=f"fruitnerf-tree-{n:02d}", prompt=sc.prompt,
                label=f"FruitNeRF real apple tree {n}", gt_count=sc.count,
                detector="gdino", backbone="vggt", source=FRUITNERF_SOURCE, keep_overlays=False,
                repo_root=ROOT,
                extra_config=FRUITNERF_CONFIG,
            )  # fmt: skip


def _comparison_only(a: argparse.Namespace) -> None:
    """Backfill comparison.json on built FruitNeRF trees from the same 12 staged photos."""
    import tempfile

    from bench.datasets.fruitnerf import discover_fruitnerf
    from countonce.export.demo import add_comparison

    scenes, _ = discover_fruitnerf(a.fruitnerf_real.parent)
    real = {s.scene_id: s for s in scenes if s.tier == "real"}
    for n in a.trees:
        sc = real[f"fruitnerf_real_tree_{n:02d}"]
        with tempfile.TemporaryDirectory() as tmp:
            _stage_photos(Path(sc.frames[0]).parent, Path(tmp), a.views)
            path = add_comparison(
                a.out / f"fruitnerf-tree-{n:02d}", Path(tmp), FRUITNERF_CONFIG,
                marker_photos=FRUITNERF_MARKER_PHOTOS.get(n, ()),
            )  # fmt: skip
        print(f"wrote {path}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "web" / "public" / "demo")
    ap.add_argument("--check", action="store_true", help="validate built assets and versions only")
    ap.add_argument(
        "--real", action="store_true", help="GroundingDINO + VGGT instead of CPU stand-ins"
    )
    ap.add_argument("--scene", action="append", default=[], metavar="ID=DIR:PROMPT",
                    help="extra scene (own captures); label 'own capture'")  # fmt: skip
    ap.add_argument("--fruitnerf-real", type=Path, metavar="DIR",
                    help="FruitNeRF_Dataset dir: build real trees (GPU, CC BY 4.0)")  # fmt: skip
    ap.add_argument("--trees", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--views", type=int, default=12, help="photos per real tree")
    ap.add_argument("--comparison-only", action="store_true",
                    help="with --fruitnerf-real: add comparison.json only")  # fmt: skip
    ap.add_argument("--skip-tiny", action="store_true")
    a = ap.parse_args(argv)

    if a.check:
        try:
            scenes = check_demo(a.out, ROOT)
        except DemoVersionError as e:
            print(f"demo check FAILED: {e}", file=sys.stderr)
            return 1
        print(f"demo check ok: {', '.join(scenes)}")
        return 0

    if a.fruitnerf_real and a.comparison_only:
        _comparison_only(a)
        check_demo(a.out, ROOT)
        return 0
    if a.fruitnerf_real:
        _build_fruitnerf_real(a)
        if a.skip_tiny:
            check_demo(a.out, ROOT)
            return 0
    gt = json.loads((TINY / "scene.json").read_text())["gt_count"]
    # the five views are deliberately different: keep all of them (default dedup would keep one)
    kw: dict[str, Any] = {"extra_config": {"dedup_threshold": 0}}
    if a.real:
        kw = {
            "detector": "gdino",
            "backbone": "vggt",
            "extra_config": {"dedup_threshold": 0, "score_threshold": 0.5, "nms_iou": 0.7},
        }
    build_scene(TINY, a.out, scene_id="tiny", prompt="red sphere", label=TINY_LABEL,
                gt_count=gt, repo_root=ROOT, **kw)  # fmt: skip
    for spec in a.scene:
        sid, rest = spec.split("=", 1)
        d, prompt = rest.rsplit(":", 1)
        build_scene(Path(d), a.out, scene_id=sid, prompt=prompt, label="own capture",
                    detector="gdino", backbone="vggt", repo_root=ROOT)  # fmt: skip
    print(f"built demo assets in {a.out}")
    check_demo(a.out, ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
