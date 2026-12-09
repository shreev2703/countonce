"""FruitNeRF loader (Zenodo 10.5281/zenodo.10869455, CC BY 4.0; Meyer, Gilson, Schmid, Stamminger).

Layout, verified 2026-12-09 from the zip central directories and the shipped ``Readme.md``
(HTTP range reads, nothing downloaded in full). Extract both archives under one root, e.g.
``data/fruitnerf/``:

    FruitNeRF_Dataset/Readme.md            "**Tree 01:**  179" lines = hand-counted GT
    FruitNeRF_Dataset/tree_NN/images/frame_XXXXX.JPG  (+ semantics_*/, transforms.json)
    FruitNeRF_Synthetic/NN_<fruit>_tree_1024x1024_#300/{images/*.png, fruits.obj, transforms.json}
    FruitNeRF_Synthetic/NN_<fruit>_tree_1024x1024_#300_SAM/  same scene, SAM masks (skipped)

Real GT = the Readme count. Synthetic GT = number of ``o`` objects in ``fruits.obj`` (one Blender
object per fruit). Poses (``transforms.json``) are ignored unless ``with_poses=True``.
Leakage guard: any scene whose path, Readme or transforms.json mentions Fuji (the Fuji-SfM
benchmark apple row the paper also evaluates on) is skipped and logged, never loaded.

    python -m bench.datasets.fruitnerf [data/fruitnerf]
"""

from __future__ import annotations

import json
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from bench.datasets.common import BenchScene, list_frame_files, subsample_frames

log = logging.getLogger(__name__)

_TREE_COUNT = re.compile(r"\*{0,2}Tree\s*0*(\d+)\s*:?\*{0,2}\s*:?\s*(\d+)", re.IGNORECASE)
_SYNTH_DIR = re.compile(r"^(\d+)_([a-z]+)_tree_.*$", re.IGNORECASE)
_MAX_DEPTH = 3

# Verified 2026-12-09 from Zenodo 10.5281/zenodo.10869455 (HTTP range reads of the zips):
# real = Readme.md "FruitCount" section; synthetic = number of ``o`` records in each scene's
# fruits.obj. Used only when those files are absent (slimmed local extracts). An optional
# ``<root>/gt_counts.json`` ({"real": {"1": 179}, "synthetic": {"apple": 283}}) overrides it.
BUILTIN_GT: dict[str, dict[str, int]] = {
    "real": {"1": 179, "2": 113, "3": 291},
    "synthetic": {
        "apple": 283,
        "pear": 250,
        "plum": 781,
        "lemon": 326,
        "peach": 152,
        "mango": 1150,
    },
}


@dataclass(frozen=True)
class Skipped:
    scene: str
    reason: str  # "fuji_sfm_derived" | "sam_duplicate" | "no_gt" | "no_images"


def _mentions_fuji(*texts: str) -> bool:
    return any("fuji" in t.lower() for t in texts)


def _read_head(path: Path, n: int = 200_000) -> str:
    try:
        with open(path, "rb") as f:
            return f.read(n).decode("utf-8", errors="ignore")
    except OSError:
        return ""


def _readme_counts(readme: Path) -> dict[int, int]:
    return {int(t): int(c) for t, c in _TREE_COUNT.findall(readme.read_text(errors="ignore"))}


def count_obj_objects(obj: Path) -> int:
    """Number of ``o`` (object) records in a Wavefront OBJ, streamed line by line."""
    n = 0
    with open(obj, "rb") as f:
        for line in f:
            if line.startswith(b"o "):
                n += 1
    return n


def _fallback_gt(root: Path) -> dict[str, dict[str, int]]:
    table = {k: dict(v) for k, v in BUILTIN_GT.items()}
    f = root / "gt_counts.json"
    if f.is_file():
        for k, v in json.loads(f.read_text()).items():
            table.setdefault(k, {}).update({str(a): int(b) for a, b in v.items()})
    return table


def _poses(scene_dir: Path) -> list[list[list[float]]]:
    tf = scene_dir / "transforms.json"
    if not tf.is_file():
        return []
    return [fr["transform_matrix"] for fr in json.loads(tf.read_text()).get("frames", [])]


def _scene_dirs(root: Path) -> list[Path]:
    """Directories holding an ``images/`` folder, at most ``_MAX_DEPTH`` levels under root."""
    out: list[Path] = []
    stack = [(root, 0)]
    while stack:
        d, depth = stack.pop()
        if (d / "images").is_dir():
            out.append(d)
            continue
        if depth < _MAX_DEPTH:
            stack += [(c, depth + 1) for c in sorted(d.iterdir()) if c.is_dir()]
    return sorted(out)


def discover_fruitnerf(
    root: str | Path, *, with_poses: bool = False
) -> tuple[list[BenchScene], list[Skipped]]:
    """All usable scenes under ``root`` plus the scenes skipped (each logged)."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} not found; extract the FruitNeRF zips there first")
    scenes: list[BenchScene] = []
    skipped: list[Skipped] = []
    gt_table = _fallback_gt(root)

    def skip(name: str, reason: str) -> None:
        log.warning("fruitnerf: skipped %s (%s)", name, reason)
        skipped.append(Skipped(name, reason))

    for d in _scene_dirs(root):
        rel = str(d.relative_to(root))
        readme = d.parent / "Readme.md"
        readme_txt = _read_head(readme) if readme.is_file() else ""
        if _mentions_fuji(rel, readme_txt, _read_head(d / "transforms.json", 4096)):
            skip(rel, "fuji_sfm_derived")
            continue
        frames = list_frame_files(d / "images")
        if not frames:
            skip(rel, "no_images")
            continue
        extra: dict[str, object] = {"dataset": "fruitnerf"}
        m = _SYNTH_DIR.match(d.name.split("#")[0])
        if m:
            if d.name.endswith("_SAM"):
                skip(rel, "sam_duplicate")
                continue
            fruit = m.group(2).lower()
            if (d / "fruits.obj").is_file():
                count = count_obj_objects(d / "fruits.obj")
                extra["gt_source"] = "fruits.obj object count"
            elif fruit in gt_table["synthetic"]:
                count = gt_table["synthetic"][fruit]
                extra["gt_source"] = "gt table (fruits.obj object count, Zenodo 10869455)"
            else:
                skip(rel, "no_gt")
                continue
            sid, tier = f"fruitnerf_synth_{fruit}", "synthetic"
        else:
            tm = re.fullmatch(r"tree_0*(\d+)", d.name)
            counts = _readme_counts(readme) if readme.is_file() else {}
            tn = int(tm.group(1)) if tm else None
            if tn is not None and tn in counts:
                extra["gt_source"] = "Readme.md FruitCount (manual)"
            elif tn is not None and str(tn) in gt_table["real"]:
                counts = {tn: gt_table["real"][str(tn)]}
                extra["gt_source"] = "gt table (Readme.md FruitCount, Zenodo 10869455)"
            else:
                skip(rel, "no_gt")
                continue
            fruit, count = "apple", counts[tn]
            sid, tier = f"fruitnerf_real_tree_{tn:02d}", "real"
        extra["fruit"] = fruit
        if with_poses:
            extra["poses"] = _poses(d)
        scenes.append(
            BenchScene(
                scene_id=sid,
                frames=frames,
                count=count,
                prompt=fruit,
                split="test",
                tier=tier,
                extra=extra,
            )
        )
    scenes.sort(key=lambda s: (s.tier != "real", s.scene_id))
    return scenes, skipped


def load_fruitnerf(
    root: str | Path,
    *,
    max_frames: int | None = None,
    stride: int | None = None,
    with_poses: bool = False,
    validate: bool = True,
    quarantine_path: str | Path | None = None,
) -> list[BenchScene]:
    """Load the real + synthetic FruitNeRF scenes (poses ignored unless ``with_poses``)."""
    scenes, _ = discover_fruitnerf(root, with_poses=with_poses)
    if validate:
        from bench.datasets.validate import filter_scenes

        scenes, _ = filter_scenes("fruitnerf", scenes, quarantine_path)
    for s in scenes:
        s.frames = subsample_frames(s.frames, max_frames, stride)
    return scenes


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = Path(args[0] if args else "data/fruitnerf")
    if not root.is_dir():
        print(f"[!] {root} not found (still downloading / not extracted)")
        return 2
    scenes, skipped = discover_fruitnerf(root)
    from bench.datasets.validate import filter_scenes

    clean, q = filter_scenes("fruitnerf", scenes)
    print(f"{'scene':34} {'tier':10} {'fruit':7} {'GT':>5} {'frames':>6}")
    for s in scenes:
        flag = "  QUARANTINED" if s.scene_id in q.quarantined else ""
        print(f"{s.scene_id:34} {s.tier:10} {s.prompt:7} {s.count:5d} {len(s.frames):6d}{flag}")
    for k in skipped:
        print(f"skipped: {k.scene} ({k.reason})")
    print(f"{len(clean)}/{len(scenes)} scenes clean, {len(skipped)} skipped")
    return 0 if scenes and len(clean) == len(scenes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
