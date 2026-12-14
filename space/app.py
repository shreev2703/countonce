"""CountOnce Hugging Face Space: replay the committed demo scenes (no GPU, no model weights).

The Space shows the same precomputed runs as the website's 3D workbench (``web/public/demo/``): the
real FruitNeRF apple trees and the synthetic tiny scene. For each scene it draws every detection on
the photos, or the objects after cross-photo merging, next to the hand count and the per-photo
baselines from the same run. Nothing is recomputed and no photo is uploaded anywhere.

Scene data is read from ``space/scenes/<id>/`` (filled by ``python space/build_scenes.py`` before an
upload to the Hub) or, in a repository checkout, straight from ``web/public/demo/<id>/``.

``count_handler`` is the live path for a self-hosted GPU Space (photos + prompt -> count). It is
not wired into the replay UI. Gradio, Pillow and ``countonce`` are imported lazily, so this module
imports and its handlers can be tested without them.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SCENE_ROOTS = (HERE / "scenes", HERE.parent / "web" / "public" / "demo")
REPO_URL = "https://github.com/shreev2703/countonce"
SITE_URL = os.environ.get("COUNTONCE_PUBLIC_URL", "").rstrip("/")
MODES = ("Counted once", "Every photo's detections")
MERGED = (52, 211, 153)  # emerald: object seen in 2+ photos and merged
SINGLE = (226, 232, 240)  # light slate: object seen in one photo only
RAW = (142, 174, 255)  # optic blue: a detection before merging


# --------------------------------------------------------------------------- scene loading


def scenes_root(roots: tuple[Path, ...] = SCENE_ROOTS) -> Path | None:
    """First root that holds at least one scene (``<root>/<id>/manifest.json``)."""
    for r in roots:
        if r.is_dir() and any(r.glob("*/manifest.json")):
            return r
    return None


def _read(d: Path, name: str) -> dict[str, Any]:
    p = d / name
    return json.loads(p.read_text()) if p.is_file() else {}


def list_scenes(root: Path | None = None) -> list[dict[str, Any]]:
    """Real scenes first, then synthetic ones; each with id, label, prompt, counts."""
    root = root or scenes_root()
    if root is None:
        return []
    out = []
    for m in sorted(root.glob("*/manifest.json")):
        man = json.loads(m.read_text())
        prov = _read(m.parent, "provenance.json")
        out.append(
            {
                "id": man["scene_id"],
                "label": man.get("label", man["scene_id"]),
                "prompt": man.get("prompt", ""),
                "count": man.get("count"),
                "gt_count": man.get("gt_count"),
                "synthetic": bool(prov.get("synthetic", False)),
            }
        )
    return sorted(out, key=lambda s: (s["synthetic"], s["id"]))


def load_scene(scene_id: str, root: Path | None = None) -> dict[str, Any]:
    root = root or scenes_root()
    if root is None or not (root / scene_id / "manifest.json").is_file():
        raise FileNotFoundError(f"scene {scene_id!r} not found; run space/build_scenes.py")
    d = root / scene_id
    return {
        "dir": d,
        "manifest": _read(d, "manifest.json"),
        "result": _read(d, "result.json"),
        "comparison": _read(d, "comparison.json"),
        "provenance": _read(d, "provenance.json"),
    }


# --------------------------------------------------------------------------- text and tables


def summary_markdown(scene: dict[str, Any]) -> str:
    man, res, prov = scene["manifest"], scene["result"], scene["provenance"]
    prompt = man.get("prompt", "object")
    count, gt = man.get("count"), man.get("gt_count")
    iv = res.get("interval") or {}
    insts = res.get("instances", [])
    kept = sum(len(i.get("members", [])) for i in insts)
    dropped = len(res.get("detections", [])) - kept
    multi = sum(1 for i in insts if i.get("n_views", 1) >= 2)
    n_photos = len(man.get("frames", []))
    assoc = (res.get("model_versions") or {}).get("associator", "?")
    lines = [f"### {man.get('label', man.get('scene_id'))}", ""]
    lines.append(
        f"**CountOnce: {count} {prompt}** · hand count: **{gt}**"
        + (f" · off by {count - gt:+d}" if isinstance(count, int) and isinstance(gt, int) else "")
    )
    lines.append(
        f"{kept} detections kept in {n_photos} photos"
        + (f" ({dropped} discarded)" if dropped > 0 else "")
        + f" became {count} objects; {multi} of them were seen in two or more photos and merged "
        f"(associator {assoc}). Settings-sensitivity range {iv.get('low')}-{iv.get('high')}: "
        "how much the count moves when thresholds change. It is not a confidence interval."
    )
    for w in res.get("warnings", []) or []:
        lines.append(f"- Warning: {w.get('message', w.get('code'))}")
    src = prov.get("source") or {}
    if src:
        lines.append("")
        lines.append(
            f"Photos: {src.get('authors')}, {src.get('dataset')} ({src.get('license')}, "
            f"{src.get('record')}). {src.get('changes', '')}"
        )
    elif prov.get("synthetic"):
        lines.append("")
        lines.append(
            "Synthetic test scene; this run uses stand-in detector and cameras, so it shows the "
            "merging logic, not model accuracy."
        )
    return "\n".join(lines)


def baseline_rows(scene: dict[str, Any]) -> list[list[Any]]:
    """[method, count, error vs hand count] for CountOnce and the per-photo baselines."""
    comp, man = scene["comparison"], scene["manifest"]
    gt = comp.get("hand_count", man.get("gt_count"))
    rows: list[list[Any]] = []

    def add(name: str, value: Any) -> None:
        err = f"{value - gt:+g}" if isinstance(value, (int, float)) and gt else ""
        rows.append([name, value, err])

    add("CountOnce", comp.get("countonce", man.get("count")))
    names = {
        "sum": "Sum of per-photo counts",
        "max": "Max per-photo count",
        "median": "Median per-photo count",
        "tracking": "Tracking (photos as a sequence)",
    }
    for key, value in (comp.get("methods") or {}).items():
        add(names.get(key, key), value)
    if gt is not None:
        rows.append(["Hand count (truth)", gt, ""])
    return rows


# --------------------------------------------------------------------------- photos


def _photo_files(scene: dict[str, Any]) -> list[Path]:
    d = scene["dir"]
    frames = scene["manifest"].get("frames", [])
    photos = [d / "photos" / f"{f}.webp" for f in frames]
    if photos and all(p.is_file() for p in photos):
        return photos
    return sorted((d / "overlays").glob("*.png"))  # tiny scene: CLI overlays, already annotated


def _object_of(result: dict[str, Any]) -> dict[str, tuple[int, int]]:
    """Detection id -> (object id, number of photos the object was seen in)."""
    out: dict[str, tuple[int, int]] = {}
    for inst in result.get("instances", []):
        for m in inst.get("members", []):
            out[m] = (int(inst["id"]), int(inst.get("n_views", 1)))
    return out


def annotated_photos(scene: dict[str, Any], mode: str = MODES[0]) -> list[tuple[Any, str]]:
    """(image, caption) pairs. ``Counted once`` labels merged objects with one ID in every photo."""
    from PIL import Image, ImageDraw, ImageFont

    files = _photo_files(scene)
    res = scene["result"]
    if not files:
        return []
    if files[0].parent.name == "overlays":
        return [(Image.open(f).convert("RGB"), f"{f.stem} (CLI overlay)") for f in files]
    cams = {c["view"]: c for c in res.get("cameras", [])}
    obj = _object_of(res)
    by_view: dict[int, list[dict[str, Any]]] = {}
    for det in res.get("detections", []):
        if det.get("uv") is not None:
            by_view.setdefault(int(det["view"]), []).append(det)
    marker = set(scene["comparison"].get("marker_photos") or [])
    out = []
    for view, f in enumerate(files):
        im = Image.open(f).convert("RGB")
        draw = ImageDraw.Draw(im)
        k = cams.get(view, {}).get("intrinsics")
        sx = im.width / (2 * k[0][2]) if k else 1.0
        sy = im.height / (2 * k[1][2]) if k else 1.0
        r = max(4, im.width // 110)
        try:  # Pillow >= 10.1 scales its built-in font
            font: Any = ImageFont.load_default(size=max(12, im.width // 64))
        except TypeError:
            font = ImageFont.load_default()
        merged_here = 0
        for det in by_view.get(view, []):
            x, y = det["uv"][0] * sx, det["uv"][1] * sy
            oid, n_views = obj.get(det["id"], (-1, 0))
            if mode == MODES[1]:
                draw.ellipse((x - r, y - r, x + r, y + r), outline=RAW, width=2)
                continue
            if n_views == 0:  # discarded before association (e.g. too few pixels)
                continue
            colour = MERGED if n_views >= 2 else SINGLE
            merged_here += n_views >= 2
            draw.ellipse((x - r, y - r, x + r, y + r), outline=colour, width=3)
            if n_views >= 2:
                draw.text(
                    (x + r + 2, y - r),
                    f"#{oid}",
                    fill=colour,
                    font=font,
                    stroke_width=2,
                    stroke_fill=(5, 7, 13),
                )
        n = len(by_view.get(view, []))
        cap = f"Photo {view + 1}: {n} detections"
        if mode == MODES[0]:
            cap += f", {merged_here} also seen in another photo (green, same # everywhere)"
        if view in marker:
            cap += " · calibration/marker photo"
        out.append((im, cap))
    return out


def replay(scene_id: str, mode: str = MODES[0]) -> tuple[str, list[tuple[Any, str]], list, str]:
    """Everything the UI shows for one scene: summary, photos, method table, raw result.json."""
    scene = load_scene(scene_id)
    raw = {k: v for k, v in scene["result"].items() if k not in ("detections", "match_evidence")}
    return (
        summary_markdown(scene),
        annotated_photos(scene, mode),
        baseline_rows(scene),
        json.dumps(raw, indent=2, default=str)[:20000],
    )


# --------------------------------------------------------------------------- live path (GPU)


def _paths(images: Any) -> list[Path]:
    """Normalise Gradio's gallery/file values (paths, objects with .name, (path, caption))."""
    out: list[Path] = []
    for item in images or []:
        if isinstance(item, (tuple, list)):
            item = item[0]
        out.append(Path(getattr(item, "name", item)))
    return out


def count_handler(
    images: Any,
    prompt: str,
    *,
    config: Any = None,
    detector: Any = None,
    reconstructor: Any = None,
    workdir: Path | str | None = None,
) -> tuple[str, list[str], str]:
    """Return (count text, overlay paths, result json); errors become text, not crashes."""
    from countonce import run
    from countonce.config import Config

    paths = _paths(images)
    if not paths:
        return "Upload at least one image.", [], "{}"
    if not prompt or not prompt.strip():
        return "Enter what to count, e.g. 'red apples'.", [], "{}"
    out_dir = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="countonce_space_"))
    cfg = config if config is not None else Config(out_dir=out_dir)
    if config is not None:
        cfg = cfg.model_copy(update={"out_dir": out_dir})
    try:
        result = run(
            paths, prompt.strip(), cfg, detector=detector, reconstructor=reconstructor, export=True
        )
    except Exception as exc:  # shown in the UI; the Space must not crash on bad input
        return f"Error: {exc}", [], json.dumps({"error": str(exc)})
    lo, hi = result.interval.low, result.interval.high
    text = f"{result.count} {prompt.strip()} (interval {lo}-{hi})"
    if result.zero_count:
        text = f"0 {prompt.strip()} found"
    overlays = sorted(str(p) for p in (out_dir / "overlays").glob("*") if p.is_file())
    return text, overlays, json.dumps(result.to_dict(), indent=2, default=str)


# --------------------------------------------------------------------------- UI


INTRO = """# CountOnce: count each object once, across photos

CountOnce puts every detection from a handful of photos into one reconstructed 3D scene, so an
object seen in several photos is counted once. **This Space replays precomputed runs; it runs no
model.** Pick a scene and switch between *every photo's detections* and *counted once*.

Research prototype: on real trees the error is still large, and on these three trees a simple
per-photo baseline is sometimes closer to the hand count. The method table below shows this.
"""


def footer() -> str:
    site = f"[Website]({SITE_URL})" if SITE_URL else "Website: coming soon"
    return (
        f"{site} · [Code and paper draft]({REPO_URL}) · FruitNeRF photos: Meyer, Gilson, Schmid, "
        "Stamminger, CC BY 4.0 (https://doi.org/10.5281/zenodo.10869455). Results are from "
        "committed run files in the repository (`web/public/demo/`)."
    )


def build_demo() -> Any:
    import gradio as gr

    scenes = list_scenes()
    choices = [
        (f"{s['label']} ({'synthetic' if s['synthetic'] else 'real'})", s["id"]) for s in scenes
    ]
    first = scenes[0]["id"] if scenes else None
    with gr.Blocks(title="CountOnce: replay") as demo:
        gr.Markdown(INTRO)
        if not scenes:
            gr.Markdown("No scenes found. Run `python space/build_scenes.py` first.")
            return demo
        with gr.Row():
            scene = gr.Dropdown(choices=choices, value=first, label="Scene")
            mode = gr.Radio(choices=list(MODES), value=MODES[0], label="Show")
        summary = gr.Markdown()
        gallery = gr.Gallery(label="Photos", columns=3, height="auto")
        table = gr.Dataframe(
            headers=["Method", "Count", "vs hand count"], label="Same photos, other methods"
        )
        with gr.Accordion("result.json (without per-detection rows)", open=False):
            raw = gr.Code(language="json")
        gr.Markdown(footer())
        gr.on(
            [demo.load, scene.change, mode.change],
            replay,
            [scene, mode],
            [summary, gallery, table, raw],
            api_name="replay",
        )
    return demo


if __name__ == "__main__":
    build_demo().launch()
