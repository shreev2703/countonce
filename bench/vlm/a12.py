"""A12: free-tier VLM baseline on SparseCount test + FruitNeRF real.

    python -m bench.vlm.a12 [--model gemini-2.5-flash] [--k 10] [--limit N]

One call per scene with the same k evenly spaced photos every method sees, the fixed
``count_unique.v1`` prompt, no retries on content. Free tier only: refuses to run without
``GEMINI_API_KEY`` and paces calls below the free requests-per-minute limit (a 429 is waited out
and, if the daily quota is gone, the scene is recorded ``quota_exhausted``, never billed).
Output ``results/a12_vlm/predictions.csv`` is resumable (finished scenes are skipped).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from bench.sparsecount import loaders
from bench.vlm.client import build_client
from bench.vlm.parse import _IMAGE_REF, parse_answer
from bench.vlm.prompts import load_prompt, render
from countonce.ingest.frames import sample_frames

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "a12_vlm" / "predictions.csv"
COLUMNS = [
    "scene_id", "domain", "gt", "prompt_object", "model", "date", "k_requested", "k_used",
    "status", "pred", "refusal", "range_low", "range_high", "parse_method", "input_tokens",
    "output_tokens", "reply_excerpt",
]  # fmt: skip
FRUITNERF_DIR = ROOT / "data" / "fruitnerf" / "FruitNeRF_Dataset"
RANGE = re.compile(r"(\d+)\s*(?:-|–|—|to|and)\s*(\d+)")
MIN_INTERVAL_S = 7.0  # free tier is ~10 requests/min


def synth_photos(scene_id: str, k: int, tmp: Path) -> tuple[list[Path], str]:
    from PIL import Image

    d = np.load(ROOT / "data" / "sparsecount_full" / f"{scene_id}.npz")
    obj = json.loads(str(d["metadata"]))["prompt"]
    paths = []
    for i, im in enumerate(d["images"]):
        p = tmp / f"{scene_id}_{i:02d}.png"
        Image.fromarray(im).save(p)
        paths.append(p)
    return sample_frames(paths, k, None), obj


def fruit_photos(scene_id: str, k: int) -> tuple[list[Path], str]:
    n = int(scene_id.rsplit("_", 1)[1])
    imgs = sorted((FRUITNERF_DIR / f"tree_{n:02d}" / "images").glob("*"))
    return sample_frames([p for p in imgs if p.suffix.lower() in {".png", ".jpg", ".jpeg"}],
                         k, None), "fruits"  # fmt: skip


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(newline="") as f:
        return {
            r["scene_id"]
            for r in csv.DictReader(f)
            if r["status"] not in {"quota_exhausted", "error"}
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.vlm.a12")
    ap.add_argument("--model", default="gemini-2.5-flash")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    if not os.environ.get("GEMINI_API_KEY"):
        print("GEMINI_API_KEY not set")
        return 2
    scenes = [s for s in loaders.load_synth() if s.split == "test"]
    scenes += [s for s in loaders.load_fruitnerf() if s.domain == "fruitnerf:real"]
    if a.limit:
        scenes = scenes[: a.limit]
    template, _ = load_prompt("count", 1)
    client = build_client("google", a.model)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    skip = done_ids(OUT)
    new = not OUT.exists()
    last = 0.0
    with OUT.open("a", newline="") as fh, tempfile.TemporaryDirectory() as td:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        for s in scenes:
            if s.scene_id in skip:
                continue
            if s.domain.startswith("synth:"):
                photos, obj = synth_photos(s.scene_id, a.k, Path(td))
            else:
                photos, obj = fruit_photos(s.scene_id, a.k)
            prompt = render(template, obj)
            row = {
                "scene_id": s.scene_id, "domain": s.domain, "gt": s.gt, "prompt_object": obj,
                "model": a.model, "date": datetime.now(UTC).date().isoformat(),
                "k_requested": a.k, "k_used": len(photos),
            }  # fmt: skip
            text, tin, tout, status = "", 0, 0, "ok"
            for attempt in range(4):
                time.sleep(max(0.0, MIN_INTERVAL_S - (time.monotonic() - last)))
                last = time.monotonic()
                try:
                    r = client.complete(prompt, photos, 2048)
                    text, tin, tout = r.text, r.input_tokens, r.output_tokens
                    break
                except Exception as e:  # noqa: BLE001 - provider errors vary
                    msg = str(e)
                    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                        if "PerDay" in msg or attempt == 3:
                            status = "quota_exhausted"
                            break
                        time.sleep(30 * (attempt + 1))
                        continue
                    if ("503" in msg or "UNAVAILABLE" in msg) and attempt < 3:
                        time.sleep(20 * (attempt + 1))
                        continue
                    status = "error"
                    text = msg[:200]
                    break
            p = parse_answer(text) if status == "ok" else None
            rng = RANGE.search(_IMAGE_REF.sub(" ", text)[-300:]) if status == "ok" else None
            if p and p.refusal:
                status = "refused"
            elif p and p.value is None:
                status = "unparsed"
            row.update(
                status=status,
                pred="" if not p or p.value is None else p.value,
                refusal=int(bool(p and p.refusal)),
                range_low=rng.group(1) if rng else "", range_high=rng.group(2) if rng else "",
                parse_method=p.method if p else "", input_tokens=tin, output_tokens=tout,
                reply_excerpt=json.dumps(text[:200])[1:-1],
            )  # fmt: skip
            w.writerow(row)
            fh.flush()
            print(s.scene_id, status, row["pred"], "gt", s.gt)
            if status == "quota_exhausted":
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
