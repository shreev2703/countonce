"""Per-added-photo latency of the A5 incremental engine -> results/incremental_latency.csv.

One row per added photo on a FruitNeRF tree (real backbone and detector, one device per run).
Only runs when the GPU is idle (so the number is not a contention artefact); the L4 rows are
appended by the same script on the Modal worker once credentials exist (docs/GATES.md).
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

FIELDS = ["device", "scene", "n_photos", "count", "detect_s", "recon_s", "associate_s", "total_s"]


def gpu_idle(max_util: int = 10, max_mem_mb: int = 1500) -> bool:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0 or not out.stdout.strip():
        return False
    util, mem = (float(x) for x in out.stdout.splitlines()[0].split(","))
    return util <= max_util and mem <= max_mem_mb


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene", type=Path, default=Path("data/fruitnerf/FruitNeRF_Dataset/tree_01"))
    ap.add_argument("--photos", type=int, default=12)
    ap.add_argument("--prompt", default="fruit")
    ap.add_argument("--device", default="rtx5070")
    ap.add_argument("--out", type=Path, default=Path("results/incremental_latency.csv"))
    ap.add_argument("--force", action="store_true", help="run even if the GPU looks busy")
    args = ap.parse_args(argv)

    if not args.force and not gpu_idle():
        print("GPU busy: incremental latency left pending", file=sys.stderr)
        return 3
    from countonce.config import Config
    from countonce.incremental import count_incremental, new_state
    from countonce.pipeline import build_detector, build_reconstructor

    imgs = sorted((args.scene / "images").glob("*.[jJ][pP][gG]"))
    if len(imgs) < args.photos:
        print(f"{args.scene} has only {len(imgs)} images", file=sys.stderr)
        return 2
    step = len(imgs) / args.photos
    picks = [imgs[int(i * step)] for i in range(args.photos)]
    config = Config(assoc="v4", detector="gdino", backbone="vggt")
    state = new_state(build_detector(config), build_reconstructor(config), args.prompt, config)
    rows = []
    for p in picks:
        state = count_incremental(state, p)
        h = state.history[-1]
        rows.append(
            {
                "device": args.device,
                "scene": args.scene.name,
                "n_photos": int(h["n_photos"]),
                "count": int(h["count"]),
                **{k: round(h[k], 3) for k in ("detect_s", "recon_s", "associate_s", "total_s")},
            }
        )
        print(rows[-1], flush=True)
    new = not args.out.exists()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
