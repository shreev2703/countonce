"""Ghost-filter sweep on the TRAINING-split Fuji trees (Tree09-11, ``val``). Never loads test trees.

Grid: hallucination {downweight, drop} x min_expected {1,2,3} x max_views {1,2}, for v2 and sync,
plus an ``off`` reference row. Detections come from the frozen R3 config
(``configs/fuji_core_tiled.yaml``: detector, tiling, score threshold), recon from the cache.
Objective: MAE over the training windows (k=5 and 10); signed bias reported, and at k=10 on its
own. Windows that fail the benchmark's alignment gate are kept as ``failed`` rows and left out of
the MAE. Writes ``results/ghost_sweep_fuji_train.csv`` (one row per assoc, setting, window), then
freezes the lowest-MAE setting per assoc into the R3 config file.

    PYTHONPATH=. .venv/bin/python scripts/sweep_ghost_fuji.py
    PYTHONPATH=. .venv/bin/python scripts/sweep_ghost_fuji.py --freeze-only   # from the CSV

Freeze rule (fixed before the sweep): lowest MAE over the ok training windows; ties go to the
smaller absolute signed bias, then to ``downweight`` (it never changes the count), then to the
smaller ``min_expected`` and ``max_views``.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

KS = (5, 10)
MODES = ("downweight", "drop")
MIN_EXPECTED = (1, 2, 3)
MAX_VIEWS = (1, 2)
ASSOCS = ("v2", "sync")
SYNC_CONFIG = Path("configs/fuji_core_sync.yaml")  # sync's own frozen merge_k
FROZEN = Path("configs/fuji_core_tiled.yaml")
OUT = Path("results/ghost_sweep_fuji_train.csv")
R4_MARKER = "# --- R4 ghost filter"
FIELDS = ("assoc", "hallucination", "min_expected", "max_views", "tree", "side", "k", "status",
          "pred", "gt", "abs_err", "signed_err", "error")  # fmt: skip
DETECTOR_KEYS = ("detector", "detector_options", "tile_size", "tile_overlap", "tile_merge")


def settings() -> list[tuple[str, int, int]]:
    return [("off", 2, 1), *itertools.product(MODES, MIN_EXPECTED, MAX_VIEWS)]


def _key(r: dict[str, Any]) -> tuple[str, str, int, int]:
    return (r["assoc"], r["hallucination"], int(r["min_expected"]), int(r["max_views"]))


def summarize(rows: Sequence[dict[str, Any]], k: int | None = None) -> dict[tuple, dict[str, Any]]:
    """Per (assoc, mode, min_expected, max_views): MAE, signed bias and window counts."""
    out: dict[tuple, dict[str, Any]] = {}
    for r in rows:
        if k is not None and int(r["k"]) != k:
            continue
        s = out.setdefault(_key(r), {"abs": [], "signed": [], "failed": 0})
        if r["status"] != "ok":
            s["failed"] += 1
            continue
        s["abs"].append(float(r["abs_err"]))
        s["signed"].append(float(r["signed_err"]))
    return {
        key: {
            "mae": float(np.mean(s["abs"])) if s["abs"] else float("nan"),
            "bias": float(np.mean(s["signed"])) if s["signed"] else float("nan"),
            "n": len(s["abs"]),
            "failed": s["failed"],
        }
        for key, s in out.items()
    }


def choose(rows: Sequence[dict[str, Any]], assoc: str) -> tuple[tuple, dict[str, Any]]:
    """Frozen (assoc, mode, min_expected, max_views) for ``assoc`` under the module's rule."""
    summ = {k: v for k, v in summarize(rows).items()
            if k[0] == assoc and k[1] != "off" and math.isfinite(v["mae"])}  # fmt: skip
    if not summ:
        raise ValueError(f"no finished {assoc} rows to choose from")
    best = min(
        summ,
        key=lambda k: (summ[k]["mae"], abs(summ[k]["bias"]), k[1] != "downweight", k[2], k[3]),
    )
    return best, summ[best]


def freeze(rows: Sequence[dict[str, Any]], path: Path = FROZEN, source: Path = OUT) -> dict:
    """Append the chosen ghost settings to the frozen R3 config (replacing an older R4 block)."""
    import yaml

    text = path.read_text()
    if R4_MARKER in text:
        text = text[: text.index(R4_MARKER)]
    chosen = {a: choose(rows, a) for a in ASSOCS if any(r["assoc"] == a for r in rows)}
    k10 = summarize(rows, k=10)
    lines = [f"{R4_MARKER} (scripts/sweep_ghost_fuji.py, training windows only, {source})"]
    block: dict[str, Any] = {}
    for assoc, (key, s) in chosen.items():
        b10 = k10.get(key, {}).get("bias", float("nan"))
        lines.append(
            f"# {assoc}: {key[1]} min_expected={key[2]} max_views={key[3]}: MAE {s['mae']:.2f} "
            f"over {s['n']} windows ({s['failed']} failed), signed bias {s['bias']:+.2f}, "
            f"k=10 bias {b10:+.2f}"
        )
        vals = {"hallucination": key[1], "hallucination_min_expected": key[2],
                "hallucination_max_views": key[3]}  # fmt: skip
        if assoc == "v2":
            block.update(vals)
        else:
            block[assoc] = vals  # per-assoc override, applied when running that assoc
    path.write_text(
        text.rstrip("\n") + "\n" + "\n".join(lines) + "\n"
        + yaml.safe_dump(block, sort_keys=False)
    )  # fmt: skip
    return block


def load_frozen_detector(path: Path) -> dict[str, Any]:
    import yaml

    if not path.exists():
        raise SystemExit(f"{path} is missing: run the R3 sweep and freeze first")
    cfg = yaml.safe_load(path.read_text()) or {}
    return cfg


def sweep(sides: Sequence[str], frozen_path: Path, out: Path) -> list[dict[str, Any]]:
    import yaml

    from bench import detector_pr as dp
    from bench import fuji_core as fc
    from bench.datasets.fuji_sfm import load_fuji_sfm
    from countonce.pipeline import build_detector, build_reconstructor, run
    from countonce.recon.chunked import ChunkAlignmentError
    from scripts.run_fuji_core import PROMPT, WORK, _window, base_config, load_recon

    frozen = load_frozen_detector(frozen_path)
    det_kw = {k: frozen[k] for k in DETECTOR_KEYS if k in frozen}
    score = float(frozen["score_threshold"])
    merge_k = {"v2": float(frozen["merge_k"]),
               "sync": float(yaml.safe_load(SYNC_CONFIG.read_text())["merge_k"])}  # fmt: skip
    scene = load_fuji_sfm("data/fuji_sfm", validate=False)
    trees = scene.trees["training"]
    assert set(trees) == {"Tree09", "Tree10", "Tree11"}, trees
    imgs = fc.prepare_images(scene, WORK / "img")
    ov = {s: json.loads((WORK / f"overview_{s}.json").read_text()) for s in sides}
    dp.check_sides(scene, ov, sides)
    det = build_detector(base_config(**det_kw))
    rec = build_reconstructor(base_config())
    box = fc.roi_box(scene.gt_xyz)
    wins = []
    for tree, side, k in itertools.product(trees, sides, KS):
        _, _, paths, gt_ext = _window(scene, imgs, ov, side, tree, k)
        cfg = base_config(assoc="v1", score_threshold=score, **det_kw)
        res = run(paths, PROMPT, cfg, detector=det, reconstructor=rec, export=False)
        recon = load_recon(cfg, res.recon_cache_key or "")
        try:
            sim, err = fc.align_window(gt_ext, recon.extrinsics), ""
        except (fc.AlignmentError, ChunkAlignmentError) as e:
            sim, err = None, f"{type(e).__name__}: {e}"
        wins.append((tree, side, k, paths, recon, gt_ext, sim, err))
        print("window", tree, side, k, err or "ok", flush=True)
    rows: list[dict[str, Any]] = []
    for assoc in ASSOCS:
        for mode, mn, mv in settings():
            for tree, side, k, paths, recon, gt_ext, sim, err in wins:
                base = {"assoc": assoc, "hallucination": mode, "min_expected": mn,
                        "max_views": mv, "tree": tree, "side": side, "k": k}  # fmt: skip
                if sim is None:
                    rows.append({**base, "status": "failed", "pred": "", "gt": "",
                                 "abs_err": "", "signed_err": "", "error": err})  # fmt: skip
                    continue
                cfg = base_config(assoc=assoc, score_threshold=score, merge_k=merge_k[assoc],
                                  hallucination=mode, hallucination_min_expected=mn,
                                  hallucination_max_views=mv, **det_kw)  # fmt: skip
                res = run(paths, PROMPT, cfg, detector=det, reconstructor=rec, export=False)
                try:
                    e = fc.evaluate_window(res, recon, sim, scene.gt_ids, scene.gt_xyz, box, gt_ext)
                except (fc.AlignmentError, ChunkAlignmentError) as ex:
                    why = f"{type(ex).__name__}: {ex}"
                    rows.append({**base, "status": "failed", "pred": "", "gt": "", "abs_err": "",
                                 "signed_err": "", "error": why})  # fmt: skip
                    continue
                rows.append({**base, "status": "ok", "pred": e["pred"], "gt": e["gt"],
                             "abs_err": abs(e["pred"] - e["gt"]),
                             "signed_err": e["pred"] - e["gt"], "error": ""})  # fmt: skip
            print(assoc, mode, mn, mv, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".csv.partial")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out)  # the CSV appears only when the sweep is complete
    return rows


def report(rows: Sequence[dict[str, Any]]) -> None:
    allk, k10 = summarize(rows), summarize(rows, k=10)
    print("assoc mode min_expected max_views | MAE bias n failed | k=10 MAE bias")
    for key in sorted(allk):
        a, b = allk[key], k10.get(key, {"mae": float("nan"), "bias": float("nan")})
        print(*key, "|", f"{a['mae']:.2f} {a['bias']:+.2f} {a['n']} {a['failed']}", "|",
              f"{b['mae']:.2f} {b['bias']:+.2f}")  # fmt: skip


def _read(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--sides", nargs="+", default=["east", "west"], choices=["east", "west"])
    ap.add_argument("--config", type=Path, default=FROZEN, help="frozen R3 config (read + freeze)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--no-freeze", action="store_true")
    ap.add_argument("--freeze-only", action="store_true", help="freeze from an existing --out CSV")
    a = ap.parse_args(argv)
    rows = _read(a.out) if a.freeze_only else sweep(a.sides, a.config, a.out)
    report(rows)
    if not a.no_freeze:
        print("froze", a.config, freeze(rows, a.config, a.out))


if __name__ == "__main__":
    main()
