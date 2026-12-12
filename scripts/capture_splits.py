#!/usr/bin/env python
"""Freeze own-capture splits and check the G-C readiness of ingested scenes (A13).

    python scripts/capture_splits.py freeze   # write configs/capture_splits.json, set gt.json split
    python scripts/capture_splits.py verify   # frozen manifest still matches every gt.json
    python scripts/capture_splits.py gate [--predictions results/own_capture/predictions.csv]

Splits are by physical scene (never two captures of one place in different splits), assigned by
a seeded hash within each domain so every domain reaches ``test``. ``freeze`` runs once, before
any tuning, and refuses to overwrite an existing manifest; ``verify`` fails if a scene moved.

``gate`` states the G-C measurement part: scene/domain/zero-target counts vs the thresholds,
and, if a predictions CSV (``scene_id,method,pred[,low,high]``) is given, per-method MAPE,
within-10% rate, false count on zero-target scenes and range coverage on the test split.
Owner-set error target (docs/INTERVIEWS.md) is passed as ``--error-target`` in percent.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

MIN_SCENES, MIN_DOMAINS, MIN_ZERO = 25, 4, 3
CYCLE = ("test", "train", "test", "val", "test")  # 60/20/20 within each domain
SEED = "countonce-own-capture-v1"
DEFAULT_MANIFEST = Path("configs/capture_splits.json")


class SplitError(ValueError):
    pass


def load_scenes(root: Path) -> dict[str, dict[str, Any]]:
    scenes = {}
    if root.is_dir():
        for d in sorted(p for p in root.iterdir() if (p / "gt.json").is_file()):
            scenes[d.name] = json.loads((d / "gt.json").read_text())
    return scenes


def _h(*parts: str) -> str:
    return hashlib.sha256("|".join((SEED, *parts)).encode()).hexdigest()


def assign_splits(scenes: dict[str, dict[str, Any]]) -> dict[str, str]:
    """scene id -> split. Groups scenes by ``physical_scene``; a group has one domain."""
    groups: dict[str, list[str]] = defaultdict(list)
    for sid, gt in scenes.items():
        groups[gt.get("physical_scene") or sid].append(sid)
    by_domain: dict[str, list[str]] = defaultdict(list)
    for phys, sids in groups.items():
        doms = {scenes[s].get("domain") for s in sids}
        if len(doms) != 1 or None in doms:
            raise SplitError(f"physical scene {phys!r} needs exactly one domain, got {doms}")
        by_domain[doms.pop()].append(phys)
    out: dict[str, str] = {}
    for dom, physs in by_domain.items():
        ordered = sorted(physs, key=lambda p: _h(dom, p))
        offset = int(_h(dom)[:8], 16) % len(CYCLE)
        for i, phys in enumerate(ordered):
            for sid in groups[phys]:
                out[sid] = CYCLE[(i + offset) % len(CYCLE)]
    return out


def freeze(scenes_root: Path, manifest: Path, apply: bool = True) -> dict[str, Any]:
    if manifest.exists():
        raise SplitError(f"{manifest} already exists: splits are frozen (verify instead)")
    scenes = load_scenes(scenes_root)
    if not scenes:
        raise SplitError(f"no ingested scenes under {scenes_root}")
    splits = assign_splits(scenes)
    doc = {
        "frozen": True,
        "seed": SEED,
        "rule": "by physical_scene, per-domain hash order, cycle " + "/".join(CYCLE),
        "note": "Frozen before any tuning. Do not edit; add scenes only as a new manifest version.",
        "splits": dict(sorted(splits.items())),
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(doc, indent=2) + "\n")
    if apply:
        for sid, sp in splits.items():
            p = scenes_root / sid / "gt.json"
            gt = json.loads(p.read_text())
            gt["split"] = sp
            p.write_text(json.dumps(gt, indent=2) + "\n")
    return doc


def verify(scenes_root: Path, manifest: Path) -> list[str]:
    if not manifest.is_file():
        return [f"{manifest} missing: run freeze first"]
    frozen = json.loads(manifest.read_text())["splits"]
    scenes = load_scenes(scenes_root)
    problems = []
    for sid, sp in frozen.items():
        if sid not in scenes:
            problems.append(f"{sid}: in manifest but not on disk")
        elif scenes[sid].get("split") != sp:
            problems.append(f"{sid}: gt.json split {scenes[sid].get('split')!r} != frozen {sp!r}")
    for sid in sorted(set(scenes) - set(frozen)):
        problems.append(f"{sid}: ingested after the freeze (not in manifest)")
    phys: dict[str, set[str]] = defaultdict(set)
    for sid, gt in scenes.items():
        phys[gt.get("physical_scene") or sid].add(gt.get("split", ""))
    for p, sps in phys.items():
        if len(sps) > 1:
            problems.append(f"physical scene {p!r} spans splits {sorted(sps)}")
    return problems


def readiness(scenes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    domains = {gt.get("domain") for gt in scenes.values() if gt.get("domain")}
    zero = sum(1 for gt in scenes.values() if gt.get("zero_target"))
    checks = {
        f">={MIN_SCENES} scenes": len(scenes) >= MIN_SCENES,
        f">={MIN_DOMAINS} domains": len(domains) >= MIN_DOMAINS,
        f">={MIN_ZERO} zero-target": zero >= MIN_ZERO,
    }
    return {
        "n_scenes": len(scenes),
        "n_domains": len(domains),
        "n_zero_target": zero,
        "checks": checks,
        "ready": all(checks.values()),
    }


def score(
    scenes: dict[str, dict[str, Any]],
    rows: list[dict[str, str]],
    split: str = "test",
    error_target_pct: float | None = None,
) -> dict[str, dict[str, Any]]:
    per: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        gt = scenes.get(r["scene_id"])
        if gt is None or gt.get("split", "test") != split:
            continue
        per[r["method"]].append({"gt": gt["count"], "zero": gt["count"] == 0, **r})
    out = {}
    for m, rs in sorted(per.items()):
        nz = [r for r in rs if not r["zero"]]
        ape = [abs(float(r["pred"]) - r["gt"]) / r["gt"] * 100 for r in nz]
        ranged = [
            r for r in rs if r.get("low") not in (None, "") and r.get("high") not in (None, "")
        ]
        cov = [float(r["low"]) <= r["gt"] <= float(r["high"]) for r in ranged]
        zr = [r for r in rs if r["zero"]]
        mape = sum(ape) / len(ape) if ape else None
        out[m] = {
            "n": len(rs),
            "mape_pct": mape,
            "within10_pct": 100 * sum(a <= 10 for a in ape) / len(ape) if ape else None,
            "zero_false_count_mean": sum(float(r["pred"]) for r in zr) / len(zr) if zr else None,
            "range_coverage": sum(cov) / len(cov) if cov else None,
            "meets_error_target": (
                None if error_target_pct is None or mape is None else mape <= error_target_pct
            ),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("cmd", choices=["freeze", "verify", "gate"])
    ap.add_argument("--scenes", type=Path, default=Path("data/scenes"))
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--predictions", type=Path)
    ap.add_argument("--error-target", type=float, help="owner's accepted MAPE in percent")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "freeze":
            doc = freeze(a.scenes, a.manifest)
            n = len(doc["splits"])
            print(f"froze {n} scenes -> {a.manifest}")
            return 0
        if a.cmd == "verify":
            probs = verify(a.scenes, a.manifest)
            print("\n".join(probs) if probs else "splits match the frozen manifest")
            return 1 if probs else 0
        scenes = load_scenes(a.scenes)
        rep = readiness(scenes)
        print(json.dumps(rep, indent=2))
        if a.predictions:
            with open(a.predictions, newline="") as fh:
                res = score(scenes, list(csv.DictReader(fh)), error_target_pct=a.error_target)
            print(json.dumps(res, indent=2))
        return 0 if rep["ready"] else 3
    except (SplitError, OSError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
