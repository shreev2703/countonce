"""Scene registries for SparseCount: Synth (frozen manifest), FruitNeRF, own captures.

A registry is a list of :class:`SceneGT` (id, domain, split, true count). Only counts are needed
to score a submission, so none of these loaders touch images and none need ``data/``.
"""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from bench.datasets.fruitnerf import BUILTIN_GT

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
SYNTH_MANIFEST = ROOT / "configs" / "sparsecount" / "manifest.csv"
SYNTH_GT = ROOT / "configs" / "sparsecount" / "gt_counts.csv"
OWN_DIR = ROOT / "data" / "scenes"
SPLITS = ("train", "val", "test")
REGISTRY_COLUMNS = ("scene_id", "domain", "split", "gt")


@dataclass(frozen=True)
class SceneGT:
    scene_id: str
    domain: str
    split: str
    gt: float


def load_synth(manifest: Path = SYNTH_MANIFEST, gt_counts: Path = SYNTH_GT) -> list[SceneGT]:
    """SparseCount-Synth: split and domain from the frozen manifest, count from gt_counts.csv."""
    with open(gt_counts, newline="") as fh:
        counts = {r["scene_id"]: float(r["n_targets"]) for r in csv.DictReader(fh)}
    out = []
    with open(manifest, newline="") as fh:
        for r in csv.DictReader(fh):
            sid = r["scene_id"]
            if sid not in counts:
                raise ValueError(f"{gt_counts}: no count for manifest scene {sid}")
            out.append(SceneGT(sid, f"synth:{r['domain']}", r["split"], counts[sid]))
    return out


def load_fruitnerf() -> list[SceneGT]:
    """FruitNeRF real (3 hand-counted trees) and synthetic (6 fruit trees); all ``test``.

    Ids match the Pivot A sweeps (``fruitnerf_real_tree_01``, ``fruitnerf_synth_apple``). The
    Fuji-SfM benchmark apple row is never included (the loader skips anything Fuji-derived).
    """
    out = [
        SceneGT(f"fruitnerf_real_tree_{int(n):02d}", "fruitnerf:real", "test", float(c))
        for n, c in sorted(BUILTIN_GT["real"].items(), key=lambda kv: int(kv[0]))
    ]
    out += [
        SceneGT(f"fruitnerf_synth_{fruit}", "fruitnerf:synthetic", "test", float(c))
        for fruit, c in sorted(BUILTIN_GT["synthetic"].items())
    ]
    return out


def load_own(root: Path = OWN_DIR) -> list[SceneGT]:
    """Own captures: ``<root>/<scene>/gt.json`` (A13: ``count``, optional ``domain``, ``split``).

    Returns ``[]`` (with a log line) when the directory is absent or holds no readable scene, so
    evaluation works before the capture day. Scenes without an explicit split are ``test``.
    """
    if not root.is_dir():
        log.info("own-capture dir %s absent; skipping", root)
        return []
    out = []
    for d in sorted(p for p in root.iterdir() if (p / "gt.json").is_file()):
        try:
            doc = json.loads((d / "gt.json").read_text())
            count = float(doc["count"])
        except (ValueError, KeyError, TypeError) as e:
            log.warning("skipping %s: unreadable gt.json (%s)", d.name, e)
            continue
        split = doc.get("split", "test")
        out.append(SceneGT(d.name, f"own:{doc.get('domain', 'unknown')}", split, count))
    return out


def load_registry_csv(path: Path) -> list[SceneGT]:
    """An explicit registry file with columns ``scene_id,domain,split,gt`` (used by fixtures)."""
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        missing = set(REGISTRY_COLUMNS) - set(rd.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        return [SceneGT(r["scene_id"], r["domain"], r["split"], float(r["gt"])) for r in rd]


def load_registry(path: Path | None = None) -> list[SceneGT]:
    """All scenes (Synth + FruitNeRF + own if present), or the explicit CSV ``path``."""
    scenes = load_registry_csv(path) if path else [*load_synth(), *load_fruitnerf(), *load_own()]
    ids = [s.scene_id for s in scenes]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate scene ids in registry")
    return scenes
