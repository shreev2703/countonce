"""SparseCount-Synth: procedural multi-view counting scenes for the 7 showcase domains (A10).

`build_scene(cell, seed)` draws a scene (target instances, distractors, occluders, lighting) from a
private `numpy.random.Generator`; `render_scene` renders k views on an arc with the CPU ray-caster
(`synth.render_cpu`) and returns exact instance masks, depth and cameras. The grid, pilot subset and
frozen train/val/test split live in `configs/sparsecount/` (see `docs/SPARSECOUNT_DATASHEET.md`).

    python -m synth.sparsecount manifest            # rewrite configs/sparsecount/manifest.csv
    python -m synth.sparsecount render --subset pilot --out data/sparsecount_pilot
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from countonce.run_marker import running_marker
from synth.render_cpu import Camera, Instance, Lighting, Prim, render_view
from synth.validate import RenderedScene

GENERATOR_VERSION = "1.0"
RENDERER = "numpy_raycast"
ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "sparsecount" / "grid.yaml"
MANIFEST_PATH = ROOT / "configs" / "sparsecount" / "manifest.csv"
MANIFEST_COLUMNS = (
    "scene_id", "seed", "split", "domain", "density", "occlusion", "lighting", "distractors",
    "pilot",
)  # fmt: skip

DOMAINS = (
    "retail_shelf", "warehouse_boxes", "nursery_pots", "fruit_tree", "chairs_room", "bike_rack",
    "small_parts",
)  # fmt: skip
PROMPTS = {
    "retail_shelf": "cereal box",
    "warehouse_boxes": "carton",
    "nursery_pots": "potted plant",
    "fruit_tree": "apple",
    "chairs_room": "chair",
    "bike_rack": "bicycle",
    "small_parts": "screw",
}
# target base colour per domain; distractors use `_DISTRACTOR_COLORS`
_TARGET_COLORS = {
    "retail_shelf": (0.85, 0.25, 0.20),
    "warehouse_boxes": (0.72, 0.55, 0.33),
    "nursery_pots": (0.76, 0.38, 0.22),
    "fruit_tree": (0.80, 0.12, 0.12),
    "chairs_room": (0.30, 0.45, 0.75),
    "bike_rack": (0.15, 0.60, 0.35),
    "small_parts": (0.70, 0.70, 0.74),
}
_DISTRACTOR_COLORS = ((0.25, 0.70, 0.80), (0.90, 0.85, 0.20), (0.55, 0.30, 0.70))
_OCCLUDER_COLOR = (0.20, 0.42, 0.18)
_SIZE = {  # characteristic half-size of one target (metres)
    "retail_shelf": 0.05, "warehouse_boxes": 0.20, "nursery_pots": 0.12, "fruit_tree": 0.045,
    "chairs_room": 0.25, "bike_rack": 0.45, "small_parts": 0.012,
}  # fmt: skip


@dataclass(frozen=True)
class Cell:
    domain: str
    density: str
    occlusion: str
    lighting: str = "normal"
    distractors: bool = False


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with open(path) as f:
        cfg: dict[str, Any] = yaml.safe_load(f)
    return cfg


def _rgb(rng: np.random.Generator, base: tuple[float, float, float], jitter: float = 0.06) -> Any:
    return tuple(float(x) for x in np.clip(np.array(base) + rng.normal(0, jitter, 3), 0.03, 0.97))


def _make_target(domain: str, c: np.ndarray, s: float, yaw: float) -> list[Prim]:
    x, y, z = (float(v) for v in c)
    if domain == "retail_shelf":  # cereal box
        return [Prim("box", (x, y, z + 1.0 * s), (0.7 * s, 0.35 * s, 1.0 * s), yaw)]
    if domain == "warehouse_boxes":
        return [Prim("box", (x, y, z + s), (s, s * 0.85, s), yaw)]
    if domain == "nursery_pots":  # pot + foliage
        return [
            Prim("box", (x, y, z + 0.8 * s), (0.7 * s, 0.7 * s, 0.8 * s), yaw),
            Prim("ellipsoid", (x, y, z + 2.0 * s), (1.0 * s, 1.0 * s, 0.9 * s), yaw),
        ]
    if domain == "fruit_tree":
        return [Prim("ellipsoid", (x, y, z), (s, s, s * 0.9), yaw)]
    if domain == "chairs_room":
        legs = [
            Prim(
                "box",
                (x + sx * 0.8 * s, y + sy * 0.8 * s, z + 0.4 * s),
                (0.1 * s,) * 2 + (0.4 * s,),
                yaw,
            )  # noqa: E501
            for sx, sy in product((-1, 1), repeat=2)
        ]
        # rotate leg offsets with yaw
        c_, s_ = np.cos(yaw), np.sin(yaw)
        legs = [
            Prim("box", (x + c_ * (p.center[0] - x) - s_ * (p.center[1] - y),
                         y + s_ * (p.center[0] - x) + c_ * (p.center[1] - y), p.center[2]),
                 p.half, yaw)
            for p in legs
        ]  # fmt: skip
        seat = Prim("box", (x, y, z + 0.9 * s), (s, s, 0.1 * s), yaw)
        back = Prim(
            "box",
            (x - c_ * 0.9 * s, y - s_ * 0.9 * s, z + 1.7 * s),
            (0.1 * s, s, 0.8 * s),
            yaw,
        )
        return [seat, back, *legs]
    if domain == "bike_rack":  # two wheels + frame, long axis along yaw
        c_, s_ = np.cos(yaw), np.sin(yaw)

        def at(dx: float, dz: float) -> tuple[float, float, float]:
            return (x + c_ * dx, y + s_ * dx, z + dz)

        return [
            Prim("ellipsoid", at(-0.65 * s, 0.7 * s), (0.7 * s, 0.05 * s, 0.7 * s), yaw),
            Prim("ellipsoid", at(0.65 * s, 0.7 * s), (0.7 * s, 0.05 * s, 0.7 * s), yaw),
            Prim("box", at(0.0, 1.1 * s), (0.7 * s, 0.05 * s, 0.1 * s), yaw),
        ]
    return [Prim("ellipsoid", (x, y, z + 0.3 * s), (1.6 * s, 0.4 * s, 0.4 * s), yaw)]  # screw


@dataclass
class SceneSpec:
    scene_id: str
    seed: int
    cell: Cell
    prompt: str
    instances: list[Instance]
    lighting: Lighting
    extent: float
    n_targets: int

    @property
    def target_ids(self) -> list[int]:
        return [i.id for i in self.instances if i.kind == "target"]


def _slots(
    rng: np.random.Generator, domain: str, n_slots: int, pitch: float
) -> tuple[np.ndarray, float]:
    """Jittered slot centres (non-overlapping by construction) and the half-extent of the layout."""
    if domain == "fruit_tree":  # 3D canopy cells
        m = int(np.ceil(n_slots ** (1 / 3))) + 1
        g = np.array(list(product(range(m), range(m), range(m))), float)
        g = (g - (m - 1) / 2) * pitch
        g[:, 2] = g[:, 2] + (m - 1) / 2 * pitch + 0.6
        keep = np.linalg.norm(g[:, :2], axis=1) <= (m / 2) * pitch
        g = g[keep]
        ext = (m / 2) * pitch
    else:
        m = int(np.ceil(np.sqrt(n_slots)))
        g = np.array(list(product(range(m), range(m))), float)
        g = (g - (m - 1) / 2) * pitch
        g = np.column_stack([g, np.zeros(len(g))])
        if domain == "retail_shelf":  # a few shelf levels stacked, rows along x
            levels = max(1, m // 4)
            g[:, 2] = (np.arange(len(g)) % levels) * 0.0
            g[:, 1] = g[:, 1] * 0.55
        ext = (m / 2) * pitch
    return g, ext


def build_scene(cell: Cell, seed: int, cfg: dict[str, Any] | None = None) -> SceneSpec:
    cfg = cfg or load_config()
    rng = np.random.default_rng(seed)
    n = int(cfg["density"][cell.density])
    size = _SIZE[cell.domain]
    pitch = size * 2.0 * float(cfg["packing"][cell.density])
    n_dis = int(round(cfg["distractor_fraction"] * n)) if cell.distractors else 0
    slots, ext = _slots(rng, cell.domain, n + n_dis + max(2, n // 6), pitch)
    pick = rng.permutation(len(slots))[: n + n_dis]
    if len(pick) < n + n_dis:  # pragma: no cover - slot count always covers the request
        raise ValueError("not enough layout slots")
    base = _TARGET_COLORS[cell.domain]
    insts: list[Instance] = []
    for k, si in enumerate(pick):
        is_t = k < n
        s = size * float(rng.uniform(0.9, 1.1))
        yaw = float(rng.uniform(0, 2 * np.pi)) if cell.domain != "retail_shelf" else 0.0
        c = slots[si] + np.array([*rng.uniform(-0.1, 0.1, 2) * pitch, 0.0])
        if is_t:
            color = _rgb(rng, base)
        else:
            color = _rgb(rng, _DISTRACTOR_COLORS[int(rng.integers(0, 3))])
        prims = _make_target(cell.domain, c, s, yaw)
        insts.append(
            Instance(
                id=k + 1,
                kind="target" if is_t else "distractor",
                prims=prims,
                color=color,
                center=(float(c[0]), float(c[1]), float(c[2] + s)),
                radius=float(2.6 * s),
            )
        )
    occ = cfg["occlusion"][cell.occlusion]
    ids = len(insts)
    for _ in range(int(occ["count"])):
        ang = rng.uniform(0, 2 * np.pi)
        rad = ext * float(rng.uniform(0.3, 0.9))
        sz = ext * float(occ["size"]) * float(rng.uniform(0.7, 1.2))
        zc = (slots[:, 2].mean() if cell.domain == "fruit_tree" else size) + 0.5 * sz
        ids += 1
        pc = (rad * np.cos(ang), rad * np.sin(ang), float(zc))
        insts.append(
            Instance(
                id=ids,
                kind="occluder",
                prims=[Prim("box", pc, (sz, 0.05 * sz, 0.6 * sz), float(ang + np.pi / 2))],
                color=_rgb(rng, _OCCLUDER_COLOR, 0.03),
                center=pc,
                radius=float(1.2 * sz),
            )
        )
    lt = cfg["lighting"][cell.lighting]
    light = Lighting(
        sun_azimuth_deg=float(rng.uniform(0, 360)),
        sun_elevation_deg=float(lt["elevation"]),
        sun_intensity=float(lt["sun"]),
        ambient=float(lt["ambient"]),
    )
    sid = build_scene_id(cell, seed)
    return SceneSpec(sid, seed, cell, PROMPTS[cell.domain], insts, light, float(ext), n)


def make_cameras(spec: SceneSpec, cfg: dict[str, Any], rng_seed: int | None = None) -> list[Camera]:
    """k cameras on an azimuth arc (start angle from the seed), looking at the scene centre."""
    rng = np.random.default_rng(spec.seed + 7919 if rng_seed is None else rng_seed)
    k = int(cfg["views"])
    span = np.radians(float(cfg["arc_deg"]))
    a0 = float(rng.uniform(0, 2 * np.pi))
    fov = float(cfg["fov_deg"])
    dist = spec.extent * 1.15 / np.tan(np.radians(fov) / 2) + spec.extent
    el = np.radians(float(cfg["elevation_deg"][spec.cell.domain]))
    z0 = 0.6 if spec.cell.domain == "fruit_tree" else 0.15 * spec.extent
    cams = []
    for a in a0 + np.linspace(0, span, k):
        c = np.array(
            [dist * np.cos(a) * np.cos(el), dist * np.sin(a) * np.cos(el), z0 + dist * np.sin(el)]
        )
        cams.append(Camera(c, np.array([0.0, 0.0, z0]), fov))
    return cams


def render_scene(spec: SceneSpec, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Render all views; returns arrays + metadata (npz-ready, see `write_scene`)."""
    cfg = cfg or load_config()
    h = w = int(cfg["resolution"])
    cams = make_cameras(spec, cfg)
    outs = [render_view(spec.instances, c, spec.lighting, h, w) for c in cams]
    no_occ = [i for i in spec.instances if i.kind != "occluder"]
    free = [render_view(no_occ, c, spec.lighting, h, w, shadows=False).ids for c in cams]
    tid = np.array(spec.target_ids)
    ids = np.stack([o.ids for o in outs])
    free_ids = np.stack(free)
    vis_t = int(np.isin(ids, tid).sum())
    free_t = int(np.isin(free_ids, tid).sum())
    per_view_seen = [
        sorted(int(i) for i in np.unique(o.ids) if i in set(tid.tolist())) for o in outs
    ]
    return {
        "images": np.stack([o.image for o in outs]),
        "depth": np.stack([o.depth for o in outs]),
        "ids": ids,
        "K": np.stack([c.K(h, w) for c in cams]),
        "R": np.stack([c.R for c in cams]),
        "t": np.stack([c.t for c in cams]),
        "camera_centers": np.stack([c.center for c in cams]),
        "metadata": {
            "scene_id": spec.scene_id,
            "recipe_version": GENERATOR_VERSION,
            "seed": spec.seed,
            "renderer": RENDERER,
            "prompt": spec.prompt,
            "n_objects": spec.n_targets,
            "n_views": len(cams),
            "target_ids": spec.target_ids,
            "object_positions": [i.center for i in spec.instances if i.kind == "target"],
            "resolution": (h, w),
            "domain": spec.cell.domain,
            "density": spec.cell.density,
            "occlusion": spec.cell.occlusion,
            "lighting": spec.cell.lighting,
            "distractors": spec.cell.distractors,
            "n_distractors": sum(i.kind == "distractor" for i in spec.instances),
            "n_occluders": sum(i.kind == "occluder" for i in spec.instances),
            "occlusion_measured": float(1.0 - vis_t / max(free_t, 1)),
            "target_pixel_fraction": float(vis_t / ids.size),
            "visible_targets_per_view": [len(s) for s in per_view_seen],
            "instance_kinds": {str(i.id): i.kind for i in spec.instances},
            "instance_radius": {str(i.id): i.radius for i in spec.instances},
            "instance_centers": {str(i.id): list(i.center) for i in spec.instances},
        },
    }


def to_rendered_scene(r: dict[str, Any]) -> RenderedScene:
    fwd = np.stack([r["R"][v][2] for v in range(r["R"].shape[0])])
    return RenderedScene(
        metadata={k: r["metadata"][k] for k in (
            "scene_id", "recipe_version", "seed", "renderer", "prompt", "n_objects", "n_views",
            "target_ids", "object_positions", "resolution")},
        images=r["images"],
        depth=r["depth"],
        instance_masks=r["ids"].astype(np.int64),
        camera_centers=r["camera_centers"],
        camera_forward=fwd,
    )  # fmt: skip


def write_scene(r: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    sid = r["metadata"]["scene_id"]
    tmp = out_dir / f"{sid}.npz.partial"
    with open(tmp, "wb") as f:
        np.savez_compressed(
            f,
            images=r["images"],
            depth=r["depth"],
            ids=r["ids"],
            K=r["K"].astype(np.float32),
            R=r["R"].astype(np.float32),
            t=r["t"].astype(np.float32),
            metadata=np.array(json.dumps(r["metadata"])),
        )
    final = out_dir / f"{sid}.npz"
    tmp.replace(final)
    return final


# ---- grid, manifest, splits -------------------------------------------------------------------


def split_of(seed: int, cfg: dict[str, Any]) -> str:
    """Frozen by scene seed alone: sha256 bucket in [0,100) against the configured cut points."""
    h = int(hashlib.sha256(f"{cfg['split_salt']}:{seed}".encode()).hexdigest(), 16) % 100
    tr, va = int(cfg["split_percent"]["train"]), int(cfg["split_percent"]["val"])
    return "train" if h < tr else "val" if h < tr + va else "test"


def grid_cells(cfg: dict[str, Any], *, pilot: bool = False) -> list[Cell]:
    lights = cfg["pilot"]["lighting"] if pilot else list(cfg["lighting"])
    return [
        Cell(d, dn, oc, lt, bool(ds))
        for d, dn, oc, lt, ds in product(
            DOMAINS, cfg["density"], cfg["occlusion"], lights, cfg["distractor_levels"]
        )
    ]


def build_manifest(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    cfg = cfg or load_config()
    pilot_reps = int(cfg["pilot"]["scenes_per_cell"])
    rows: list[dict[str, Any]] = []
    seed = int(cfg["seed_base"])
    for cell in grid_cells(cfg):
        is_pilot_cell = cell.lighting in cfg["pilot"]["lighting"]
        for rep in range(int(cfg["scenes_per_cell"])):
            rows.append(
                {
                    "scene_id": build_scene_id(cell, seed),
                    "seed": seed,
                    "split": split_of(seed, cfg),
                    "domain": cell.domain,
                    "density": cell.density,
                    "occlusion": cell.occlusion,
                    "lighting": cell.lighting,
                    "distractors": int(cell.distractors),
                    "pilot": int(is_pilot_cell and rep < pilot_reps),
                }
            )
            seed += 1
    return rows


def build_scene_id(cell: Cell, seed: int) -> str:
    parts = (cell.domain, cell.density, cell.occlusion, cell.lighting, int(cell.distractors), seed)
    return "_".join(str(x) for x in parts)


def write_manifest(
    path: Path = MANIFEST_PATH, cfg: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    rows = build_manifest(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def read_manifest(path: Path = MANIFEST_PATH) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def cell_of(row: dict[str, Any]) -> Cell:
    return Cell(
        row["domain"],
        row["density"],
        row["occlusion"],
        row["lighting"],
        bool(int(row["distractors"])),
    )


def render_manifest(
    out_dir: Path,
    *,
    subset: str = "pilot",
    cfg: dict[str, Any] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Render manifest rows (resumable: existing .npz are skipped). Returns per-scene stats."""
    from synth.validate import validate_scene

    cfg = cfg or load_config()
    rows = [r for r in read_manifest() if subset == "all" or r["pilot"] == "1"]
    if limit:
        rows = rows[:limit]
    stats = []
    for row in rows:
        spec = build_scene(cell_of(row), int(row["seed"]), cfg)
        target = out_dir / f"{spec.scene_id}.npz"
        r = render_scene(spec, cfg)
        if not target.exists():
            write_scene(r, out_dir)
        m = r["metadata"]
        stats.append(
            {
                "scene_id": spec.scene_id,
                "split": row["split"],
                "domain": m["domain"],
                "density": m["density"],
                "occlusion": m["occlusion"],
                "lighting": m["lighting"],
                "distractors": int(m["distractors"]),
                "n_targets": m["n_objects"],
                "n_distractors": m["n_distractors"],
                "n_occluders": m["n_occluders"],
                "occlusion_measured": round(m["occlusion_measured"], 4),
                "target_pixel_fraction": round(m["target_pixel_fraction"], 4),
                "mean_visible_targets_per_view": round(
                    float(np.mean(m["visible_targets_per_view"])), 2
                ),
                "quarantine": "|".join(validate_scene(to_rendered_scene(r))),
            }
        )
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="synth.sparsecount")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("manifest")
    rp = sub.add_parser("render")
    rp.add_argument("--subset", choices=("pilot", "all"), default="pilot")
    rp.add_argument("--out", type=Path, required=True)
    rp.add_argument("--stats", type=Path, default=None)
    rp.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "manifest":
        rows = write_manifest()
        print(f"wrote {len(rows)} scenes to {MANIFEST_PATH}")
        return 0
    with running_marker(a.out):
        stats = render_manifest(a.out, subset=a.subset, limit=a.limit)
    if a.stats and stats:
        with open(a.stats, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(stats[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(stats)
    bad = [s for s in stats if s["quarantine"]]
    print(f"rendered {len(stats)} scenes, quarantined {len(bad)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
