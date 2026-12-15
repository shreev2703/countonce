"""Q4 oracle check: CountOnce v4 and v6 given true boxes, with VGGT geometry.

    python -m bench.oracle render                    # CPU: Synth val at 20 views + true boxes
    python -m bench.oracle apple-boxes               # CPU: apple true boxes (rebuilt fruit centres)
    python -m bench.oracle run --part synth|apple    # GPU, resumable, --budget-min per call
    python -m bench.oracle report                    # CPU: summary, paired CIs, decision, figure

Protocol and decision rule: ``configs/oracle.yaml`` and docs/REPORT.md ("Pre-registration: Q4
oracle check"), both committed before the first run row. Nothing is tuned here.

* **SparseCount-Synth val (primary).** The 77 val scenes are re-rendered with 20 views on the
  same 120 degree arc (``synth.sparsecount.render_scene`` with ``views: 20``; the scene, lighting
  and arc end points are unchanged, the first and last views are byte-identical to the 6-view
  renders). True boxes come from the exact instance masks with the E4 rule
  (``bench.sparsecount_synth._gt_boxes``: every target id with >= 4 visible pixels, min/max of its
  pixels, x4 for the upscaled detector input; distractors and occluders are never boxed).
* **FruitNeRF synthetic apple (secondary).** The Zenodo extract has no instance masks, so true
  boxes come from the 287 fruit centres rebuilt by ``bench.k20_truth`` (known count 283),
  projected with the true cameras. A fruit is boxed in a view when the binary fruit mask is set
  near its projected centre and no nearer fruit's projected disc covers that centre; the box is the
  projected sphere. The other five synthetic trees have no trustworthy per-fruit truth (pear
  recovers 72 of 250) and are not run.

The oracle arms use ``detector: oracle`` (``countonce.detect.oracle``); every other setting equals
the real-detector arm it is compared with, so both see the same cached VGGT reconstruction.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from countonce.run_marker import running_marker

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "oracle.yaml"
RENDER = ROOT / "data" / "sparsecount_val20"
SCENES = ROOT / "data" / "sparsecount_scenes" / "val20"
FULL = ROOT / "data" / "sparsecount_full"
OUT = ROOT / "results" / "oracle"
CACHE = ROOT / "results" / "cache"
SYNTH_BOXES = OUT / "synth_oracle_boxes.json"
APPLE_BOXES = OUT / "apple_oracle_boxes.json"
SYNTH_CSV = OUT / "synth_runs.csv"
APPLE_CSV = OUT / "apple_runs.csv"
AUDIT = OUT / "oracle_boxes_audit.csv"
SCALE = 4


def spec() -> dict[str, Any]:
    doc: dict[str, Any] = yaml.safe_load(CONFIG.read_text())
    return doc


def _partial(p: Path) -> Path:
    return Path(str(p) + ".partial")


# --- inputs (CPU) --------------------------------------------------------------------------------


def _write_audit(dataset: str, rows: list[dict[str, Any]]) -> None:
    """Replace this dataset's rows in the audit CSV, keep the other dataset's."""
    keep: list[dict[str, Any]] = []
    if AUDIT.exists():
        with AUDIT.open(newline="") as fh:
            keep = [r for r in csv.DictReader(fh) if r["dataset"] != dataset]
    from countonce.io_atomic import atomic_write_csv

    fields = ["dataset", "scene_id", "view", "image", "n_true_boxes", "n_true_objects"]
    atomic_write_csv(AUDIT, keep + rows, fieldnames=fields)


def render() -> int:
    """Synth val at 20 views -> npz, scene dirs (images x4, gt.json) and the true-box file."""
    from PIL import Image

    from bench.sparsecount_synth import _gt_boxes, manifest
    from countonce.detect.oracle import pixel_key, write_boxes_file
    from synth.sparsecount import build_scene, cell_of, load_config, render_scene, write_scene

    s = spec()["synth"]
    cfg = load_config()
    c20 = {**cfg, "views": int(s["render_views"])}
    boxes: dict[str, list[list[float]]] = {}
    audit: list[dict[str, Any]] = []
    rows = manifest(s["split"])
    for i, r in enumerate(rows):
        sc = build_scene(cell_of(r), int(r["seed"]), cfg)
        npz = RENDER / f"{sc.scene_id}.npz"
        if not npz.exists():
            write_scene(render_scene(sc, c20), RENDER)
        z = np.load(npz, allow_pickle=True)
        old = np.load(FULL / f"{sc.scene_id}.npz", allow_pickle=True)
        if not (
            np.array_equal(z["images"][0], old["images"][0])
            and np.array_equal(z["images"][-1], old["images"][-1])
        ):
            raise SystemExit(f"{sc.scene_id}: 20-view arc end points differ from the 6-view render")
        meta = json.loads(str(z["metadata"]))
        t = meta["target_ids"]
        targets = {int(x) for x in (json.loads(t) if isinstance(t, str) else t)}
        d = SCENES / sc.scene_id
        (d / "images").mkdir(parents=True, exist_ok=True)
        size = int(z["images"].shape[1]) * SCALE
        centers = []
        for v in range(len(z["images"])):
            p = d / "images" / f"{v:05d}.png"
            if not p.exists():
                Image.fromarray(z["images"][v]).resize((size, size), Image.Resampling.BICUBIC).save(
                    p
                )
            gt = _gt_boxes(z["ids"][v], targets)
            boxes[pixel_key(p)] = [np.round(b, 3).tolist() for b in gt]
            audit.append(
                {
                    "dataset": "synth",
                    "scene_id": sc.scene_id,
                    "view": v,
                    "image": p.name,
                    "n_true_boxes": len(gt),
                    "n_true_objects": len(targets),
                }
            )
            centers.append((-z["R"][v].T @ z["t"][v]).astype(float).tolist())
        gt_doc = {
            "count": len(targets),
            "prompt": meta["prompt"],
            "domain": meta["domain"],
            "tier": "",
            "camera_centers": centers,
            "source": f"synth.sparsecount render, views={s['render_views']}",
        }
        (d / "gt.json").write_text(json.dumps(gt_doc, indent=1))
        print(f"render {i + 1}/{len(rows)} {sc.scene_id}", flush=True)
    write_boxes_file(SYNTH_BOXES, boxes)
    _write_audit("synth", audit)
    print(f"{len(rows)} scenes, {len(boxes)} frames, {sum(map(len, boxes.values()))} true boxes")
    return 0


def apple_true_boxes(
    fruits: np.ndarray, radius: float, ext: np.ndarray, k: np.ndarray, mask: np.ndarray
) -> tuple[list[list[float]], list[int]]:
    """Projected-sphere boxes of the fruits visible in one view, and their fruit indices.

    Visible = in front of the camera, centre inside the image, the binary fruit mask set within
    ``max(3, r/2)`` px of the projected centre (the ``bench.k20_diagnosis`` window), and no nearer
    fruit whose projected disc covers the centre."""
    h, w = mask.shape
    cam = fruits @ ext[:, :3].T + ext[:, 3]
    z = cam[:, 2]
    zs = np.maximum(z, 1e-6)
    u = cam[:, 0] * k[0, 0] / zs + k[0, 2]
    v = cam[:, 1] * k[1, 1] / zs + k[1, 2]
    rpx = radius * k[0, 0] / zs
    cand = np.flatnonzero((z > 0.1) & (u >= 0) & (u < w) & (v >= 0) & (v < h))
    boxes: list[list[float]] = []
    ids: list[int] = []
    for j in cand:
        win = int(max(3, 0.5 * rpx[j]))
        ui, vi = int(round(u[j])), int(round(v[j]))
        if not mask[max(vi - win, 0) : vi + win + 1, max(ui - win, 0) : ui + win + 1].any():
            continue  # behind foliage
        nearer = cand[z[cand] < z[j]]
        if np.any(np.hypot(u[nearer] - u[j], v[nearer] - v[j]) < rpx[nearer]):
            continue  # behind a nearer fruit
        b = [
            max(u[j] - rpx[j], 0.0),
            max(v[j] - rpx[j], 0.0),
            min(u[j] + rpx[j], float(w)),
            min(v[j] + rpx[j], float(h)),
        ]
        boxes.append([round(float(x), 2) for x in b])
        ids.append(int(j))
    return boxes, ids


def apple_boxes() -> int:
    from bench.k20_truth import GT_COUNT, load_true_scene
    from countonce.detect.oracle import pixel_key, write_boxes_file

    a = spec()["apple"]
    truth = np.load(ROOT / a["truth"])
    fruits = np.asarray(truth["xyz"])
    diam = float((6 * np.median(truth["blob_volume"]) / np.pi) ** (1 / 3))
    ts = load_true_scene("apple")
    boxes: dict[str, list[list[float]]] = {}
    audit: list[dict[str, Any]] = []
    seen: set[int] = set()
    for v, name in enumerate(ts.names):
        b, ids = apple_true_boxes(fruits, diam / 2, ts.ext[v], ts.K[v], ts.masks[v])
        boxes[pixel_key(ts.dir / "images" / name)] = b
        seen.update(ids)
        audit.append(
            {
                "dataset": "apple",
                "scene_id": a["scene"],
                "view": v,
                "image": name,
                "n_true_boxes": len(b),
                "n_true_objects": GT_COUNT["apple"],
            }
        )
    write_boxes_file(APPLE_BOXES, boxes)
    _write_audit("apple", audit)
    per = [r["n_true_boxes"] for r in audit]
    print(
        f"apple: {len(fruits)} rebuilt centres (known {GT_COUNT['apple']}), diameter {diam:.3f}; "
        f"boxes per view {min(per)}-{max(per)} (mean {np.mean(per):.1f}); "
        f"{len(seen)} fruit boxed in at least one of {len(per)} views"
    )
    return 0


# --- runs (GPU) ----------------------------------------------------------------------------------


class _OutOfTime(BaseException):
    """Raised between runs when the call's time budget is spent (not caught as a run error)."""


def _oracle_opts(boxes: Path) -> dict[str, Any]:
    return {
        "detector": "oracle",
        "detector_options": {"boxes_file": str(boxes.relative_to(ROOT))},
        "score_threshold": 0.0,
    }


def _v6_fixed() -> dict[str, Any]:
    fixed: dict[str, Any] = yaml.safe_load((ROOT / "configs/ablate_v6_full.yaml").read_text())[
        "fixed"
    ]
    return fixed


def _v6_cell(cell: str) -> dict[str, float]:
    g = yaml.safe_load((ROOT / "configs/ablate_v6_full.yaml").read_text())["grid"]
    row = next(c for c in g if c["name"] == cell)
    return {k: v for k, v in row.items() if k != "name"}


def synth_methods() -> list[dict[str, Any]]:
    s = spec()["synth"]
    frozen = yaml.safe_load((ROOT / s["frozen"]).read_text())
    v4set = {k: v for k, v in frozen["v4_settings"].items() if k != "source"}
    dedup = {"dedup_threshold": frozen["dedup_threshold"]}
    real = {"score_threshold": frozen["score_threshold"], **dedup}
    v4 = {
        "assoc": "v4",
        "backbone": "vggt",
        "appearance_model": "dinov2_vits14",
        "v4_reproj_thr": 0.5,
        "v4_merge_radius": 0.5,
        **v4set,
        "static_check": "warn",
    }
    v6 = {**_v6_fixed(), **_v6_cell(s["v6_cell"])}
    orc = {**_oracle_opts(SYNTH_BOXES), **dedup}
    m = [
        {"name": "co_v4_vggt_realdet", "kind": "countonce", "config": {**real, **v4}},
        {"name": "co_v4_vggt_oracle", "kind": "countonce", "config": {**orc, **v4}},
        {"name": "co_v6_vggt_oracle", "kind": "countonce", "config": {**orc, **v6}},
    ]
    for b in ("sum", "max", "median"):
        m.append({"name": f"{b}_oracle", "kind": "baseline", "baseline": b, "config": orc})
        m.append({"name": f"{b}_realdet", "kind": "baseline", "baseline": b, "config": real})
    names = [str(x["name"]) for x in m]
    if sorted(names) != sorted(s["arms"]):
        raise SystemExit(f"arms {names} do not match configs/oracle.yaml {s['arms']}")
    return m


def apple_methods() -> list[dict[str, Any]]:
    a = spec()["apple"]
    v4spec = yaml.safe_load((ROOT / a["v4_settings"]).read_text())
    v4 = {**v4spec["fixed"], **v4spec["folds"][a["scene"]]["settings"]}
    with (ROOT / "results/ablate_v6_full/loso_folds.csv").open(newline="") as fh:
        cell = next(r["chosen_cell"] for r in csv.DictReader(fh) if r["scene_id"] == a["scene"])
    v6 = {**_v6_fixed(), **_v6_cell(cell)}
    orc = _oracle_opts(APPLE_BOXES)
    m = [
        {"name": "co_v4_vggt_oracle", "kind": "countonce", "config": {**v4, **orc}},
        {"name": "co_v6_vggt_oracle", "kind": "countonce", "config": {**v6, **orc}},
    ]
    m += [
        {"name": f"{b}_oracle", "kind": "baseline", "baseline": b, "config": orc}
        for b in ("sum", "max", "median")
    ]
    if sorted(str(x["name"]) for x in m) != sorted(a["arms"]):
        raise SystemExit("apple arms do not match configs/oracle.yaml")
    return m


def bench_config(part: str, csv_path: Path) -> Any:
    from bench.sweep import BenchConfig

    p = spec()[part]
    base = {
        "csv": str(csv_path),
        "cache_dir": str(CACHE),
        "split": "val" if part == "synth" else "test",
        "views": p["views"],
        "random_samples": p["random_samples"],
        "even_sample": p["even_sample"],
        "seed": p["seed"],
        "order": ["ordered"],
        "spread": ["all"],
        "runs_dir": str(OUT / "runs"),
        "methods": synth_methods() if part == "synth" else apple_methods(),
    }
    if part == "synth":
        return BenchConfig.model_validate({**base, "scenes_dir": str(SCENES), "prompt": "object"})
    return BenchConfig.model_validate(
        {
            **base,
            "scenes_dir": "data/fruitnerf",
            "prompt": "fruit",
            "datasets": [{"name": "fruitnerf", "root": "data/fruitnerf", "enabled": True}],
        }
    )


def _scenes(part: str, cfg: Any) -> list[dict[str, Any]]:
    from bench.sweep import dataset_scenes, discover_scenes

    if part == "synth":
        return discover_scenes(SCENES)
    want = spec()["apple"]["scene"]
    return [s for s in dataset_scenes(cfg) if s["id"] == want]


class _Shared:
    """One detector per detector config and one reconstructor per backbone config, reused by every
    run of a call, so weights load once per call instead of once per run. Outputs are unchanged:
    the pipeline wraps the injected backends in the same detection and reconstruction caches."""

    def __init__(self) -> None:
        self.dets: dict[str, Any] = {}
        self.recs: dict[str, Any] = {}

    def detector(self, conf: Any) -> Any:
        from countonce.pipeline import build_detector

        key = json.dumps([conf.detector, conf.detector_options, conf.tile_size], sort_keys=True)
        if key not in self.dets:
            self.dets[key] = build_detector(conf)
        return self.dets[key]

    def reconstructor(self, conf: Any) -> Any:
        from countonce.pipeline import build_reconstructor

        key = json.dumps([conf.backbone, conf.backbone_options], sort_keys=True, default=str)
        if key not in self.recs:
            rec = build_reconstructor(conf)
            # The pipeline wraps it per run (with_oom_raising -> a shallow copy); loading first
            # makes every copy share these weights instead of loading its own.
            load = getattr(getattr(rec, "method", None), "load", None)
            if load is not None:
                load()
            self.recs[key] = rec
        return self.recs[key]


def _all_frames_output(partial: Path, job: Any) -> Any:
    """An earlier ok output of the same scene, method and k, from the runs CSV, or None.

    Only called when k equals the scene's frame count: every view sample is then the same frame
    set, so the run is done once and its output recorded for each sample."""
    from bench.runner import RunOutput, read_rows

    for r in read_rows(partial):
        if (r["status"], r["scene_id"], r["method"], r["n_views"]) == (
            "ok",
            job.scene_id,
            job.method,
            str(job.n_views),
        ):
            return RunOutput(
                pred=float(r["pred"]),
                gt=float(r["gt"]),
                low=float(r["low"]) if r["low"] else None,
                high=float(r["high"]) if r["high"] else None,
                runtime_s=0.0,
            )
    return None


def _point_counts_only() -> None:
    """Skip the count interval: this check reads only the point count.

    ``pipeline.run`` takes the count from the configured associator before the sensitivity sweep,
    and the sweep reuses that default cell without re-associating, so a one-cell grid leaves every
    count unchanged and only makes ``low``/``high`` equal the count. It removes 40-60 s per run."""
    import countonce.pipeline as pipeline

    setattr(pipeline, "k_grid", lambda base, *a, **kw: [base])  # noqa: B010
    setattr(pipeline, "threshold_grid", lambda base, *a, **kw: [base])  # noqa: B010


def run(
    part: str, budget_min: float, max_runs: int | None = None, only: list[str] | None = None
) -> int:
    """Resumable. Returns 0 when every run of ``part`` is ``ok`` (CSV renamed from .partial),
    3 when the time budget (or ``max_runs`` new runs) ran out first (call again), 1 on errored
    runs. The budget is checked between runs, so a call can overrun it by one run; ``max_runs``
    bounds a call whose single runs are long. ``only`` runs just those methods (job keys and the
    completeness check are unchanged: the CSV is final only when every method's runs are ok)."""
    from bench.runner import completed_keys
    from bench.sweep import build_jobs, make_executor, run_bench
    from countonce.ingest.frames import list_images

    final = SYNTH_CSV if part == "synth" else APPLE_CSV
    partial = _partial(final)
    if final.exists() and not partial.exists():
        print(f"{final} is complete")
        return 0
    deadline = time.monotonic() + 60 * budget_min
    _point_counts_only()
    cfg = bench_config(part, partial)
    scenes = _scenes(part, cfg)
    run_cfg = cfg
    if only:
        run_cfg = cfg.model_copy(update={"methods": [m for m in cfg.methods if m.name in only]})
    shared = _Shared()
    started = [0]
    totals = [0, 0, 0]
    OUT.mkdir(parents=True, exist_ok=True)
    with running_marker(OUT):
        for i, sc in enumerate(scenes):
            fn = make_executor(run_cfg, [sc], shared.detector, shared.reconstructor)
            n_images = len(list_images(sc["dir"]))

            def timed(job: Any, fn: Any = fn, n_images: int = n_images) -> Any:
                if time.monotonic() > deadline or (max_runs is not None and started[0] >= max_runs):
                    raise _OutOfTime
                if job.n_views >= n_images:
                    prev = _all_frames_output(partial, job)
                    if prev is not None:
                        return prev
                started[0] += 1
                return fn(job)

            try:
                res = run_bench(run_cfg, [sc], timed)
            except _OutOfTime:
                print(f"budget spent at scene {i + 1}/{len(scenes)} {sc['id']}", flush=True)
                break
            totals = [a + b for a, b in zip(totals, res, strict=True)]
            if res[0] or res[2]:
                print(
                    f"{part} {i + 1}/{len(scenes)} {sc['id']} ran/skipped/errored={res}", flush=True
                )
    jobs = build_jobs(cfg, scenes)
    done = completed_keys(partial)
    left = sum(j.key() not in done for j in jobs)
    print(f"{part}: {len(jobs) - left}/{len(jobs)} runs ok; this call ran/skipped/errored={totals}")
    if left == 0:
        os.replace(partial, final)
        print(f"complete -> {final}")
        return 0
    return 1 if totals[2] else 3


# --- report (CPU) --------------------------------------------------------------------------------


def _ok_rows(path: Path, scene: str | None = None) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["status"] == "ok"]
    return [r for r in rows if scene is None or r["scene_id"] == scene]


def apple_missing() -> list[str]:
    """``method k=.. sample`` of every apple job without an ok row (empty when complete)."""
    from bench.runner import completed_keys
    from bench.sweep import build_jobs

    src = APPLE_CSV if APPLE_CSV.exists() else _partial(APPLE_CSV)
    cfg = bench_config("apple", src)
    done = completed_keys(src)
    jobs = build_jobs(cfg, _scenes("apple", cfg))
    return [f"{j.method} k={j.n_views} {j.sample}" for j in jobs if j.key() not in done]


def collect(apple_partial: bool = False) -> list[dict[str, Any]]:
    """One row per run: dataset, scene, arm, k, sample, pred, gt (reused apple rows relabelled).

    ``apple_partial`` reads an unfinished apple CSV (its missing runs are listed in finding.json);
    the Synth CSV must always be complete."""
    if not SYNTH_CSV.exists() or _partial(SYNTH_CSV).exists():
        raise SystemExit(f"{SYNTH_CSV} is not complete; finish `run` first")
    apple_src = APPLE_CSV
    if not APPLE_CSV.exists() or _partial(APPLE_CSV).exists():
        if not apple_partial:
            raise SystemExit(f"{APPLE_CSV} is not complete; finish `run` or pass --apple-partial")
        apple_src = _partial(APPLE_CSV)
    a = spec()["apple"]
    out: list[dict[str, Any]] = []

    def add(ds: str, rows: list[dict[str, str]], rename: dict[str, str] | None = None) -> None:
        for r in rows:
            arm = rename.get(r["method"]) if rename is not None else r["method"]
            if arm is None:
                continue
            out.append(
                {
                    "dataset": ds,
                    "scene_id": r["scene_id"],
                    "arm": arm,
                    "k": int(r["n_views"]),
                    "sample": r["sample"],
                    "pred": float(r["pred"]),
                    "gt": float(r["gt"]),
                }
            )

    add("synth", _ok_rows(SYNTH_CSV))
    add("apple", _ok_rows(apple_src))
    rr = a["real_rows"]
    v4 = _ok_rows(ROOT / rr["co_v4_vggt_realdet"], a["scene"])
    add("apple", v4, {"co_v4_vggt": "co_v4_vggt_realdet"})
    v6 = [
        r
        for r in _ok_rows(ROOT / rr["co_v6_vggt_realdet"], a["scene"])
        if json.loads(r["config_json"])["options"].get("assoc") == "v6"
    ]
    add("apple", v6, {"co_v4_vggt": "co_v6_vggt_realdet"})
    add(
        "apple",
        _ok_rows(ROOT / rr["baselines_realdet"], a["scene"]),
        {b: f"{b}_realdet" for b in ("sum", "max", "median")},
    )
    return out


def scene_ape(rows: list[dict[str, Any]]) -> dict[tuple[str, str, int], dict[str, float]]:
    """(dataset, arm, k) -> {scene: mean over view samples of |pred - gt| / gt, in points}."""
    acc: defaultdict[tuple[str, str, int], defaultdict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in rows:
        acc[(r["dataset"], r["arm"], r["k"])][r["scene_id"]].append(
            100 * abs(r["pred"] - r["gt"]) / r["gt"]
        )
    return {key: {s: float(np.mean(v)) for s, v in d.items()} for key, d in acc.items()}


def boot_ci(x: np.ndarray, n: int, seed: int, level: float) -> tuple[float, float]:
    """Percentile CI of the mean, resampling scenes (rows of ``x``) with replacement."""
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(axis=1)
    lo, hi = np.quantile(m, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def report(apple_partial: bool = False) -> int:
    from countonce.io_atomic import atomic_write_csv

    sp = spec()
    bs = sp["bootstrap"]
    rows = collect(apple_partial)
    missing = apple_missing()
    ape = scene_ape(rows)
    signed: defaultdict[tuple[str, str, int], list[float]] = defaultdict(list)
    for r in rows:
        signed[(r["dataset"], r["arm"], r["k"])].append(r["pred"] - r["gt"])

    summary = []
    for (ds, arm, k), d in sorted(ape.items()):
        x = np.array(list(d.values()))
        lo, hi = boot_ci(x, bs["resamples"], bs["seed"], bs["level"])
        summary.append(
            {
                "dataset": ds,
                "arm": arm,
                "k": k,
                "n_scenes": len(d),
                "n_runs": len(signed[(ds, arm, k)]),
                "mape_pct": round(float(x.mean()), 2),
                "ci_lo": round(lo, 2),
                "ci_hi": round(hi, 2),
                "mean_signed_error": round(float(np.mean(signed[(ds, arm, k)])), 2),
            }
        )
    atomic_write_csv(OUT / "summary.csv", summary, fieldnames=list(summary[0]))

    per_scene = [
        {"dataset": ds, "arm": arm, "k": k, "scene_id": s, "ape_pct": round(v, 3)}
        for (ds, arm, k), d in sorted(ape.items())
        for s, v in sorted(d.items())
    ]
    atomic_write_csv(OUT / "per_scene.csv", per_scene, fieldnames=list(per_scene[0]))

    def mape(ds: str, arm: str, k: int) -> float:
        return float(np.mean(list(ape[(ds, arm, k)].values())))

    def paired(arm_a: str, arm_b: str, k: int) -> dict[str, Any]:
        a, b = ape[("synth", arm_a, k)], ape[("synth", arm_b, k)]
        common = sorted(set(a) & set(b))
        if len(common) != len(a) or len(common) != len(b):
            raise SystemExit(f"unpaired scenes for {arm_a} vs {arm_b} at k={k}")
        diff = np.array([a[s] - b[s] for s in common])
        lo, hi = boot_ci(diff, bs["resamples"], bs["seed"], bs["level"])
        return {
            "dataset": "synth",
            "k": k,
            "arm_a": arm_a,
            "arm_b": arm_b,
            "n_scenes": len(diff),
            "diff_pct": round(float(diff.mean()), 2),
            "ci_lo": round(lo, 2),
            "ci_hi": round(hi, 2),
        }

    ks = sp["synth"]["views"]
    pairs = []
    for k in ks:
        for m in ("co_v4_vggt_oracle", "co_v6_vggt_oracle"):
            for b in ("max_oracle", "sum_oracle", "median_oracle"):
                pairs.append(paired(m, b, k))
        pairs.append(paired("co_v6_vggt_oracle", "co_v4_vggt_oracle", k))
        pairs.append(paired("co_v4_vggt_realdet", "co_v4_vggt_oracle", k))
    atomic_write_csv(OUT / "paired.csv", pairs, fieldnames=list(pairs[0]))
    pk = {(p["arm_a"], p["arm_b"], p["k"]): p for p in pairs}

    def criteria(m: str) -> dict[str, Any]:
        o1 = {
            f"k{k}_vs_{b}": pk[(m, f"{b}_oracle", k)]["ci_hi"] < 0
            for k in (5, 10, 20)
            for b in ("max", "sum")
        }
        s = {k: mape("synth", m, k) for k in ks}
        ap = {k: mape("apple", m, k) for k in ks}
        o2 = {
            "synth_k20_le_k10_plus5": s[20] <= s[10] + 5,
            "synth_k10_le_k5_plus5": s[10] <= s[5] + 5,
            "apple_k20_le_k10_plus10": ap[20] <= ap[10] + 10,
        }
        return {
            "O1": all(o1.values()),
            "O1_parts": o1,
            "O2": all(o2.values()),
            "O2_parts": o2,
            "synth_mape": {str(k): round(v, 2) for k, v in s.items()},
            "apple_mape": {str(k): round(v, 2) for k, v in ap.items()},
        }

    v4c, v6c = criteria("co_v4_vggt_oracle"), criteria("co_v6_vggt_oracle")
    real5, orc5 = mape("synth", "co_v4_vggt_realdet", 5), mape("synth", "co_v4_vggt_oracle", 5)
    v4c["O3"] = (real5 - orc5) >= 0.5 * real5
    v4c["O3_numbers"] = {
        "real_k5": round(real5, 2),
        "oracle_k5": round(orc5, 2),
        "removed_share": round((real5 - orc5) / real5, 3) if real5 else None,
    }

    def outcome(c: dict[str, Any], with_o3: bool) -> str:
        if not (c["O1"] and c["O2"]):
            return "merging still needs work"
        if not with_o3:
            return "merging works with true boxes"
        return "merging works, detection is the bottleneck" if c["O3"] else "mixed"

    finding = {
        "protocol": sp["protocol"],
        "decision_method": "co_v4_vggt_oracle",
        "outcome": outcome(v4c, True),
        "v4": v4c,
        "v6": {**v6c, "outcome": outcome(v6c, False)},
        "n_runs": {
            "synth": sum(r["dataset"] == "synth" for r in rows),
            "apple": sum(r["dataset"] == "apple" for r in rows),
        },
        "rule": "docs/REPORT.md, Pre-registration: Q4 oracle check",
        "apple_missing_runs": missing,
    }
    (OUT / "finding.json").write_text(json.dumps(finding, indent=2) + "\n")
    figure(summary, OUT / "oracle_error_vs_k.png")
    print(json.dumps({"outcome": finding["outcome"], "v6": finding["v6"]["outcome"]}, indent=1))
    return 0


ARM_STYLE = {  # label, colour, line style
    "co_v4_vggt_realdet": ("v4, real detector", "#2B7BB9", "--"),
    "co_v4_vggt_oracle": ("v4, true boxes", "#2B7BB9", "-"),
    "co_v6_vggt_realdet": ("v6, real detector", "#A32D2D", "--"),
    "co_v6_vggt_oracle": ("v6, true boxes", "#A32D2D", "-"),
    "max_oracle": ("Max, true boxes", "#5F5E5A", "-"),
    "sum_oracle": ("Sum, true boxes", "#B4B2A9", "-"),
    "median_oracle": ("Median, true boxes", "#1D9E75", "-"),
}


def figure(summary: list[dict[str, Any]], path: Path) -> None:
    from countonce.plotting import apply_style, plt, save

    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    titles = {
        "synth": "SparseCount-Synth val (77 scenes, 95% CI)",
        "apple": "FruitNeRF synthetic apple (1 tree; v6 true k=20: 1 of 4 samples)",
    }
    for ax, ds in zip(axes, ("synth", "apple"), strict=True):
        for arm, (label, colour, ls) in ARM_STYLE.items():
            pts = sorted((r["k"], r) for r in summary if r["dataset"] == ds and r["arm"] == arm)
            if not pts:
                continue
            ks = [k for k, _ in pts]
            y = [r["mape_pct"] for _, r in pts]
            ax.plot(ks, y, ls, color=colour, marker="o", label=label, lw=1.8)
            if ds == "synth":
                ax.fill_between(
                    ks,
                    [r["ci_lo"] for _, r in pts],
                    [r["ci_hi"] for _, r in pts],
                    color=colour,
                    alpha=0.08,
                    lw=0,
                )
        ax.set_xscale("log")
        ax.set_yscale("log")  # Sum on true boxes reaches 1000%+; log keeps the rest readable
        ax.set_xticks([3, 5, 10, 20], ["3", "5", "10", "20"])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_yticks([5, 10, 20, 50, 100, 200, 500, 1000, 2000])
        ax.set_yticklabels(["5", "10", "20", "50", "100", "200", "500", "1000", "2000"])
        ax.yaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlabel("photos (k)")
        ax.set_ylabel("count MAPE (%, log scale)")
        ax.set_title(titles[ds], fontsize=10)
        ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.suptitle("Q4 oracle check: CountOnce with true boxes vs the real detector", fontsize=11)
    save(fig, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.oracle", description=__doc__)
    ap.add_argument("stage", choices=["render", "apple-boxes", "run", "report"])
    ap.add_argument("--part", choices=["synth", "apple"])
    ap.add_argument("--budget-min", type=float, default=6.0)
    ap.add_argument("--max-runs", type=int, default=None, help="stop after this many new runs")
    ap.add_argument("--only", nargs="*", default=None, help="run only these methods")
    ap.add_argument(
        "--apple-partial", action="store_true", help="report with unfinished apple runs (listed)"
    )
    a = ap.parse_args(argv)
    if a.stage == "render":
        return render()
    if a.stage == "apple-boxes":
        return apple_boxes()
    if a.stage == "report":
        return report(a.apple_partial)
    if a.part is None:
        ap.error("run needs --part synth|apple")
    return run(a.part, a.budget_min, a.max_runs, a.only)


if __name__ == "__main__":
    raise SystemExit(main())
