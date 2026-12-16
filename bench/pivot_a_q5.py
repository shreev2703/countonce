"""Q5: final Pivot A rerun with the adopted geometric stack (protocol ``pivot_a_q5``).

Pre-registered in docs/REPORT.md "Pre-registration: Q5 final Pivot A rerun"; protocol parameters
in ``configs/pivot_a_q5.yaml``. Stack: CountGD++ (Q3 winner), box lifting (Q6 not adopted), VGGT,
v4 at its committed LOSO folds; v6 ``full`` at its committed LOSO folds as a reported row. The
detector score threshold is the only tuned quantity, picked per held-out scene by LOSO over a small
grid with v4. Stages (GPU stages under ``countonce.gpu_lock``, each resumable and bounded by
``--budget-min``)::

    .venv/bin/python -m bench.pivot_a_q5 grid             # v4 x threshold grid, even sample
    .venv/bin/python -m bench.pivot_a_q5 select           # CPU: LOSO threshold per scene
    .venv/bin/python -m bench.pivot_a_q5 run --engine v4  # all four samples at the selected t
    .venv/bin/python -m bench.pivot_a_q5 run --engine v6
    .venv/bin/python -m bench.pivot_a_q5 baselines        # CPU: Sum/Max/Median/Tracking
    .venv/bin/python -m bench.pivot_a_q5 report           # CPU: tables, finding, Gate G-A part 1

Detections, VGGT reconstructions and DINOv2 crops come from the shared caches; detection is
cache-only (a miss is an error). The v4 rows at threshold 0.1 already exist with an identical
config (Q3 real trees, Q6 synthetic box arm) and are reused. Baselines reduce the exact cached
detections the pipeline sees (its sanitized copies of the same selected views), not the raw files.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "pivot_a_q5.yaml"
OUT = ROOT / "results" / "pivot_a_q5"
CACHE = ROOT / "results" / "cache"
RUNS_CSV = OUT / "runs.csv"  # grid + final engine runs (.partial while incomplete)
BASE_CSV = OUT / "baseline_runs.csv"
THR_JSON = OUT / "thresholds.json"
REUSE = (  # v4 CountGD++ @ 0.1 rows with the same config as Q5's v4 at t = 0.1
    (ROOT / "results" / "detector_comparison" / "real_v4_runs.csv", "co_v4_vggt__countgdpp__t0.1"),
    (ROOT / "results" / "mask_lift" / "runs.csv", "co_v4_vggt__box"),
)
ENGINES = {"v4": "co_v4_vggt", "v6": "co_v6_vggt"}
# Rough upper run times (s) per k for v4 at t = 0.1 (Q6 box arm); used only to schedule runs inside
# a call's time budget. v6 is assumed 1.5x slower until one of its own runs is seen.
EST_RUN_S = {3: 70.0, 5: 110.0, 10: 150.0, 20: 470.0}
V6_FACTOR = 1.5

Row = Mapping[str, Any]


def spec() -> dict[str, Any]:
    return dict(yaml.safe_load(CFG.read_text()))


def _read(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def _write(path: Path, rows: Sequence[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def method_name(engine: str, thr: float) -> str:
    return f"{ENGINES[engine]}__t{thr:g}"


def parse_method(name: str) -> tuple[str, float]:
    base, t = name.rsplit("__t", 1)
    return base, float(t)


# --- configs ------------------------------------------------------------------------------------


def engine_options(engine: str, scene_id: str, thr: float) -> dict[str, Any]:
    """Pipeline Config options: the engine's fixed settings + the scene's LOSO fold cell."""
    sp = spec()
    src = yaml.safe_load((ROOT / sp["engines"][ENGINES[engine]]["folds_from"]).read_text())
    return {
        **src["fixed"],
        "static_check": sp["static_check"],
        **src["folds"][scene_id]["settings"],
        **sp["detector"],
        "score_threshold": thr,
    }


def scene_cfg(methods: list[dict[str, Any]], csv_path: Path) -> Any:
    from bench.sweep import BenchConfig

    sp = spec()
    return BenchConfig.model_validate(
        {
            "scenes_dir": "data/fruitnerf",
            "csv": str(csv_path),
            "cache_dir": str(CACHE.relative_to(ROOT)),
            "prompt": "fruit",
            "split": "test",
            "datasets": [{"name": "fruitnerf", "root": "data/fruitnerf", "enabled": True}],
            "views": sp["views"],
            "random_samples": 3,
            "even_sample": True,
            "seed": sp["seed"],
            "order": ["ordered"],
            "spread": ["all"],
            "methods": methods,
            "runs_dir": str((OUT / "runs").relative_to(ROOT)),
        }
    )


def _methods(engine: str, scene_id: str, thrs: Sequence[float]) -> list[dict[str, Any]]:
    return [
        {
            "name": method_name(engine, t),
            "kind": "countonce",
            "config": engine_options(engine, scene_id, t),
        }
        for t in thrs
    ]


# --- rows ---------------------------------------------------------------------------------------


def reused_rows() -> list[dict[str, str]]:
    """Q3/Q6 v4 rows at t = 0.1, renamed to Q5's method name (configs checked identical)."""
    out = []
    for path, name in REUSE:
        for r in _read(path):
            if r["method"] == name and r["status"] == "ok":
                # static_check only warns or refuses after the count (bench.detector_comparison
                # _ok_units), so rows from before Q3's switch to `warn` carry the same count
                opts = json.loads(r["config_json"])["options"]
                opts.pop("static_check", None)
                want = engine_options("v4", r["scene_id"], 0.1)
                want.pop("static_check")
                if opts != want:
                    raise SystemExit(f"reuse config differs for {r['scene_id']}: {opts} != {want}")
                out.append({**r, "method": method_name("v4", 0.1), "source": path.parent.name})
    return out


def engine_rows() -> list[dict[str, str]]:
    src = RUNS_CSV if RUNS_CSV.exists() else RUNS_CSV.with_suffix(".csv.partial")
    own = [{**r, "source": "pivot_a_q5"} for r in _read(src)]
    return reused_rows() + own


def _unit(r: Row) -> tuple[str, str, int, str]:
    return (r["method"], r["scene_id"], int(r["n_views"]), r["sample"])


def _ok_units() -> set[tuple[str, str, int, str]]:
    return {_unit(r) for r in engine_rows() if r["status"] == "ok"}


def _est_run_s(scene_id: str, k: int, engine: str, thr: float) -> float:
    """1.15 x the slowest finished run of this engine, scene and k at a threshold >= ``thr`` (a
    higher threshold keeps fewer boxes, so it is not slower), else at the nearest lower one, else
    a default. Scheduling only: it decides whether a run still fits in this call's budget."""
    seen: dict[str, list[float]] = defaultdict(list)
    by_thr: dict[float, list[float]] = defaultdict(list)
    for r in engine_rows():
        if r["status"] == "ok" and r["scene_id"] == scene_id and int(r["n_views"]) == k:
            base, t = parse_method(r["method"])
            if t >= thr:
                seen[base].append(float(r["runtime_s"]))
            if base == ENGINES[engine]:
                by_thr[t].append(float(r["runtime_s"]))
    above = [x for t, v in by_thr.items() if t >= thr for x in v]
    if above:
        return 1.15 * max(above)
    below = [t for t in by_thr if t < thr]
    if below:  # the nearest lower threshold (its run kept a superset of these boxes)
        return 1.15 * max(by_thr[max(below)])
    mine = seen.get(ENGINES[engine])
    if mine:
        return 1.15 * max(mine)
    v4 = seen.get(ENGINES["v4"])
    est = 1.15 * max(v4) if v4 else EST_RUN_S.get(k, 0.0)
    return est * (V6_FACTOR if engine == "v6" else 1.0)


# --- GPU stages: grid and run -------------------------------------------------------------------


def _execute(
    engine: str,
    plan: list[tuple[str, float, set[str]]],
    budget_min: float,
    max_runs: int | None,
) -> tuple[int, int]:
    """Run every (scene, threshold, samples) unit in ``plan`` that has no ok row. Inside a scene the
    jobs go k -> sample -> threshold, so the in-process DINOv2 crop cache is reused across
    thresholds. Returns (units total, units left)."""
    import countonce.pipeline as pipeline  # noqa: F401  (import before patching bench.oracle)
    from bench.oracle import _OutOfTime, _point_counts_only, _Shared
    from bench.runner import run_jobs
    from bench.sweep import build_jobs, dataset_scenes, make_executor

    _point_counts_only()  # counts unchanged; skips the interval sweep (bench.oracle, d72a13e)
    partial = RUNS_CSV.with_suffix(".csv.partial")
    deadline = time.monotonic() + 60 * budget_min
    started = [0]
    shared = _Shared()
    by_scene: dict[str, list[tuple[float, set[str]]]] = defaultdict(list)
    for sid, t, samples in plan:
        by_scene[sid].append((t, samples))
    total = left = 0
    out_of_time = False
    for sid, items in by_scene.items():
        thrs = [t for t, _ in items]
        allowed = {method_name(engine, t): s for t, s in items}
        cfg = scene_cfg(_methods(engine, sid, thrs), partial)
        (s,) = [x for x in dataset_scenes(cfg) if x["id"] == sid]
        jobs = [j for j in build_jobs(cfg, [s]) if j.sample in allowed[j.method]]
        jobs.sort(key=lambda j: (int(cast(int, j.n_views)), j.sample, parse_method(j.method)[1]))
        total += len(jobs)
        done = _ok_units()
        todo = [
            j
            for j in jobs
            if (j.method, j.scene_id, int(cast(int, j.n_views)), j.sample) not in done
        ]
        if todo and not out_of_time:
            fn = make_executor(cfg, [s], shared.detector, shared.reconstructor)

            def timed(job: Any, fn: Any = fn) -> Any:
                need = _est_run_s(
                    job.scene_id, int(job.n_views), engine, parse_method(job.method)[1]
                )
                if time.monotonic() + need > deadline or (
                    max_runs is not None and started[0] >= max_runs
                ):
                    raise _OutOfTime
                started[0] += 1
                return fn(job)

            try:
                print(sid, run_jobs(todo, timed, partial, cfg.model_dump(mode="json")), flush=True)
            except _OutOfTime:
                print(f"budget spent at {sid}", flush=True)
                out_of_time = True
        done = _ok_units()
        left += sum(
            (j.method, j.scene_id, int(cast(int, j.n_views)), j.sample) not in done for j in jobs
        )
    return total, left


def cmd_grid(budget_min: float, max_runs: int | None) -> int:
    sp = spec()
    th = sp["threshold"]
    plan = [(sid, float(t), {th["select_sample"]}) for sid in sp["scenes"] for t in th["grid"]]
    total, left = _execute("v4", plan, budget_min, max_runs)
    print(f"grid: {total - left}/{total} units ok")
    return 0 if left == 0 else 3


def cmd_run(engine: str, budget_min: float, max_runs: int | None) -> int:
    if not THR_JSON.exists():
        print("run `select` first", file=sys.stderr)
        return 2
    sp = spec()
    sel = json.loads(THR_JSON.read_text())["selected"]
    plan = [(sid, float(sel[sid]), set(sp["samples"])) for sid in sp["scenes"]]
    total, left = _execute(engine, plan, budget_min, max_runs)
    print(f"run {engine}: {total - left}/{total} units ok")
    return 0 if left == 0 else 3


# --- CPU stage: select --------------------------------------------------------------------------


def select_thresholds(
    ape: Mapping[tuple[str, float], float], scenes: Sequence[str], grid: Sequence[float]
) -> dict[str, dict[str, Any]]:
    """LOSO: per held-out scene, the grid threshold with the lowest mean APE over the other scenes
    (``ape[(scene, t)]`` = that scene's APE averaged over k); ties -> the higher threshold."""
    out = {}
    for h in scenes:
        train = {t: float(np.mean([ape[(s, t)] for s in scenes if s != h])) for t in grid}
        best = min(train.values())
        chosen = max(t for t in grid if train[t] == best)
        out[h] = {"threshold": chosen, "train_mape": train}
    return out


def cmd_select() -> int:
    sp = spec()
    th = sp["threshold"]
    grid = [float(t) for t in th["grid"]]
    cell: dict[tuple[str, float], list[float]] = defaultdict(list)
    seen: set[tuple[str, float, int]] = set()
    for r in engine_rows():
        base, t = parse_method(r["method"])
        if r["status"] != "ok" or base != ENGINES["v4"] or r["sample"] != th["select_sample"]:
            continue
        k = int(r["n_views"])
        if t not in grid or k not in th["select_k"] or (r["scene_id"], t, k) in seen:
            continue
        seen.add((r["scene_id"], t, k))
        cell[(r["scene_id"], t)].append(abs(float(r["pred"]) - float(r["gt"])) / float(r["gt"]))
    missing = [
        (s, t) for s in sp["scenes"] for t in grid if len(cell[(s, t)]) != len(th["select_k"])
    ]
    if missing:
        print(f"grid incomplete: {len(missing)} (scene, threshold) cells: {missing[:6]}")
        return 3
    ape = {key: float(np.mean(v)) for key, v in cell.items()}
    sel = select_thresholds(ape, sp["scenes"], grid)
    rows = [
        {
            "heldout_scene": h,
            "threshold": v["threshold"],
            **{f"train_mape_t{t:g}": round(v["train_mape"][t], 4) for t in grid},
            **{f"own_mape_t{t:g}": round(ape[(h, t)], 4) for t in grid},
        }
        for h, v in sel.items()
    ]
    _write(OUT / "loso_thresholds.csv", rows)
    THR_JSON.write_text(
        json.dumps(
            {
                "rule": th["rule"],
                "grid": grid,
                "selected": {h: v["threshold"] for h, v in sel.items()},
            },
            indent=1,
        )
        + "\n"
    )
    for r in rows:
        print(r)
    return 0


# --- CPU stage: baselines -----------------------------------------------------------------------


def cmd_baselines() -> int:
    """Sum/Max/Median/Tracking on the selected views' sanitized copies (the pipeline's own bytes),
    from the detection cache only, at each scene's selected threshold."""
    from bench.baselines import BASELINES
    from bench.detector_comparison import _CacheOnly
    from bench.runner import RunOutput, run_jobs
    from bench.sweep import (
        baseline_counts,
        build_jobs,
        dataset_scenes,
        scene_centers,
        select_views,
        tracking_count,
        view_samples,
    )
    from countonce.config import Config
    from countonce.ingest.frames import list_images
    from countonce.ingest.sanitize import sanitize_image
    from countonce.pipeline import build_detector

    if not THR_JSON.exists():
        print("run `select` first", file=sys.stderr)
        return 2
    sp = spec()
    sel = json.loads(THR_JSON.read_text())["selected"]
    partial = BASE_CSV.with_suffix(".csv.partial")
    det = _CacheOnly(build_detector(Config(**sp["detector"])))
    total = errs = 0
    for sid in sp["scenes"]:
        t = float(sel[sid])
        opts = {**sp["detector"], "score_threshold": t}
        methods = [
            {"name": f"{b}__t{t:g}", "kind": "baseline", "baseline": b, "config": opts}
            for b in sp["baselines"]
        ]
        cfg = scene_cfg(methods, partial)
        (scene,) = [x for x in dataset_scenes(cfg) if x["id"] == sid]
        seeds = dict(view_samples(cfg))
        all_paths = list_images(scene["dir"])
        centers = scene_centers(scene, len(all_paths))
        prompt = scene["gt"].get(cfg.prompt_key, cfg.prompt)
        clean = OUT / "sanitized" / sid

        def fn(
            job: Any,
            all_paths: Any = all_paths,
            seeds: Any = seeds,
            cfg: Any = cfg,
            centers: Any = centers,
            clean: Path = clean,
            prompt: str = prompt,
            scene: Any = scene,
        ) -> Any:
            paths = select_views(
                all_paths, int(job.n_views), seeds[job.sample], cfg.seed, job.ordered,
                spread=job.spread, centers=centers,
            )  # fmt: skip
            paths = [
                q if (q := clean / p.name).exists() else sanitize_image(p, clean) for p in paths
            ]
            conf = Config(cache_dir=cfg.cache_dir, **job.config["options"])
            t0 = time.perf_counter()
            if job.config["baseline"] == "tracking":
                pred = tracking_count(paths, prompt, conf, det)
            else:
                pred = BASELINES[job.config["baseline"]](baseline_counts(paths, prompt, conf, det))
            return RunOutput(
                pred=float(pred),
                gt=float(scene["gt"]["count"]),
                runtime_s=time.perf_counter() - t0,
            )

        jobs = build_jobs(cfg, [scene])
        total += len(jobs)
        ran, skipped, errored = run_jobs(jobs, fn, partial, cfg.model_dump(mode="json"))
        errs += errored
        print(sid, f"t={t:g}", (ran, skipped, errored), flush=True)
    ok = {(r["method"], r["scene_id"], r["n_views"], r["sample"]) for r in _read(partial)
          if r["status"] == "ok"}  # fmt: skip
    print(f"baselines: {len(ok)}/{total} ok, {errs} errored this call")
    if len(ok) == total:
        partial.replace(BASE_CSV)
        return 0
    return 1


# --- CPU stage: report --------------------------------------------------------------------------

KS = (3, 5, 10, 20)
V4, V6 = ENGINES["v4"], ENGINES["v6"]
BASES = ("sum", "max", "median", "tracking")
ALL = (*BASES, V4, V6)


def sweep_rows() -> list[dict[str, Any]]:
    """One row per (method, scene, k, sample) at the scene's selected threshold."""
    sp = spec()
    sel = {s: float(t) for s, t in json.loads(THR_JSON.read_text())["selected"].items()}
    out, seen = [], set()
    base_src = BASE_CSV if BASE_CSV.exists() else BASE_CSV.with_suffix(".csv.partial")
    for r in engine_rows() + [{**b, "source": "pivot_a_q5"} for b in _read(base_src)]:
        if r["status"] != "ok" or r["scene_id"] not in sel:
            continue
        base, t = parse_method(r["method"])
        if t != sel[r["scene_id"]] or r["sample"] not in sp["samples"]:
            continue
        key = (base, r["scene_id"], int(r["n_views"]), r["sample"])
        if key in seen:
            continue
        seen.add(key)
        out.append({**r, "method": base, "threshold": t})
    return out


def _scene_mean(rows: Sequence[Row], m: str, k: int, fn: Any) -> dict[str, float]:
    acc: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r["method"] == m and int(r["n_views"]) == k:
            acc[r["scene_id"]].append(fn(r))
    return {s: float(np.mean(v)) for s, v in acc.items()}


def _ape(r: Row) -> float:
    return abs(float(r["pred"]) - float(r["gt"])) / float(r["gt"])


def _signed(r: Row) -> float:
    return (float(r["pred"]) - float(r["gt"])) / float(r["gt"])


def compare(rows: Sequence[Row], a: str, b: str, k: int) -> dict[str, Any]:
    """Per-scene MAPE(b) - MAPE(a) at k (positive = ``a`` better), scene-bootstrap CI."""
    from bench.pivot_a_report import scene_bootstrap_ci
    from bench.pivot_a_v4_report import wilcoxon_p

    ma, mb = _scene_mean(rows, a, k, _ape), _scene_mean(rows, b, k, _ape)
    scenes = sorted(ma)
    diffs = [mb[s] - ma[s] for s in scenes]
    bs = spec()["bootstrap"]
    lo, hi = scene_bootstrap_ci(diffs, n_boot=bs["n"], seed=bs["seed"])
    return {
        "mean_advantage": float(np.mean(diffs)),
        "ci95": [lo, hi],
        "wilcoxon_p": wilcoxon_p(diffs),
        "scenes_a_better": int(sum(d > 0 for d in diffs)),
        "n_scenes": len(scenes),
    }


def gate_ga_part1(
    mape_by_k: Mapping[int, float], vs: Mapping[int, Mapping[str, Row]]
) -> dict[str, Any]:
    """Gate G-A part 1 as written: (i) MAPE(k=20) <= MAPE(k=10); (ii) for each k in 5, 10, 20 and
    each of Sum and Max, at least 5 of 9 scenes better AND the CI of the advantage above 0."""
    i_ok = mape_by_k[20] <= mape_by_k[10]
    checks = {}
    for k in (5, 10, 20):
        for b in ("sum", "max"):
            c = vs[k][b]
            checks[f"k{k}_{b}"] = {
                "scenes_better": c["scenes_a_better"],
                "ci95": c["ci95"],
                "pass": c["scenes_a_better"] >= 5 and c["ci95"][0] > 0,
            }
    ii_ok = all(v["pass"] for v in checks.values())
    return {"i_k20_le_k10": i_ok, "ii_checks": checks, "ii_pass": ii_ok, "met": i_ok and ii_ok}


def cmd_report() -> int:
    from bench.pivot_a_report import is_synth, verify_sweep

    sp = spec()
    rows = sweep_rows()
    vs_check = verify_sweep(rows, ALL)
    n_exp = len(sp["scenes"]) * len(KS) * len(sp["samples"])
    grids = vs_check["runs_per_method"]
    if not vs_check["ok"] or any(grids.get(m, 0) != n_exp for m in ALL):
        print(f"incomplete: {vs_check}")
        return 3
    _write(OUT / "sweep.csv", rows)
    # cross-check: the Sum baseline counts exactly the detections v4 received (same cache entries)
    det_n: dict[tuple[str, int, str], int] = {}
    for r in rows:
        if r["method"] == V4 and r.get("run_dir"):
            res = json.loads((ROOT / r["run_dir"] / "result.json").read_text())
            det_n[(r["scene_id"], int(r["n_views"]), r["sample"])] = len(res["detections"])
    sums = {(r["scene_id"], int(r["n_views"]), r["sample"]): float(r["pred"])
            for r in rows if r["method"] == "sum"}  # fmt: skip
    same = sum(det_n.get(key) == int(v) for key, v in sums.items())

    by_k: dict[int, dict[str, Any]] = {}
    for k in KS:
        by_k[k] = {
            "mape": {m: float(np.mean(list(_scene_mean(rows, m, k, _ape).values()))) for m in ALL},
            "signed": {
                m: float(np.mean(list(_scene_mean(rows, m, k, _signed).values()))) for m in ALL
            },
            "v4_vs": {b: compare(rows, V4, b, k) for b in (*BASES, V6)},
            "v6_vs": {b: compare(rows, V6, b, k) for b in BASES},
        }
    gate = gate_ga_part1({k: by_k[k]["mape"][V4] for k in KS}, {k: by_k[k]["v4_vs"] for k in KS})
    pooled = {
        m: float(np.mean([np.mean(list(_scene_mean(rows, m, k, _ape).values())) for k in KS]))
        for m in ALL
    }
    domain = {
        d: {
            m: float(
                np.mean(
                    [
                        v
                        for k in KS
                        for s, v in _scene_mean(rows, m, k, _ape).items()
                        if is_synth(s) == (d == "synthetic")
                    ]
                )
            )
            for m in ALL
        }
        for d in ("synthetic", "real")
    }
    sel = json.loads(THR_JSON.read_text())["selected"]
    per_tree = []
    for s in sp["scenes"]:
        gt = next(float(r["gt"]) for r in rows if r["scene_id"] == s)
        for k in KS:
            per_tree.append(
                {"scene_id": s, "gt": gt, "threshold": sel[s], "k": k}
                | {f"mape_{m}": round(_scene_mean(rows, m, k, _ape)[s], 4) for m in ALL}
            )
    before_after = []
    for k in KS:
        row: dict[str, Any] = {"k": k}
        for m in ALL:
            row[f"mape_{m}"] = round(by_k[k]["mape"][m], 4)
        for b in ("sum", "max"):
            c = by_k[k]["v4_vs"][b]
            row[f"v4_vs_{b}_scenes_better"] = c["scenes_a_better"]
            row[f"v4_vs_{b}_ci95_lo"] = round(c["ci95"][0], 4)
            row[f"v4_vs_{b}_ci95_hi"] = round(c["ci95"][1], 4)
        before_after.append(row)
    cost = []
    for m in (V4, V6):
        for k in KS:
            sub = [r for r in rows if r["method"] == m and int(r["n_views"]) == k]
            tot, assoc, vram = [], [], []
            for r in sub:
                tm = json.loads(r["timings_json"]) if r.get("timings_json") else {}
                if "total" in tm:
                    tot.append(float(tm["total"]))
                    assoc.append(float(tm.get("associate", 0.0)))
                if r.get("peak_vram_mb"):
                    vram.append(float(r["peak_vram_mb"]))
            cost.append(
                {
                    "method": m,
                    "k": k,
                    "n_runs": len(sub),
                    "runtime_s_mean": round(
                        float(np.mean([float(r["runtime_s"]) for r in sub])), 1
                    ),
                    "pipeline_s_per_tree": round(float(np.mean(tot)), 1) if tot else "",
                    "associate_s_per_tree": round(float(np.mean(assoc)), 1) if assoc else "",
                    "peak_vram_mb_max": round(max(vram), 1) if vram else "",
                }
            )
    sources: defaultdict[str, int] = defaultdict(int)
    for r in rows:
        sources[f"{r['method']}:{r['source']}"] += 1
    finding = {
        "protocol": sp["protocol"],
        "thresholds": sel,
        "sweep_check": vs_check | {"sum_equals_v4_detections": f"{same}/{len(sums)}"},
        "row_sources": dict(sources),
        "by_k": {str(k): v for k, v in by_k.items()},
        "pooled_mape": pooled,
        "domain_mape": domain,
        "gate_ga_part1": gate,
        "decision": "G-A part 1 met" if gate["met"] else "G-A part 1 NOT met",
    }
    _write(OUT / "per_tree.csv", per_tree)
    _write(OUT / "before_after.csv", before_after)
    _write(OUT / "cost.csv", cost)
    (OUT / "finding.json").write_text(json.dumps(finding, indent=1, default=float) + "\n")
    _figure(by_k)
    print(
        json.dumps({k: finding[k] for k in ("thresholds", "decision", "gate_ga_part1")}, indent=1)
    )
    for r in before_after:
        print(r)
    return 0


def _figure(by_k: Mapping[int, Mapping[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {
        V4: ("o-", "#4a6fa5", "CountOnce v4"),
        V6: ("s--", "#7a5195", "CountOnce v6 (not adopted)"),
        "max": ("^-", "#c0504d", "Max per photo"),
        "sum": ("v-", "#e09f3e", "Sum"),
        "median": ("d:", "#7f7f7f", "Median"),
        "tracking": ("x:", "#2e8b57", "Tracking"),
    }
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for m, (fmt, col, label) in style.items():
        ax.plot(KS, [100 * by_k[k]["mape"][m] for k in KS], fmt, color=col, label=label)
    ax.set_xlabel("photos (k)")
    ax.set_ylabel("MAPE over 9 scenes (%)")
    ax.set_xticks(KS)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("Pivot A Q5: CountGD++, LOSO threshold, same detections", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "pivot_a_q5_error_vs_k.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.pivot_a_q5", description=__doc__)
    ap.add_argument("stage", choices=["grid", "select", "run", "baselines", "report"])
    ap.add_argument("--engine", choices=sorted(ENGINES))
    ap.add_argument("--budget-min", type=float, default=8.0)
    ap.add_argument("--max-runs", type=int, default=None)
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "grid":
        return cmd_grid(a.budget_min, a.max_runs)
    if a.stage == "select":
        return cmd_select()
    if a.stage == "run":
        if not a.engine:
            ap.error("run needs --engine")
        return cmd_run(a.engine, a.budget_min, a.max_runs)
    if a.stage == "baselines":
        return cmd_baselines()
    return cmd_report()


if __name__ == "__main__":
    sys.exit(main())
