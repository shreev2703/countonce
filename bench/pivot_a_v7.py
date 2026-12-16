"""Q9: ``v7`` = v4 + visibility-gated singleton pruning on Pivot A (protocol ``pivot_a_v7``).

Pre-registered in docs/REPORT.md "Pre-registration: Q9 v7 singleton pruning"; protocol parameters
in ``configs/pivot_a_v7.yaml``. The pruning code is ``countonce/merge/visibility.py`` (from
``feat/gate-ga-pruning``). v7 is Q5's v4 run (same detections at each scene's Q5 threshold, same
VGGT reconstruction, same v4 fold cell) wrapped by ``SingletonPruningAssociator``, so v7 can only
remove one-view instances from v4's result. Stages::

    .venv/bin/python -m bench.pivot_a_v7 audit      # GPU: one v4+pruning run per Q5 unit (144)
    .venv/bin/python -m bench.pivot_a_v7 select     # CPU: replay every grid cell, LOSO per scene
    .venv/bin/python -m bench.pivot_a_v7 confirm    # GPU: pipeline at the selected cell, `even`
    .venv/bin/python -m bench.pivot_a_v7 report     # CPU: tables, false drops, adoption, figure

Why a replay is exact: every one-view instance gets a ``pruning_audit`` entry with its per-view
states. The prune decision (``visibility.decide``) depends only on the numbers of clear-empty and
clear-hit views and on ``min_clear_views`` / ``max_support_frac``, which are the tuned quantities.
The geometry tolerances that set the states stay at their defaults. So the v7 count under any grid
cell is v4's instance count minus the entries that cell prunes. ``report`` checks this identity
on every unit (the run's own decisions, and v4's count equal to Q5's v4 row), and ``confirm``
reruns the pipeline at each scene's selected cell on the ``even`` sample.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from bench import pivot_a_q5 as q5

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "pivot_a_v7.yaml"
OUT = ROOT / "results" / "pivot_a_v7"
AUDIT_CSV = OUT / "runs.csv"  # audit runs (.partial while incomplete)
CONFIRM_CSV = OUT / "confirm_runs.csv"
CELLS_JSON = OUT / "cells.json"
V7 = "co_v7_vggt"
KS = (3, 5, 10, 20)

Row = Mapping[str, Any]
Cell = tuple[int, float] | None  # (min_clear_views, max_support_frac); None = off (v4)


def spec() -> dict[str, Any]:
    return dict(yaml.safe_load(CFG.read_text()))


def thresholds() -> dict[str, float]:
    sel = json.loads(q5.THR_JSON.read_text())["selected"]
    return {s: float(t) for s, t in sel.items()}


def cell_name(cell: Cell) -> str:
    return "off" if cell is None else f"mcv{cell[0]}_f{cell[1]:g}"


def parse_cell(name: str) -> Cell:
    if name == "off":
        return None
    m, f = name.split("_f")
    return int(m.removeprefix("mcv")), float(f)


def grid_cells() -> list[Cell]:
    g = spec()["grid"]
    cells: list[Cell] = [None] if g.get("include_off") else []
    cells += [(int(m), float(f)) for m in g["min_clear_views"] for f in g["max_support_frac"]]
    return cells


def prune_options(cell: Cell) -> dict[str, Any]:
    """Pipeline Config options that switch the pruning on at ``cell`` (audit-run tolerances)."""
    a = dict(spec()["audit_run"])
    if cell is None:
        return {}
    a["prune_min_clear_views"], a["prune_max_support_frac"] = cell
    return a


def audit_cell() -> Cell:
    a = spec()["audit_run"]
    return int(a["prune_min_clear_views"]), float(a["prune_max_support_frac"])


def options(scene_id: str, thr: float, cell: Cell) -> dict[str, Any]:
    return {**q5.engine_options("v4", scene_id, thr), **prune_options(cell)}


def audit_method(thr: float) -> str:
    return f"co_v7_audit__t{thr:g}"


def confirm_method(cell: Cell, thr: float) -> str:
    return f"{V7}__{cell_name(cell)}__t{thr:g}"


# --- the replay ---------------------------------------------------------------------------------


def pruned_entries(audit: Sequence[Mapping[str, Any]], cell: Cell) -> list[Mapping[str, Any]]:
    """The audit entries ``cell`` prunes (``visibility.decide`` on the recorded view states).
    Entries kept for lack of a 3D point or as possibly moving are never pruned."""
    from countonce.merge.visibility import PRUNE_REASON, SingletonPruneConfig, decide

    if cell is None:
        return []
    cfg = SingletonPruneConfig(
        prune_unoccluded_singletons=True, min_clear_views=cell[0], max_support_frac=cell[1]
    )
    out = []
    for a in audit:
        if a["reason"] in ("no_3d_point", "possibly_moving"):
            continue
        v = a["views"]
        if decide(len(v["clear_empty"]), len(v["clear_hit"]), cfg)[1] == PRUNE_REASON:
            out.append(a)
    return out


def select_cells(
    ape: Mapping[tuple[str, str], float],
    n_pruned: Mapping[tuple[str, str], int],
    scenes: Sequence[str],
    cells: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """LOSO: per held-out scene, the cell with the lowest mean APE over the other scenes
    (``ape[(scene, cell)]`` = that scene's APE averaged over k and samples). Ties -> fewer pruned
    singletons over those scenes, then ``off``, then higher min_clear_views, then lower frac."""
    out = {}
    for h in scenes:
        train = {c: float(np.mean([ape[(s, c)] for s in scenes if s != h])) for c in cells}
        npr = {c: sum(n_pruned[(s, c)] for s in scenes if s != h) for c in cells}

        def key(
            c: str, train: dict[str, float] = train, npr: dict[str, int] = npr
        ) -> tuple[float, int, int, int, float]:
            cell = parse_cell(c)
            if cell is None:
                return (round(train[c], 12), npr[c], 0, 0, 0.0)
            return (round(train[c], 12), npr[c], 1, -cell[0], cell[1])

        chosen = min(cells, key=key)
        out[h] = {"cell": chosen, "train_mape": train, "train_pruned": npr}
    return out


# --- GPU stages ---------------------------------------------------------------------------------


def _read(path: Path) -> list[dict[str, str]]:
    return q5._read(path)


def _src(path: Path) -> Path:
    return path if path.exists() else path.with_suffix(".csv.partial")


def _ok(path: Path) -> list[dict[str, str]]:
    return [r for r in _read(_src(path)) if r["status"] == "ok"]


def _q5_rows() -> dict[tuple[str, str, int, str], dict[str, str]]:
    """Q5's scored rows (sweep.csv), keyed by (method, scene, k, sample)."""
    rows = _read(q5.OUT / "sweep.csv")
    return {(r["method"], r["scene_id"], int(r["n_views"]), r["sample"]): r for r in rows}


def _est_run_s(scene_id: str, k: int, sample: str) -> float:
    """1.3 x Q5's v4 run time on the same unit + 15 s (scheduling only)."""
    r = _q5_rows().get((q5.V4, scene_id, k, sample))
    return 1.3 * float(r["runtime_s"]) + 15.0 if r else q5.EST_RUN_S.get(k, 300.0)


def _bench_cfg(methods: list[dict[str, Any]], csv_path: Path) -> Any:
    cfg = q5.scene_cfg(methods, csv_path)
    return cfg.model_copy(update={"runs_dir": (OUT / "runs").relative_to(ROOT)})


def _execute(
    plan: list[tuple[str, str, dict[str, Any], set[str]]],
    out_csv: Path,
    budget_min: float,
    max_runs: int | None,
) -> tuple[int, int]:
    """Run every (scene, method name, options, samples) unit without an ok row; jobs go
    k -> sample inside a scene. Returns (units total, units left)."""
    import countonce.pipeline as pipeline  # noqa: F401  (import before patching bench.oracle)
    from bench.oracle import _OutOfTime, _point_counts_only, _Shared
    from bench.runner import run_jobs
    from bench.sweep import build_jobs, dataset_scenes, make_executor

    _point_counts_only()  # counts unchanged; skips the interval sweep, as Q5
    partial = out_csv.with_suffix(".csv.partial")
    deadline = time.monotonic() + 60 * budget_min
    started = [0]
    shared = _Shared()
    total = left = 0
    out_of_time = False

    def done() -> set[tuple[str, str, int, str]]:
        return {q5._unit(r) for r in _ok(out_csv)}

    for sid, name, opts, samples in plan:
        cfg = _bench_cfg([{"name": name, "kind": "countonce", "config": opts}], partial)
        (s,) = [x for x in dataset_scenes(cfg) if x["id"] == sid]
        jobs = [j for j in build_jobs(cfg, [s]) if j.sample in samples]
        jobs.sort(key=lambda j: (int(j.n_views or 0), j.sample))
        total += len(jobs)
        have = done()
        todo = [
            j for j in jobs if (j.method, j.scene_id, int(j.n_views or 0), j.sample) not in have
        ]
        if todo and not out_of_time:
            fn = make_executor(cfg, [s], shared.detector, shared.reconstructor)

            def timed(job: Any, fn: Any = fn) -> Any:
                need = _est_run_s(job.scene_id, int(job.n_views or 0), job.sample)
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
        have = done()
        left += sum((j.method, j.scene_id, int(j.n_views or 0), j.sample) not in have for j in jobs)
    if left == 0 and partial.exists():
        partial.replace(out_csv)
    return total, left


def cmd_audit(budget_min: float, max_runs: int | None) -> int:
    sp, q5sp, thr = spec(), q5.spec(), thresholds()
    del sp
    cell = audit_cell()
    plan = [
        (sid, audit_method(thr[sid]), options(sid, thr[sid], cell), set(q5sp["samples"]))
        for sid in q5sp["scenes"]
    ]
    total, left = _execute(plan, AUDIT_CSV, budget_min, max_runs)
    print(f"audit: {total - left}/{total} units ok")
    return 0 if left == 0 else 3


def cmd_confirm(budget_min: float, max_runs: int | None) -> int:
    if not CELLS_JSON.exists():
        print("run `select` first", file=sys.stderr)
        return 2
    sel = json.loads(CELLS_JSON.read_text())["selected"]
    thr = thresholds()
    sample = spec()["confirm"]["sample"]
    plan = []
    for sid in q5.spec()["scenes"]:
        cell = parse_cell(sel[sid])
        if cell is None:  # off = v4 itself; checked against Q5's v4 row, nothing to run
            continue
        plan.append((sid, confirm_method(cell, thr[sid]), options(sid, thr[sid], cell), {sample}))
    total, left = _execute(plan, CONFIRM_CSV, budget_min, max_runs)
    print(f"confirm: {total - left}/{total} units ok")
    return 0 if left == 0 else 3


# --- CPU: replay and select ---------------------------------------------------------------------


def audit_units() -> dict[tuple[str, int, str], dict[str, Any]]:
    """Per (scene, k, sample): the audit run's count, its pruning audit and v4's count before
    pruning (count + the entries the run itself pruned)."""
    from countonce.merge.visibility import PRUNE_REASON

    out = {}
    for r in _ok(AUDIT_CSV):
        res = json.loads((ROOT / r["run_dir"] / "result.json").read_text())
        audit = res["config"].get("pruning_audit", [])
        n_run_pruned = sum(a["reason"] == PRUNE_REASON for a in audit)
        out[(r["scene_id"], int(r["n_views"]), r["sample"])] = {
            "row": r,
            "count": int(res["count"]),
            "audit": audit,
            "n_v4": int(res["count"]) + n_run_pruned,
            "n_run_pruned": n_run_pruned,
            "n_detections": len(res["detections"]),
        }
    return out


def replay_rows(units: Mapping[tuple[str, int, str], Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for (sid, k, sample), u in sorted(units.items()):
        gt = float(u["row"]["gt"])
        for cell in grid_cells():
            pr = pruned_entries(u["audit"], cell)
            pred = u["n_v4"] - len(pr)
            rows.append(
                {
                    "scene_id": sid,
                    "n_views": k,
                    "sample": sample,
                    "cell": cell_name(cell),
                    "pred": pred,
                    "gt": gt,
                    "ape": abs(pred - gt) / gt,
                    "n_pruned": len(pr),
                    "n_singletons_judged": len(u["audit"]),
                    "n_v4": u["n_v4"],
                }
            )
    return rows


def cmd_select() -> int:
    q5sp = q5.spec()
    units = audit_units()
    n_exp = len(q5sp["scenes"]) * len(KS) * len(q5sp["samples"])
    if len(units) != n_exp:
        print(f"audit incomplete: {len(units)}/{n_exp} units")
        return 3
    rows = replay_rows(units)
    q5._write(OUT / "replay.csv", rows)
    samples = set(spec()["select"]["samples"])
    acc: dict[tuple[str, str], list[float]] = defaultdict(list)
    npr: dict[tuple[str, str], int] = defaultdict(int)
    for r in rows:
        if r["sample"] in samples:
            acc[(r["scene_id"], r["cell"])].append(r["ape"])
            npr[(r["scene_id"], r["cell"])] += r["n_pruned"]
    ape = {key: float(np.mean(v)) for key, v in acc.items()}
    cells = [cell_name(c) for c in grid_cells()]
    sel = select_cells(ape, npr, q5sp["scenes"], cells)
    out = [
        {
            "heldout_scene": h,
            "cell": v["cell"],
            "train_mape_selected": round(v["train_mape"][v["cell"]], 4),
            "train_mape_off": round(v["train_mape"]["off"], 4),
            "own_mape_selected": round(ape[(h, v["cell"])], 4),
            "own_mape_off": round(ape[(h, "off")], 4),
            **{f"train_mape_{c}": round(v["train_mape"][c], 4) for c in cells},
        }
        for h, v in sel.items()
    ]
    q5._write(OUT / "loso_cells.csv", out)
    CELLS_JSON.write_text(
        json.dumps(
            {
                "rule": spec()["select"]["rule"],
                "grid": cells,
                "selected": {h: v["cell"] for h, v in sel.items()},
            },
            indent=1,
        )
        + "\n"
    )
    for r in out:
        print({k: r[k] for k in list(r)[:6]})
    return 0


# --- CPU: report --------------------------------------------------------------------------------


def _semantics(scene_id: str, frame_path: Path) -> Path:
    """FruitNeRF synthetic fruit mask of a Pivot A frame (the frame is a symlink to the source)."""
    src = frame_path.resolve()
    return src.parent.parent / "semantics" / src.name


def unit_paths(scene_id: str, k: int, sample: str) -> list[Path]:
    """The selected photos of a unit, in pipeline order (frame id = index), as Q5's baselines."""
    from bench.sweep import dataset_scenes, scene_centers, select_views, view_samples
    from countonce.ingest.frames import list_images

    cfg = q5.scene_cfg([], OUT / "unused.csv")
    (scene,) = [x for x in dataset_scenes(cfg) if x["id"] == scene_id]
    seeds = dict(view_samples(cfg))
    paths = list_images(scene["dir"])
    centers = scene_centers(scene, len(paths))
    return list(
        select_views(paths, k, seeds[sample], cfg.seed, True, spread="all", centers=centers)
    )


def classify_drop(entry: Mapping[str, Any], comps: Sequence[np.ndarray]) -> str:
    """``on_fruit`` when the pruned box's centre lies on a true fruit component (Q3's rule,
    ``bench.detector_limited._on`` with r = 3), else ``off_fruit``."""
    from bench.detector_limited import _on

    x0, y0, x1, y1 = entry["box_xyxy"]
    cx, cy = int(round((x0 + x1) / 2)), int(round((y0 + y1) / 2))
    return "on_fruit" if any(_on(c, cx, cy) for c in comps) else "off_fruit"


def false_drops(
    units: Mapping[tuple[str, int, str], Mapping[str, Any]], sel: Mapping[str, str]
) -> list[dict[str, Any]]:
    from bench.detector_limited import components
    from bench.pivot_a_report import is_synth

    rows: list[dict[str, Any]] = []
    # (fruit mask path, row index, audit entry) for every pruned synthetic detection; classified
    # below grouped by mask, so at most one photo's full-resolution components are in RAM at once
    todo: dict[Path, list[tuple[int, Mapping[str, Any]]]] = defaultdict(list)
    for (sid, k, sample), u in sorted(units.items()):
        pr = pruned_entries(u["audit"], parse_cell(sel[sid]))
        row = {"scene_id": sid, "k": k, "sample": sample, "cell": sel[sid], "n_pruned": len(pr),
               "on_fruit": "", "off_fruit": ""}  # fmt: skip
        if is_synth(sid):
            row |= {"on_fruit": 0, "off_fruit": 0}
        if is_synth(sid) and pr:
            paths = unit_paths(sid, k, sample)
            run_dir = ROOT / u["row"]["run_dir"]
            for a in pr:
                fid = int(str(a["det_id"]).split(":")[0])
                # the run's own copy of frame ``fid`` names the photo; it must match the sampler
                (own,) = list((run_dir / "sanitized" / str(fid)).iterdir())
                if own.name != paths[fid].name:
                    raise SystemExit(f"frame order mismatch in {run_dir}: {own.name}")
                todo[_semantics(sid, paths[fid])].append((len(rows), a))
        rows.append(row)
    for mpath in sorted(todo):
        comps = components(mpath)
        for i, a in todo[mpath]:
            rows[i][classify_drop(a, comps)] += 1
        del comps
    return rows


def cmd_report() -> int:
    from bench.pivot_a_report import is_synth

    q5sp = q5.spec()
    sp = spec()
    units = audit_units()
    n_exp = len(q5sp["scenes"]) * len(KS) * len(q5sp["samples"])
    if len(units) != n_exp or not CELLS_JSON.exists():
        print(f"incomplete: {len(units)}/{n_exp} audit units, cells.json {CELLS_JSON.exists()}")
        return 3
    sel = json.loads(CELLS_JSON.read_text())["selected"]
    q5rows = _q5_rows()

    # identity checks: the run's own decisions replay exactly; v4's count equals Q5's v4 row
    acell = audit_cell()
    replay_ok = sum(
        {a["det_id"] for a in pruned_entries(u["audit"], acell)}
        == {a["det_id"] for a in u["audit"] if a["decision"] == "pruned"}
        for u in units.values()
    )
    v4_same = sum(
        u["n_v4"] == int(float(q5rows[(q5.V4, s, k, smp)]["pred"]))
        for (s, k, smp), u in units.items()
    )
    det_same = sum(
        u["n_detections"] == int(float(q5rows[("sum", s, k, smp)]["pred"]))
        for (s, k, smp), u in units.items()
    )
    # confirm: pipeline at the selected cell (even sample) equals the replayed count
    replayed = {
        (s, k, smp): u["n_v4"] - len(pruned_entries(u["audit"], parse_cell(sel[s])))
        for (s, k, smp), u in units.items()
    }
    csample = sp["confirm"]["sample"]
    conf = {(r["scene_id"], int(r["n_views"])): int(float(r["pred"])) for r in _ok(CONFIRM_CSV)}
    confirm_rows = []
    for s in q5sp["scenes"]:
        for k in KS:
            if sel[s] == "off":
                got = int(float(q5rows[(q5.V4, s, k, csample)]["pred"]))
                src = "q5_v4_row"
            else:
                got = conf.get((s, k), -1)
                src = "pipeline_rerun"
            confirm_rows.append(
                {"scene_id": s, "k": k, "cell": sel[s], "source": src, "pipeline": got,
                 "replay": replayed[(s, k, csample)], "equal": got == replayed[(s, k, csample)]}
            )  # fmt: skip
    n_conf_ok = sum(r["equal"] for r in confirm_rows)

    # scored rows: Q5's six methods + v7 on the same 144 units
    rows: list[dict[str, Any]] = []
    for (m, *_), r in q5rows.items():
        if m in sp["compare_with"]:
            rows.append({**r, "method": m})
    for (s, k, smp), u in units.items():
        rows.append(
            {"method": V7, "scene_id": s, "n_views": k, "sample": smp,
             "pred": replayed[(s, k, smp)], "gt": u["row"]["gt"], "cell": sel[s]}
        )  # fmt: skip
    allm = (V7, q5.V4, q5.V6, *q5.BASES)
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[r["method"]] += 1
    if any(counts[m] != n_exp for m in allm):
        print(f"rows per method not {n_exp}: {dict(counts)}")
        return 3
    sm = q5._scene_mean
    by_k: dict[int, dict[str, Any]] = {}
    for k in KS:
        by_k[k] = {
            "mape": {m: float(np.mean(list(sm(rows, m, k, q5._ape).values()))) for m in allm},
            "signed": {m: float(np.mean(list(sm(rows, m, k, q5._signed).values()))) for m in allm},
            "v7_vs": {b: q5.compare(rows, V7, b, k) for b in (q5.V4, q5.V6, *q5.BASES)},
        }
    mape = {k: by_k[k]["mape"] for k in KS}
    gate_desc = q5.gate_ga_part1({k: mape[k][V7] for k in KS}, {k: by_k[k]["v7_vs"] for k in KS})

    fd = false_drops(units, sel)
    fd_by_k = {}
    for k in KS:
        syn = [r for r in fd if r["k"] == k and is_synth(r["scene_id"])]
        real = [r for r in fd if r["k"] == k and not is_synth(r["scene_id"])]
        on = sum(int(r["on_fruit"]) for r in syn)
        off = sum(int(r["off_fruit"]) for r in syn)
        fd_by_k[k] = {
            "synthetic_pruned": on + off,
            "synthetic_on_fruit": on,
            "synthetic_off_fruit": off,
            "synthetic_on_fruit_frac": on / (on + off) if on + off else None,
            "real_pruned": sum(int(r["n_pruned"]) for r in real),
            "n_units_synthetic": len(syn),
            "n_units_real": len(real),
        }

    a_ok = (
        mape[10][V7] < mape[10][q5.V4]
        and mape[20][V7] < mape[20][q5.V4]
        and by_k[20]["v7_vs"][q5.V4]["ci95"][0] > 0
    )
    b_ok = all(mape[k][V7] <= mape[k][q5.V4] + 0.02 for k in (3, 5))
    frac20 = fd_by_k[20]["synthetic_on_fruit_frac"]
    c_ok = frac20 is None or frac20 <= 0.5
    adoption = {"a": a_ok, "b": b_ok, "c": c_ok, "adopted": a_ok and b_ok and c_ok}

    per_tree = []
    for s in q5sp["scenes"]:
        gt = next(float(r["gt"]) for r in rows if r["scene_id"] == s)
        for k in KS:
            per_tree.append(
                {"scene_id": s, "gt": gt, "cell": sel[s], "k": k}
                | {f"mape_{m}": round(sm(rows, m, k, q5._ape)[s], 4) for m in allm}
                | {
                    "n_pruned": sum(
                        int(r["n_pruned"]) for r in fd if r["scene_id"] == s and r["k"] == k
                    )
                }  # fmt: skip
            )
    before_after = []
    for k in KS:
        row: dict[str, Any] = {"k": k}
        for m in allm:
            row[f"mape_{m}"] = round(mape[k][m], 4)
        for b in (q5.V4, q5.V6, "sum", "max"):
            c = by_k[k]["v7_vs"][b]
            row[f"v7_vs_{b}_adv"] = round(c["mean_advantage"], 4)
            row[f"v7_vs_{b}_scenes_better"] = c["scenes_a_better"]
            row[f"v7_vs_{b}_ci95_lo"] = round(c["ci95"][0], 4)
            row[f"v7_vs_{b}_ci95_hi"] = round(c["ci95"][1], 4)
        row |= {f"fd_{key}": v for key, v in fd_by_k[k].items()}
        before_after.append(row)
    cost = []
    for k in KS:
        sub = [u["row"] for (s, kk, smp), u in units.items() if kk == k]
        tm = [json.loads(r["timings_json"]) for r in sub if r.get("timings_json")]
        q5sub = [r for (m, s, kk, smp), r in q5rows.items() if m == q5.V4 and kk == k]
        q5tm = [json.loads(r["timings_json"]) for r in q5sub if r.get("timings_json")]
        cost.append(
            {
                "k": k,
                "n_runs": len(sub),
                "v7_associate_s_per_tree": round(float(np.mean([t["associate"] for t in tm])), 1),
                "v4_associate_s_per_tree": round(float(np.mean([t["associate"] for t in q5tm])), 1),
                "v7_pipeline_s_per_tree": round(float(np.mean([t["total"] for t in tm])), 1),
                "singletons_judged_per_tree": round(
                    float(
                        np.mean([len(u["audit"]) for (s, kk, smp), u in units.items() if kk == k])
                    ),
                    1,  # fmt: skip
                ),
            }
        )
    sel_counts: dict[str, int] = defaultdict(int)
    for c in sel.values():
        sel_counts[c] += 1
    finding = {
        "protocol": sp["protocol"],
        "selected_cells": sel,
        "selected_cell_counts": dict(sel_counts),
        "checks": {
            "audit_units": f"{len(units)}/{n_exp}",
            "replay_equals_run_decisions": f"{replay_ok}/{len(units)}",
            "v4_count_equals_q5_v4": f"{v4_same}/{len(units)}",
            "detections_equal_q5_sum": f"{det_same}/{len(units)}",
            "confirm_equals_replay": f"{n_conf_ok}/{len(confirm_rows)}",
        },
        "by_k": {str(k): v for k, v in by_k.items()},
        "false_drops": {str(k): v for k, v in fd_by_k.items()},
        "pooled_mape": {m: float(np.mean([mape[k][m] for k in KS])) for m in allm},
        "gate_ga_part1_descriptive_only": gate_desc,
        "adoption": adoption,
        "decision": (
            "v7 adopted as an opt-in variant (v4 stays the default)"
            if adoption["adopted"]
            else "v7 not adopted"
        ),  # fmt: skip
        "gate_note": "v7 is tuned on the nine Pivot A scenes; it is never recorded as passing "
        "Gate G-A part 1. The part 1 checks above are descriptive only.",
    }
    q5._write(OUT / "per_tree.csv", per_tree)
    q5._write(OUT / "before_after.csv", before_after)
    q5._write(OUT / "false_drops.csv", fd)
    q5._write(OUT / "confirm.csv", confirm_rows)
    q5._write(OUT / "cost.csv", cost)
    q5._write(
        OUT / "sweep.csv",
        [{k: r.get(k, "") for k in ("method", "scene_id", "n_views", "sample", "pred", "gt")}
         for r in rows],
    )  # fmt: skip
    (OUT / "finding.json").write_text(json.dumps(finding, indent=1, default=float) + "\n")
    _figure(mape)
    print(json.dumps({k: finding[k] for k in ("checks", "adoption", "decision")}, indent=1))
    for r in before_after:
        print(r)
    return 0


def _figure(mape: Mapping[int, Mapping[str, float]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {
        V7: ("o-", "#2a9d8f", "v7 = v4 + singleton pruning"),
        q5.V4: ("o--", "#4a6fa5", "CountOnce v4"),
        q5.V6: ("s--", "#7a5195", "v6 (not adopted)"),
        "max": ("^-", "#c0504d", "Max per photo"),
        "sum": ("v-", "#e09f3e", "Sum"),
        "tracking": ("x:", "#2e8b57", "Tracking"),
    }
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for m, (fmt, col, label) in style.items():
        ax.plot(KS, [100 * mape[k][m] for k in KS], fmt, color=col, label=label)
    ax.set_xlabel("photos (k)")
    ax.set_ylabel("MAPE over 9 scenes (%)")
    ax.set_xticks(KS)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("Pivot A Q9: v7 singleton pruning, LOSO cell, Q5 detections", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "pivot_a_v7_error_vs_k.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.pivot_a_v7", description=__doc__)
    ap.add_argument("stage", choices=["audit", "select", "confirm", "report"])
    ap.add_argument("--budget-min", type=float, default=8.0)
    ap.add_argument("--max-runs", type=int, default=None)
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "audit":
        return cmd_audit(a.budget_min, a.max_runs)
    if a.stage == "select":
        return cmd_select()
    if a.stage == "confirm":
        return cmd_confirm(a.budget_min, a.max_runs)
    return cmd_report()


if __name__ == "__main__":
    sys.exit(main())
