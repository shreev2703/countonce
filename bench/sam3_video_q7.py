"""Q7: SAM 3 video tracking baseline on the Pivot A photo sequences (protocol ``sam3_video_q7``).

Pre-registered in docs/REPORT.md "Pre-registration: Q7 SAM 3 video tracking baseline"; protocol
parameters in ``configs/sam3_video_q7.yaml``. SAM 3's video mode (frozen checkpoint defaults,
one noun phrase per scene) tracks the fruit through the same ordered photos that Q5's methods
counted, and the count is the number of distinct track ids (``bench.baselines.sam3_video``). It is
a baseline row next to Q5's v4, v6, Sum, Max, Median and Tracking. It is never the CountOnce
method, and no gate depends on it. Stages::

    .venv/bin/python -m countonce.gpu_lock run --wait --label q7 -- \\
        .venv/bin/python -m bench.sam3_video_q7 run-isolated --budget-s 560   # repeat until done
    .venv/bin/python -m bench.sam3_video_q7 report                   # CPU: tables and finding

Units are the Q5 units on the ``even`` view sample: nine scenes x k = 3, 5, 10, 20. Frames are
Q5's sanitized copies (``results/pivot_a_q5/sanitized``), picked by Q5's own view selection.
``run`` goes through the units in order of increasing k and starts one only if it fits the call's
budget, so each call stays one foreground command. A unit past ``unit_cap_s`` is ``timeout``. A
CUDA out-of-memory is ``oom``. Both are final failures: never imputed, never rerun. Any other
exception is ``error`` and is retried on the next call, because it means a bug.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "sam3_video_q7.yaml"
OUT = ROOT / "results" / "sam3_video"
RUNS_CSV = OUT / "runs.csv"
Q5_SWEEP = ROOT / "results" / "pivot_a_q5" / "sweep.csv"
KS = (3, 5, 10, 20)
METHOD = "sam3_video"
FINAL = ("ok", "oom", "timeout")  # statuses never rerun
# rough upper run times (s) per k, only to decide whether a unit fits the rest of a call's budget
EST_S = {3: 90.0, 5: 150.0, 10: 330.0, 20: 510.0}
FIELDS = [
    "unit",
    "scene_id",
    "n_views",
    "sample",
    "status",
    "pred",
    "gt",
    "prompt",
    "n_ids_ever",
    "n_hotstart_removed",
    "max_live_tracks",
    "seconds",
    "sec_per_frame",
    "peak_vram_mb",
    "frames",
    "model_version",
    "error",
    "git_commit",
    "timestamp_utc",
]

Row = Mapping[str, Any]


def spec() -> dict[str, Any]:
    return dict(yaml.safe_load(CFG.read_text()))


def unit_id(scene_id: str, k: int, sample: str) -> str:
    return f"{scene_id}|k{k}|{sample}"


def read_rows(path: Path = RUNS_CSV) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def append_row(row: Mapping[str, Any], path: Path = RUNS_CSV) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})
        f.flush()
        os.fsync(f.fileno())


def latest_by_unit(rows: Sequence[Row]) -> dict[str, Row]:
    """Last row per unit (an ``error`` row can be followed by a final one on a later call)."""
    out: dict[str, Row] = {}
    for r in rows:
        out[r["unit"]] = r
    return out


def pending(units: Sequence[Mapping[str, Any]], rows: Sequence[Row]) -> list[Mapping[str, Any]]:
    """Units without a final status, in order of increasing k, then scene order."""
    done = {u for u, r in latest_by_unit(rows).items() if r["status"] in FINAL}
    todo = [u for u in units if u["unit"] not in done]
    return sorted(todo, key=lambda u: (int(u["k"]), u["order"]))


def est_s(k: int, rows: Sequence[Row]) -> float:
    """Expected seconds for a unit at k: 1.5x the slowest finished unit at k, else ``EST_S[k]``.

    Scheduling only (which units start in this call); it never changes a count.
    """
    seen = [float(r["seconds"]) for r in rows if r["status"] == "ok" and int(r["n_views"]) == k]
    return 1.5 * max(seen) + 15.0 if seen else EST_S[k]


def fits(k: int, elapsed: float, budget_s: float, cap_s: float, est: float | None = None) -> bool:
    return elapsed + min(EST_S[k] if est is None else est, cap_s) <= budget_s


UNITS_CACHE = OUT / "units.json"


def units() -> list[dict[str, Any]]:
    """:func:`build_units`, cached in ``units.json`` keyed on the config's bytes.

    Building the list scans the datasets (about 30 s), and every child process of
    ``run-isolated`` needs it again before its unit starts.
    """
    import hashlib

    key = hashlib.sha256(CFG.read_bytes()).hexdigest()
    if UNITS_CACHE.exists():
        cached = json.loads(UNITS_CACHE.read_text())
        if cached.get("config_sha256") == key:
            return [u | {"paths": [Path(p) for p in u["paths"]]} for u in cached["units"]]
    out = build_units()
    UNITS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    UNITS_CACHE.write_text(
        json.dumps(
            {
                "config_sha256": key,
                "units": [u | {"paths": [str(p) for p in u["paths"]]} for u in out],
            },
            indent=1,
        )
        + "\n"
    )
    return out


def build_units() -> list[dict[str, Any]]:
    """The Q5 units on the registered samples: scene, k, prompt, gt and the exact frame paths."""
    from bench.pivot_a_q5 import scene_cfg
    from bench.sweep import build_jobs, dataset_scenes, scene_centers, select_views, view_samples
    from countonce.ingest.frames import list_images

    sp = spec()
    sanitized = ROOT / sp["frames_from"]
    cfg = scene_cfg(
        [{"name": METHOD, "kind": "baseline", "baseline": "sum", "config": {}}],
        OUT / "_units.csv",
    )
    seeds = dict(view_samples(cfg))
    scenes = {s["id"]: s for s in dataset_scenes(cfg)}
    out: list[dict[str, Any]] = []
    for order, sid in enumerate(sp["scenes"]):
        scene = scenes[sid]
        all_paths = list_images(scene["dir"])
        centers = scene_centers(scene, len(all_paths))
        prompt = scene["gt"].get(cfg.prompt_key, cfg.prompt)
        for job in build_jobs(cfg, [scene]):
            k = job.n_views
            if k is None or job.sample not in sp["samples"] or k not in sp["views"]:
                continue
            raw = select_views(
                all_paths, k, seeds[job.sample], cfg.seed, job.ordered,
                spread=job.spread, centers=centers,
            )  # fmt: skip
            paths = [sanitized / sid / p.name for p in raw]
            missing = [str(p) for p in paths if not p.exists()]
            if missing:
                raise FileNotFoundError(f"Q5 sanitized frames missing: {missing[:3]}")
            out.append(
                {
                    "unit": unit_id(sid, k, job.sample),
                    "scene_id": sid,
                    "k": k,
                    "sample": job.sample,
                    "prompt": prompt,
                    "gt": float(scene["gt"]["count"]),
                    "paths": paths,
                    "order": order,
                }
            )
    return out


@contextmanager
def unit_alarm(cap_s: float) -> Iterator[None]:
    """Raise ``UnitTimeout`` in the main thread once ``cap_s`` seconds of wall clock have passed.

    ``count(deadline_s=...)`` only checks between frames, and one frame with 250+ live tracks can
    take a minute. The alarm enforces the registered cap within a frame, so a unit can never run
    past the outer command's time limit without leaving a row.
    """
    import signal

    from bench.baselines.sam3_video import UnitTimeout

    def _raise(signum: int, frame: Any) -> None:
        raise UnitTimeout(f"over {cap_s:g} s (alarm)")

    old = signal.signal(signal.SIGALRM, _raise)
    signal.setitimer(signal.ITIMER_REAL, cap_s)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def cmd_run(budget_s: float, max_units: int | None, only: str | None = None) -> int:
    import torch

    from bench.baselines.sam3_video import Sam3VideoCounter, UnitTimeout

    t_start = time.perf_counter()
    sp = spec()
    cap = float(sp["unit_cap_s"])
    todo = pending(units(), read_rows())
    if only is not None:
        todo = [u for u in todo if u["unit"] == only]
    print(f"q7: {len(todo)} units pending", flush=True)
    if not todo:
        return 0
    m = sp["model"]
    counter = Sam3VideoCounter(model_id=m["id"], dtype=m["dtype"], max_side=int(m["max_side"]))
    counter._load()
    version, commit = counter.version, _git_commit()
    meta = OUT / "model.json"
    if not meta.exists():
        meta.write_text(
            json.dumps(
                {
                    "version": version,
                    "config": counter.config(),
                    "tracker_config": counter.tracker_config(),
                    "torch": torch.__version__,
                    "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                },
                indent=1,
            )
            + "\n"
        )
    ran = 0
    for u in todo:
        if max_units is not None and ran >= max_units:
            break
        elapsed = time.perf_counter() - t_start
        if not fits(u["k"], elapsed, budget_s, cap, est_s(u["k"], read_rows())):
            print(f"q7: budget reached before {u['unit']} ({elapsed:.0f} s used)", flush=True)
            break
        row: dict[str, Any] = {
            "unit": u["unit"],
            "scene_id": u["scene_id"],
            "n_views": u["k"],
            "sample": u["sample"],
            "gt": u["gt"],
            "prompt": u["prompt"],
            "frames": ";".join(p.name for p in u["paths"]),
            "model_version": version,
            "git_commit": commit,
        }
        t0 = time.perf_counter()
        try:
            with unit_alarm(cap):
                res = counter.count(u["paths"], u["prompt"], deadline_s=cap)
            row |= {
                "status": "ok",
                "pred": res.count,
                "n_ids_ever": res.n_ids_ever,
                "n_hotstart_removed": res.n_hotstart_removed,
                "max_live_tracks": res.extra.get("max_live_tracks", ""),
                "seconds": round(res.seconds, 2),
                "sec_per_frame": round(res.seconds / u["k"], 2),
                "peak_vram_mb": round(res.peak_vram_mb, 1) if res.peak_vram_mb else "",
            }
        except UnitTimeout as e:
            row |= {"status": "timeout", "error": str(e)}
        except torch.OutOfMemoryError as e:
            row |= {"status": "oom", "error": str(e).splitlines()[0][:300]}
        except Exception as e:  # a bug, not a property of the baseline: retried next call
            msg = f"{type(e).__name__}: {e}"
            row |= {"status": "oom" if is_oom(msg) else "error", "error": msg[:300]}
        if row["status"] != "ok":
            row["seconds"] = round(time.perf_counter() - t0, 2)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        row["timestamp_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
        append_row(row)
        ran += 1
        print(
            f"q7: {u['unit']} {row['status']} pred={row.get('pred', '')} gt={u['gt']:g} "
            f"{row['seconds']} s",
            flush=True,
        )
    left = len(pending(units(), read_rows()))
    print(f"q7: ran {ran} this call, {left} pending", flush=True)
    return 0 if left == 0 else 1


LOAD_S = 30.0  # model load in a fresh child process


def is_oom(text: str) -> bool:
    """CUDA out of memory, from the caching allocator or from the driver (``AcceleratorError``)."""
    t = text.lower()
    return "out of memory" in t or "cudaerrormemoryallocation" in t


def classify_child(output: str, timed_out: bool) -> str:
    """Status for a unit whose child process ended without writing a row."""
    if is_oom(output):  # an aborting child can hang after printing the OOM; it is still an OOM
        return "oom"
    return "timeout" if timed_out else "error"


def cmd_run_isolated(budget_s: float, max_units: int | None) -> int:
    """Each unit in its own child process (``run --only``), so a hard abort still leaves a row.

    A CUDA driver out-of-memory can abort the process while tensors are freed, before the
    in-process handler writes its row (synth_apple k = 20, first attempt). Here the parent waits
    for the child, and if the child wrote no row it records ``oom`` (out-of-memory text in the
    child's output) or ``timeout`` (child still running ``LOAD_S`` + 30 s past the cap; killed).
    Anything else is ``error`` and is retried.
    """
    t_start = time.perf_counter()
    sp = spec()
    cap = float(sp["unit_cap_s"])
    all_units = units()
    ran = 0
    for u in pending(all_units, read_rows()):
        if max_units is not None and ran >= max_units:
            break
        elapsed = time.perf_counter() - t_start
        rows = read_rows()
        if not fits(u["k"], elapsed + LOAD_S, budget_s, cap, est_s(u["k"], rows)):
            print(f"q7: budget reached before {u['unit']} ({elapsed:.0f} s used)", flush=True)
            break
        n_before = len(rows)
        t0 = time.perf_counter()
        cmd = [sys.executable, "-m", "bench.sam3_video_q7", "run", "--only", u["unit"],
               "--budget-s", str(cap + LOAD_S + 60)]  # fmt: skip
        timed_out = False
        try:
            proc = subprocess.run(
                cmd, cwd=ROOT, capture_output=True, text=True, timeout=cap + LOAD_S + 30
            )
            output = proc.stdout + proc.stderr
        except subprocess.TimeoutExpired as e:
            timed_out = True
            output = "".join(  # always bytes here, even with text=True
                b.decode(errors="replace") if isinstance(b, bytes) else (b or "")
                for b in (e.stdout, e.stderr)
            )
        for line in output.splitlines():
            if line.startswith("q7: ") and u["unit"] in line:
                print(line, flush=True)
        new = [r for r in read_rows()[n_before:] if r["unit"] == u["unit"]]
        if not new:
            status = classify_child(output, timed_out)
            hits = [ln.strip() for ln in output.splitlines() if is_oom(ln) or "Error" in ln]
            tail = " | ".join(dict.fromkeys(hits))[:300]
            append_row(
                {
                    "unit": u["unit"],
                    "scene_id": u["scene_id"],
                    "n_views": u["k"],
                    "sample": u["sample"],
                    "gt": u["gt"],
                    "prompt": u["prompt"],
                    "frames": ";".join(p.name for p in u["paths"]),
                    "status": status,
                    "seconds": round(time.perf_counter() - t0, 2),
                    "error": f"child process ended without a row: {tail}",
                    "git_commit": _git_commit(),
                    "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                }
            )
            print(f"q7: {u['unit']} {status} (recorded by the parent)", flush=True)
        ran += 1
    left = len(pending(all_units, read_rows()))
    print(f"q7: ran {ran} this call, {left} pending", flush=True)
    return 0 if left == 0 else 1


# --- CPU stage: report --------------------------------------------------------------------------


def _ape(pred: float, gt: float) -> float:
    return abs(pred - gt) / gt


def q5_rows(samples: Sequence[str]) -> dict[tuple[str, str, int], float]:
    """APE of each Q5 method per (method, scene, k) on the given view samples (mean if several)."""
    acc: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for r in read_rows(Q5_SWEEP):
        if r["status"] == "ok" and r["sample"] in samples:
            acc[(r["method"], r["scene_id"], int(r["n_views"]))].append(
                _ape(float(r["pred"]), float(r["gt"]))
            )
    return {key: float(np.mean(v)) for key, v in acc.items()}


def paired(
    a: Mapping[str, float], b: Mapping[str, float], n_boot: int, seed: int
) -> dict[str, Any]:
    """Per-scene APE(b) - APE(a) on the scenes both have (positive = ``a`` better)."""
    from bench.pivot_a_report import scene_bootstrap_ci
    from bench.pivot_a_v4_report import wilcoxon_p

    scenes = sorted(set(a) & set(b))
    if not scenes:
        return {"n_scenes": 0}
    d = [b[s] - a[s] for s in scenes]
    lo, hi = scene_bootstrap_ci(d, n_boot=n_boot, seed=seed)
    return {
        "mean_advantage": float(np.mean(d)),
        "ci95": [lo, hi],
        "wilcoxon_p": wilcoxon_p(d) if len(d) >= 2 else None,
        "scenes_a_better": int(sum(x > 0 for x in d)),
        "n_scenes": len(scenes),
    }


def cmd_report() -> int:
    sp = spec()
    all_units = units()
    latest = latest_by_unit(read_rows())
    missing = [u["unit"] for u in all_units if latest.get(u["unit"], {}).get("status") not in FINAL]
    if missing:
        print(f"incomplete: {len(missing)} units without a final status: {missing[:5]}")
        return 3
    q5 = q5_rows(sp["samples"])
    q5_all = q5_rows(["random0", "random1", "random2", "even"])
    others = list(sp["compare_with"])
    bs = sp["bootstrap"]
    per_unit, by_k = [], {}
    status_counts: dict[str, int] = defaultdict(int)
    for u in all_units:
        r = latest[u["unit"]]
        status_counts[r["status"]] += 1
        row: dict[str, Any] = {
            "scene_id": u["scene_id"],
            "k": u["k"],
            "sample": u["sample"],
            "gt": u["gt"],
            "status": r["status"],
            "pred_sam3_video": r["pred"],
            "ape_sam3_video": round(_ape(float(r["pred"]), u["gt"]), 4)
            if r["status"] == "ok"
            else "",
            "n_ids_ever": r["n_ids_ever"],
            "max_live_tracks": r["max_live_tracks"],
            "seconds": r["seconds"],
            "peak_vram_mb": r["peak_vram_mb"],
        }
        for m in others:
            v = q5.get((m, u["scene_id"], u["k"]))
            row[f"ape_{m}"] = "" if v is None else round(v, 4)
        per_unit.append(row)
    for k in KS:
        rows_k = [r for r in per_unit if r["k"] == k]
        ok = {r["scene_id"]: float(r["ape_sam3_video"]) for r in rows_k if r["status"] == "ok"}
        signed = [
            (float(r["pred_sam3_video"]) - r["gt"]) / r["gt"] for r in rows_k if r["status"] == "ok"
        ]
        meth = {m: {s: q5[(m, s, k)] for s in ok if (m, s, k) in q5} for m in others}
        by_k[str(k)] = {
            "n_units": len(rows_k),
            "status": {s: sum(r["status"] == s for r in rows_k) for s in FINAL},
            "scenes_ok": sorted(ok),
            "mape_matched": {METHOD: float(np.mean(list(ok.values()))) if ok else None}
            | {m: float(np.mean(list(v.values()))) if v else None for m, v in meth.items()},
            "signed_sam3_video": float(np.mean(signed)) if signed else None,
            "mape_all9_even": {
                m: float(np.mean([q5[(m, s, k)] for s in sp["scenes"] if (m, s, k) in q5]))
                for m in others
            },
            "mape_all9_q5_four_samples": {
                m: float(np.mean([q5_all[(m, s, k)] for s in sp["scenes"] if (m, s, k) in q5_all]))
                for m in others
            },
            "v4_vs_sam3_video": paired(meth["co_v4_vggt"], ok, bs["n"], bs["seed"]),
            "tracking_vs_sam3_video": paired(meth["tracking"], ok, bs["n"], bs["seed"]),
            "max_vs_sam3_video": paired(meth["max"], ok, bs["n"], bs["seed"]),
        }
    ok_rows = [r for r in per_unit if r["status"] == "ok"]
    cost = []
    for k in KS:
        sub = [r for r in ok_rows if r["k"] == k]
        cost.append(
            {
                "k": k,
                "n_ok": len(sub),
                "seconds_mean": round(float(np.mean([float(r["seconds"]) for r in sub])), 1)
                if sub
                else "",
                "sec_per_frame_mean": round(
                    float(np.mean([float(r["seconds"]) / k for r in sub])), 2
                )
                if sub
                else "",
                "peak_vram_mb_max": round(max(float(r["peak_vram_mb"]) for r in sub), 1)
                if sub and all(r["peak_vram_mb"] for r in sub)
                else "",
                "max_live_tracks_max": max(int(r["max_live_tracks"]) for r in sub) if sub else "",
            }
        )
    summary = []
    for k in KS:
        b: dict[str, Any] = by_k[str(k)]
        row = {"k": k, "n_ok": b["status"]["ok"], "n_oom": b["status"]["oom"]}
        row["n_timeout"] = b["status"]["timeout"]
        for m, v in b["mape_matched"].items():
            row[f"mape_{m}"] = "" if v is None else round(v, 4)
        summary.append(row)
    model = json.loads((OUT / "model.json").read_text()) if (OUT / "model.json").exists() else {}
    finding = {
        "protocol": sp["protocol"],
        "role": "baseline row only; not the CountOnce method; no gate depends on it",
        "model": model,
        "units": len(all_units),
        "status_counts": dict(status_counts),
        "by_k": by_k,
        "countvid": "not run: no CountVid code or weights in this environment",
    }
    _write(OUT / "per_unit.csv", per_unit)
    _write(OUT / "summary.csv", summary)
    _write(OUT / "cost.csv", cost)
    (OUT / "finding.json").write_text(json.dumps(finding, indent=1, default=float) + "\n")
    _figure(by_k)
    print(json.dumps({"status_counts": finding["status_counts"]}, indent=1))
    for r in summary:
        print(r)
    return 0


def _write(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _figure(by_k: Mapping[str, Mapping[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {
        METHOD: ("D-", "#d1495b", "SAM 3 video tracks (baseline)"),
        "co_v4_vggt": ("o-", "#4a6fa5", "CountOnce v4"),
        "tracking": ("x:", "#2e8b57", "Tracking (ByteTrack)"),
        "max": ("^-", "#c0504d", "Max per photo"),
    }
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for m, (fmt, col, label) in style.items():
        ks = [k for k in KS if by_k[str(k)]["mape_matched"].get(m) is not None]
        ax.plot(
            ks, [100 * by_k[str(k)]["mape_matched"][m] for k in ks], fmt, color=col, label=label
        )
    ax.set_xlabel("photos (k)")
    ax.set_ylabel("MAPE, scenes where SAM 3 finished (%)")
    ax.set_xticks(KS)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("Q7: SAM 3 video tracking vs Q5 rows, even view sample", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "sam3_video_error_vs_k.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.sam3_video_q7", description=__doc__)
    ap.add_argument("stage", choices=["units", "run", "run-isolated", "report"])
    ap.add_argument("--budget-s", type=float, default=570.0)
    ap.add_argument("--max-units", type=int, default=None)
    ap.add_argument("--only", default=None, help="run just this unit id (used by run-isolated)")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "units":
        for u in units():
            print(u["unit"], u["prompt"], u["gt"], [p.name for p in u["paths"]])
        return 0
    if a.stage == "run":
        return cmd_run(a.budget_s, a.max_units, a.only)
    if a.stage == "run-isolated":
        return cmd_run_isolated(a.budget_s, a.max_units)
    return cmd_report()


if __name__ == "__main__":
    sys.exit(main())
