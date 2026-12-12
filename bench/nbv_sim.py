"""A7 next-best-view simulation on SparseCount-Synth val/test (protocol: docs/NBV_PROTOCOL.md).

    python -m bench.nbv_sim [--scenes N] [--out results/nbv]

Writes per-run rows, per-(strategy,k) summary with scene-bootstrap CIs, paired guided-random
differences, and a per-domain table. CPU only.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np

from bench.stats import bootstrap_ci, paired_bootstrap
from countonce import nbv
from countonce.uncertainty import camera_centers, triangulation_angle_deg
from synth.render_cpu import render_view
from synth.sparsecount import build_scene, cell_of, load_config, make_cameras, read_manifest

ROOT = Path(__file__).resolve().parent.parent
SEEDS = (0, 1, 2)
K0, K_MAX = 3, 8
MIN_PIXELS = 4
P_DET = 0.9
POS_SIGMA_FRAC = 0.05
RHO_FRAC = 0.35
STRATEGIES = ("guided", "random")
ESTIMATORS = ("coverage", "triangulation")
PRIMARY = ("coverage", 5)


def _ext(cam: Any) -> np.ndarray:
    return np.hstack([cam.R, np.asarray(cam.t).reshape(3, 1)])


def _estimator_count(
    views: dict[int, list[int]], centers: np.ndarray, pos: dict[int, np.ndarray], rng: Any
) -> tuple[int, int]:
    cov = len(views)
    tri = 0
    for tid, vs in views.items():
        if len(vs) == 1:
            p = 0.6
        else:
            ang = triangulation_angle_deg(list(pos[tid]), centers[vs]) or 0.0
            p = 0.85 if ang < 5.0 else 0.97
        tri += int(rng.random() < p)
    return cov, tri


def run_scene(
    row: dict[str, str], seed: int, strategy: str, cfg: dict[str, Any]
) -> list[dict[str, Any]]:
    spec = build_scene(cell_of(row), int(row["seed"]), cfg)
    arc = make_cameras(spec, cfg)
    n_arc = len(arc)
    cams = [arc[(seed + i) % n_arc] for i in range(K0)]
    look_at = np.asarray(arc[0].target, float)
    fov = float(arc[0].fov_deg)
    res = int(cfg["resolution"])
    targets = set(spec.target_ids)
    centers_true = {i.id: np.asarray(i.center, float) for i in spec.instances if i.id in targets}
    non_occ = list(spec.instances)
    sigma = POS_SIGMA_FRAC * spec.extent
    # the noise stream is shared by guided and random: seeded by (scene, seed) only
    det_rng = np.random.default_rng([int(row["seed"]), seed, 1])
    pol_rng = np.random.default_rng([int(row["seed"]), seed, 2])
    cnt_rng_seed = [int(row["seed"]), seed, 3]

    views: dict[int, list[int]] = {}
    obs: dict[int, list[np.ndarray]] = {}

    def observe(cam: Any, vi: int) -> None:
        out = render_view(non_occ, cam, spec.lighting, res, res, shadows=False)
        ids, n = np.unique(out.ids, return_counts=True)
        for tid, npx in zip(ids.tolist(), n.tolist(), strict=True):
            if tid in targets and npx >= MIN_PIXELS and det_rng.random() < P_DET:
                views.setdefault(tid, []).append(vi)
                obs.setdefault(tid, []).append(centers_true[tid] + det_rng.normal(0, sigma, 3))

    for vi, c in enumerate(cams):
        observe(c, vi)

    used: list[nbv.Candidate] = []
    rows: list[dict[str, Any]] = []
    n_true = len(targets)
    for k in range(K0, K_MAX + 1):
        centers = camera_centers(np.stack([_ext(c) for c in cams]))
        pos = {t: np.mean(v, axis=0) for t, v in obs.items()}
        rows_k = _estimator_count(views, centers, pos, np.random.default_rng(cnt_rng_seed + [k]))
        for est, cnt in zip(ESTIMATORS, rows_k, strict=True):
            rows.append(
                {
                    "scene_id": row["scene_id"],
                    "split": row["split"],
                    "domain": row["domain"],
                    "seed": seed,
                    "strategy": strategy,
                    "estimator": est,
                    "k": k,
                    "truth": n_true,
                    "count": cnt,
                    "n_seen": len(views),
                    "abs_pct_err": abs(cnt - n_true) / n_true,
                    "signed_pct_err": (cnt - n_true) / n_true,
                }
            )
        if k == K_MAX:
            break
        # choose the next view
        ids = sorted(pos)
        xyz = np.array([pos[t] for t in ids]).reshape(-1, 3)
        cands = [c for c in nbv.candidate_ring(centers, look_at) if c not in set(used)]
        if strategy == "guided" and len(ids) > 0:
            d = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
            np.fill_diagonal(d, np.inf)
            rho = RHO_FRAC * float(np.median(d.min(axis=1))) if len(ids) > 1 else 0.1
            sets = [views[t] for t in ids]
            sc = [nbv.score_candidate(c, xyz, sets, centers, rho, fov, P_DET) for c in cands]
            cand = cands[int(np.argmax(sc))]
        else:  # random policy (also the guided fallback before anything is detected)
            cand = cands[int(pol_rng.integers(len(cands)))]
        used.append(cand)
        from synth.render_cpu import Camera

        cam = Camera(np.asarray(cand.center), np.asarray(cand.target), fov)
        cams.append(cam)
        observe(cam, len(cams) - 1)
    return rows


def summarize(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Per-(strategy, estimator, k) mean with CI; paired guided - random; per-domain."""
    import collections

    per_scene: dict[tuple[Any, ...], dict[str, list[float]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    dom: dict[str, str] = {}
    for r in rows:
        key = (r["strategy"], r["estimator"], r["k"])
        per_scene[key][r["scene_id"]].append(r["abs_pct_err"])
        dom[r["scene_id"]] = r["domain"]
    scene_mean = {k: {s: float(np.mean(v)) for s, v in d.items()} for k, d in per_scene.items()}
    summ, paired, bydom = [], [], []
    for (strat, est, k), d in sorted(scene_mean.items()):
        ci = bootstrap_ci(list(d.values()), seed=0)
        summ.append(
            {"strategy": strat, "estimator": est, "k": k, "n_scenes": ci.n,
             "mape": ci.estimate, "ci_low": ci.low, "ci_high": ci.high}
        )  # fmt: skip
    for est in ESTIMATORS:
        for k in range(K0, K_MAX + 1):
            g, r_ = scene_mean[("guided", est, k)], scene_mean[("random", est, k)]
            ids = sorted(g)
            diff, lo, hi, p = paired_bootstrap([g[i] for i in ids], [r_[i] for i in ids], seed=0)
            paired.append(
                {"estimator": est, "k": k, "n_scenes": len(ids), "diff_guided_minus_random": diff,
                 "ci_low": lo, "ci_high": hi, "p_bootstrap": p}
            )  # fmt: skip
    for est in ESTIMATORS:
        for k in (5, K_MAX):
            for domain in sorted(set(dom.values())):
                ids = sorted(s for s in scene_mean[("guided", est, k)] if dom[s] == domain)
                gl = [scene_mean[("guided", est, k)][i] for i in ids]
                rl = [scene_mean[("random", est, k)][i] for i in ids]
                bydom.append(
                    {"estimator": est, "k": k, "domain": domain, "n_scenes": len(ids),
                     "guided_mape": float(np.mean(gl)), "random_mape": float(np.mean(rl)),
                     "diff": float(np.mean(gl) - np.mean(rl))}
                )  # fmt: skip
    return summ, paired, bydom


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def figure(summ: list[dict[str, Any]], paired: list[dict[str, Any]], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    colors = {"guided": "#1b6ca8", "random": "#c8553d"}
    for ax, est in zip(axes, ESTIMATORS, strict=True):
        for strat in STRATEGIES:
            pts = sorted((r for r in summ if r["strategy"] == strat and r["estimator"] == est),
                         key=lambda r: r["k"])  # fmt: skip
            ks = [r["k"] for r in pts]
            ax.plot(ks, [100 * r["mape"] for r in pts], "-o", color=colors[strat], label=strat)
            ax.fill_between(ks, [100 * r["ci_low"] for r in pts], [100 * r["ci_high"] for r in pts],
                            color=colors[strat], alpha=0.18)  # fmt: skip
        ax.set_title(f"{est} estimator")
        ax.set_xlabel("photos k (3 given, then added)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("count error, MAPE % (95% scene CI)")
    axes[0].legend()
    fig.suptitle(
        "A7: guided vs random next view, SparseCount-Synth val+test (3 seeds)", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=0, help="limit scenes (0 = all val+test)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "nbv")
    ap.add_argument("--figure", type=Path, default=ROOT / "docs" / "assets" / "nbv_error_vs_k.png")
    a = ap.parse_args(argv)
    cfg = load_config()
    manifest = [r for r in read_manifest() if r["split"] in ("val", "test")]
    if a.scenes:
        manifest = manifest[: a.scenes]
    rows: list[dict[str, Any]] = []
    for i, r in enumerate(manifest):
        for seed in SEEDS:
            for strat in STRATEGIES:
                rows += run_scene(r, seed, strat, cfg)
        if i % 10 == 0:
            print(f"{i + 1}/{len(manifest)} {r['scene_id']}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    summ, paired, bydom = summarize(rows)
    write_csv(a.out / "runs.csv", rows)
    write_csv(a.out / "summary.csv", summ)
    write_csv(a.out / "paired.csv", paired)
    write_csv(a.out / "by_domain.csv", bydom)
    a.figure.parent.mkdir(parents=True, exist_ok=True)
    figure(summ, paired, a.figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
