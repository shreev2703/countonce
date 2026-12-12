"""E7: CountOnce-Match (v3) on SparseCount-Synth train/val (never test). Phases:

sanity  - overfit 10 train episodes, and view/detection permutation invariance on a val episode
train   - one run per seed (resumable via train()'s last.pt)
eval    - v1/v2/v4/v3 on identical val inputs; per-scene CSV + scene-bootstrap summary

.venv/bin/python scripts/e7_match_sparsecount.py sanity|train|eval [--device cpu]
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EP = ROOT / "data" / "sparsecount_episodes"
OUT = ROOT / "results" / "match_v3_sparsecount"
RUNS = ROOT / "runs" / "match_v3_sparsecount"
SEEDS = (0, 1, 2)
MODEL = {"width": 96, "layers": 3, "heads": 4}


def sanity() -> dict:
    import torch

    from countonce.match.model import episode_inputs, episode_loss, make_model
    from synth.geometry import load_episode

    torch.manual_seed(0)
    files = sorted((EP / "train").glob("*.npz"))
    # smallest-detection episodes keep the CPU check short
    eps = sorted((load_episode(f) for f in files), key=lambda e: e.n_detections)[:10]
    inputs = [episode_inputs(e) for e in eps]
    model = make_model(**MODEL)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    t0 = time.time()
    acc = 0.0
    for epoch in range(200):
        model.train()
        for e, d in zip(eps, inputs, strict=True):
            opt.zero_grad()
            episode_loss(model, e, d).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if epoch % 5 == 4:
            model.eval()
            tp = fp = fn = 0
            with torch.no_grad():
                for e, d in zip(eps, inputs, strict=True):
                    p = (model.match_probs(d) > 0.5).numpy()
                    gt = (e.identity[:, None] == e.identity[None, :]) & (e.identity[:, None] >= 0)
                    iu = np.triu(e.view[:, None] != e.view[None, :], 1)
                    tp += int((p & gt & iu).sum())
                    fp += int((p & ~gt & iu).sum())
                    fn += int((~p & gt & iu).sum())
            acc = tp / max(tp + fp + fn, 1)
            if acc >= 0.95 or time.time() - t0 > 1500:
                break
    # permutation: relabel views + shuffle detections of a val episode; probs must permute
    model.eval()
    v = load_episode(sorted((EP / "val").glob("*.npz"))[0])
    d1, d2 = episode_inputs(v), episode_inputs(v)
    rng = np.random.default_rng(0)
    d2.view = (rng.permutation(v.n_views) + 10)[d2.view]
    order = rng.permutation(d2.n)
    d2 = d2.permuted(order)
    with torch.no_grad():
        p1, p2 = model.match_probs(d1).numpy(), model.match_probs(d2).numpy()
    inv = np.argsort(order)
    perm_err = float(np.abs(p2[np.ix_(inv, inv)] - p1).max())
    res = {
        "overfit_pair_jaccard": acc,
        "overfit_epochs": epoch + 1,
        "overfit_pass": acc >= 0.95,
        "permutation_max_abs_diff": perm_err,
        "permutation_pass": perm_err < 1e-3,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sanity.json").write_text(json.dumps(res, indent=2) + "\n")
    print(res)
    return res


def train_all(device: str, epochs: int, wall: float) -> None:
    from countonce.match.train import TrainConfig, train

    for seed in SEEDS:
        out = RUNS / f"seed{seed}"
        if (out / "DONE").exists():
            continue
        cfg = TrainConfig(
            train_dir=str(EP / "train"),
            val_dir=str(EP / "val"),
            out_dir=str(out),
            run_name=f"match_v3_sparsecount_s{seed}",
            results_csv=str(OUT / f"curves_seed{seed}.csv"),
            epochs=epochs,
            batch_size=8,
            lr=3e-4,
            seed=seed,
            device=device,
            resume=True,
            model=MODEL,
            max_wall_minutes=wall,
            early_stop_patience=6,
        )
        train(cfg)
        (out / "DONE").write_text("ok\n")


def evaluate() -> None:
    from bench.stats import bootstrap_ci
    from bench.synth_assoc import SynthAssocConfig, evaluate_associator
    from countonce.merge.cluster import V1Associator
    from countonce.merge.match import V2Associator
    from countonce.merge.triangulate import V4Associator
    from countonce.merge.v3 import V3Associator
    from synth.geometry import load_episode

    files = sorted((EP / "val").glob("*.npz"))
    methods: dict[str, object] = {"v1": V1Associator(), "v2": V2Associator(), "v4": V4Associator()}
    for s in SEEDS:
        methods[f"v3_seed{s}"] = V3Associator(RUNS / f"seed{s}" / "best.pt")
    _ = SynthAssocConfig
    rows = []
    for f in files:
        ep = load_episode(f)
        for name, assoc in methods.items():
            o = evaluate_associator(assoc, ep)  # type: ignore[arg-type]
            rows.append(
                {
                    "scene_id": f.stem,
                    "method": name,
                    "pred": o.pred,
                    "gt": o.gt,
                    "assoc_f1": o.assoc_f1,
                    "duplicate_rate": o.duplicate_rate,
                    "miss_rate": o.miss_rate,
                    "count_error": o.count_error,
                }
            )
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "val_per_scene.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = []
    by: dict[str, dict[str, list[float]]] = {}
    for r in rows:
        for m in ("assoc_f1", "duplicate_rate", "miss_rate", "count_error"):
            by.setdefault(r["method"], {}).setdefault(m, []).append(float(r[m]))
    for meth, cols in by.items():
        for metric, vals in cols.items():
            ci = bootstrap_ci(vals, n_boot=2000, seed=0)
            summ.append((meth, metric, ci.estimate, ci.low, ci.high, ci.n))
    # v3 pooled over seeds: mean of per-seed per-scene metrics, bootstrapped over scenes
    ids = sorted({r["scene_id"] for r in rows})
    for metric in ("assoc_f1", "duplicate_rate", "miss_rate", "count_error"):
        per = [
            np.mean(
                [
                    float(r[metric])
                    for r in rows
                    if r["scene_id"] == sid and r["method"].startswith("v3_seed")
                ]
            )
            for sid in ids
        ]
        ci = bootstrap_ci(per, n_boot=2000, seed=0)
        summ.append(("v3_seed_mean", metric, ci.estimate, ci.low, ci.high, ci.n))
    with open(OUT / "val_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "metric", "mean", "lo", "hi", "n_scenes"])
        w.writerows(summ)
    for s in summ:
        print(s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["sanity", "train", "eval"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--wall-minutes", type=float, default=40)
    a = ap.parse_args()
    if a.phase == "sanity":
        sanity()
    elif a.phase == "train":
        train_all(a.device, a.epochs, a.wall_minutes)
    else:
        evaluate()


if __name__ == "__main__":
    _ = shutil
    main()
