"""v6 vs v4 under synthetic camera-pose noise (CPU, deterministic, about 15 min).

    python -m bench.v6_synthetic            # -> results/v6_synthetic/{runs,summary}.csv

Scenes are the arc rigs of ``tests/test_triangulate_v4.py``: 30 objects 0.12 units across with
>= 0.45 spacing (about the real apple tree's 4-diameter nearest-neighbour gap,
docs/K20_DIAGNOSIS.md), monocular depth off by 0.5 object sizes, exact boxes, every camera
rotated about its centre by N(0, sigma) degrees (common-mode pose error like VGGT's measured
~2.4 deg). No appearance. This is a development check of the mechanism, not evidence about real
trees; the pre-registered FruitNeRF ablations (docs/ABLATIONS_V6.md) decide.
"""

from __future__ import annotations

import importlib
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from countonce.types import Recon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "v6_synthetic"
KS = (5, 10, 20)
SIGMAS = (0.0, 1.0, 2.4)
SEEDS = (0, 1, 2)
N_OBJ = 30
OBJ = 0.12
ARMS = {
    "v4": None,
    "v6_full": {},
    "v6_refine": {"gate_mode": "fixed", "robust": "none"},
    "v6_noisegate": {"refine_poses": False, "robust": "none"},
    "v6_msac": {"refine_poses": False, "gate_mode": "fixed"},
}


def perturb(recon: Recon, deg: float, seed: int) -> Recon:
    rng = np.random.default_rng(seed)
    ext = recon.extrinsics.copy()
    for v in range(len(ext)):
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        dr = Rotation.from_rotvec(ax * np.deg2rad(rng.normal(0, deg))).as_matrix()
        ext[v, :, :3] = dr @ ext[v, :, :3]
        ext[v, :, 3] = dr @ ext[v, :, 3]
    return replace(recon, extrinsics=ext)


def main() -> int:
    sys.path.insert(0, str(ROOT / "tests"))
    # tests/ is not a package; load the synthetic-scene helpers from it by name.
    tv4 = importlib.import_module("test_triangulate_v4")
    lifted_scene, make_recon, objects = tv4.lifted_scene, tv4.make_recon, tv4.objects

    from countonce.io_atomic import atomic_write_csv
    from countonce.merge.triangulate import V4Associator, V4Config
    from countonce.merge.v6 import V6Associator, V6Config

    rows: list[dict[str, Any]] = []
    for k in KS:
        for sigma in SIGMAS:
            for seed in SEEDS:
                rc = make_recon(k)
                lifted, _ = lifted_scene(rc, objects(N_OBJ, seed), OBJ, 0.5, seed)
                noisy = perturb(rc, sigma, seed + 100) if sigma else rc
                for arm, kw in ARMS.items():
                    t0 = time.perf_counter()
                    if kw is None:
                        res = V4Associator(V4Config(use_appearance=False)).associate(lifted, noisy)
                        cal = {}
                    else:
                        a = V6Associator(V6Config(use_appearance=False, **kw))
                        res = a.associate(lifted, noisy)
                        cal = a.last_calibration.as_dict()
                    n = len(res.instances)
                    rows.append(
                        {
                            "k": k,
                            "sigma_deg": sigma,
                            "seed": seed,
                            "arm": arm,
                            "gt": N_OBJ,
                            "pred": n,
                            "over": n - N_OBJ,
                            "flagged_moving": sum(i.possibly_moving for i in res.instances),
                            "noise_floor": cal.get("noise_floor"),
                            "rot_deg_median": cal.get("rot_deg_median"),
                            "seconds": round(time.perf_counter() - t0, 2),
                        }
                    )
                print(f"k={k} sigma={sigma} seed={seed}", flush=True)
    atomic_write_csv(OUT / "runs.csv", rows, fieldnames=list(rows[0]))
    summary = []
    for k in KS:
        for sigma in SIGMAS:
            for arm in ARMS:
                sel = [
                    r for r in rows if r["k"] == k and r["sigma_deg"] == sigma and r["arm"] == arm
                ]
                summary.append(
                    {
                        "k": k,
                        "sigma_deg": sigma,
                        "arm": arm,
                        "mean_over": round(float(np.mean([r["over"] for r in sel])), 2),
                        "mean_abs_err": round(float(np.mean([abs(r["over"]) for r in sel])), 2),
                        "mape_pct": round(
                            100 * float(np.mean([abs(r["over"]) for r in sel])) / N_OBJ, 1
                        ),
                        "mean_flagged_moving": round(
                            float(np.mean([r["flagged_moving"] for r in sel])), 2
                        ),
                        "mean_seconds": round(float(np.mean([r["seconds"] for r in sel])), 2),
                    }
                )
    atomic_write_csv(OUT / "summary.csv", summary, fieldnames=list(summary[0]))
    print(f"wrote {OUT}/runs.csv and summary.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
