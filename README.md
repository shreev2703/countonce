# CountOnce

[![CI](https://github.com/shreev2703/countonce/actions/workflows/ci.yml/badge.svg)](https://github.com/shreev2703/countonce/actions/workflows/ci.yml)

CountOnce counts static objects from a handful of ordinary photos by placing every detection in one
reconstructed 3D scene, so an object seen in several photos is counted once.

**Live demo:** coming soon. Until then, run the site locally (below) or read the precomputed scenes
in `web/public/demo/`.

**Status: research prototype, not yet accurate on real photos.** Per-component evidence:
[docs/STATUS.md](docs/STATUS.md).

![The 3D workbench on FruitNeRF real apple tree 1: 156 apples counted from 12 photos, hand count 179](docs/assets/tree1_workbench.png)

*The workbench on a real tree (FruitNeRF tree 1, 12 photos). 171 detections are merged into 156
apples against a hand count of 179. On the same photos, the per-photo Sum gives 178, which is
closer. Photos: Meyer, Gilson, Schmid, Stamminger, FruitNeRF, CC BY 4.0.*
<!-- web/public/demo/fruitnerf-tree-01/comparison.json, web/public/demo/fruitnerf-tree-01/result.json; screenshot docs/design-refs/master-2026-12-13/demo-fruitnerf-tree-01-object-1440x900.png, header cropped -->

## Key result

- **Depth, not cameras, broke the first version.** On the synthetic apple tree at 20 photos, giving
  v2 the true cameras barely changes its count (1430 to 1404, for 283 fruit). Better depth raises
  the share of true matches inside the merge gate from 19% to 89%.
  <!-- results/k20_diagnosis/summary.csv: a_vggt, b_truepose, c_proxydepth at k=20 -->
- **Triangulation fixed the collapse, not the problem.** On 9 FruitNeRF trees, v4 (triangulated
  association) cuts MAPE from 62.1% to 47.5% at 10 photos and from 174.3% to 72.9% at 20 photos,
  compared with v2.
  <!-- results/pivot_a_v4/before_after.csv -->
- **Gate G-A ("the engine works") is not met.** v4 is still worse at 20 photos than at 10, and it
  does not beat the Sum baseline at 3 or 5 photos. On 70 synthetic multi-domain scenes, v4 (140.1%)
  loses to Max (97.3%).
  <!-- results/pivot_a_v4/finding.json; docs/GATES.md "G-A part 1: NOT met"; bench/sparsecount/submissions/synth_only_pooled.csv -->

Full tables, CIs and caveats: [docs/REPORT.md](docs/REPORT.md). The sample is small (9 scenes), so
these results are descriptive.

## How it works

1. **Detect** the named object in every photo (GroundingDINO, text prompt).
2. **Reconstruct** cameras and depth from the photos alone (VGGT, feed-forward).
3. **Match** boxes across photos by epipolar geometry and DINOv2 appearance, with Hungarian
   assignment per photo pair. Two boxes in one photo never merge.
4. **Triangulate** each matched track into one 3D point. Single-view boxes fall back to depth and
   are flagged.
5. **Count** the 3D objects, and keep the evidence for every merge and refusal for inspection.

Steps 3-4 are v4, the engine evaluated above. The CLI default and the demo scenes still use v2,
which lifts each box with VGGT depth instead of triangulating. Longer walk-through:
[docs/EXPLAINER.md](docs/EXPLAINER.md). Code: `countonce/merge/triangulate.py` (v4),
`countonce/pipeline.py`.

## Run it (CPU, no model weights)

```bash
git clone https://github.com/shreev2703/countonce && cd countonce
python3 -m venv .venv && source .venv/bin/activate      # Python 3.11+
pip install -e ".[dev]"
countonce run examples/tiny_scene --prompt "red sphere" --detector color_blob --backbone fixture --assoc v2 --config examples/tiny_scene/all_views.yaml --out results/tiny
```

It prints `red sphere: 5` for the bundled synthetic scene (5 red spheres, 5 views). The colour
detector and fixture cameras are stand-ins, so this checks the merging logic, not accuracy. The 3D
workbench runs with `cd web && npm ci && npm run dev`. The real models need a GPU and
`pip install -e ".[dev,worker]"`. Setup, the CLI, the Python API and benchmarks:
[docs/USAGE.md](docs/USAGE.md).

## Limitations

These are the honest limits. Details are in [docs/USAGE.md](docs/USAGE.md#limitations-in-detail).

- **Static scenes only.** Objects that move between photos break the geometry. The static-scene
  check refuses a job when too many objects look like they moved, but small motions under camera
  noise are only warned about.
- **Not accurate on real photos yet.** Errors on real trees are large, and per-photo baselines
  sometimes win (see the workbench caption above). Gate G-A is not met.
- **The detector bounds accuracy.** On synthetic validation scenes, oracle detections remove 66% of
  v4's error, but that arm used perturbed true cameras, not VGGT. The VGGT version is pre-registered
  in [docs/ORACLE_EXPERIMENT.md](docs/ORACLE_EXPERIMENT.md) and not run.
  <!-- results/failure_sources_sparsecount.json: attribution v4 -->
- **No own captures yet.** Every real-photo number comes from 3 FruitNeRF trees. Fuji-SfM numbers
  are pre-fix (appendix below).
- **The sensitivity range is not a confidence interval.** It shows how much the count moves when
  settings change, and is not calibrated coverage.
- **Licences.** The default VGGT-1B weights are CC BY-NC 4.0 (non-commercial only). See
  [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Where to start in the docs

| Read | For |
|---|---|
| [docs/MASTER_PROMPT.md](docs/MASTER_PROMPT.md) | The project spec, hard rules (honesty, tuning hygiene, licences) and gates |
| [docs/GATES.md](docs/GATES.md) | Every gate decision with its evidence, including the ones that failed |
| [docs/REPORT.md](docs/REPORT.md) | All results; every number tied to a committed file |
| [docs/STATUS.md](docs/STATUS.md) | What has and has not been run, per component |
| [docs/USAGE.md](docs/USAGE.md) | Setup, CLI, API, benchmarks, deployment, credits |
| [docs/TALK_OUTLINE.md](docs/TALK_OUTLINE.md), [docs/INTERVIEW_PREP.md](docs/INTERVIEW_PREP.md) | The project in 5 minutes, and the hard questions |

<details>
<summary>Appendix: pre-fix results on real trees (Fuji-SfM, superseded; do not cite)</summary>

Mean absolute count error in apples, with 95% bootstrap CIs over 8 test trees, by number of views
`k`. These rows were measured **before the window-alignment bug was fixed**
([note](docs/RESULTS_FUJI.md)). They are kept only so the gap stays visible. Fuji-SfM images are
not shown (CC BY-NC-SA 4.0).
<!-- web/content/benchmark/benchmark_summary.csv (metric mae, fuji_core_v2) -->

| Method | k=3 | k=5 | k=10 | k=20 |
|---|---|---|---|---|
| CountOnce v1 | 61.6 [21.7, 110.1] | 67.2 [27.2, 114.8] | 52.6 [39.4, 69.9] | 100.0 [66.1, 130.1] |
| CountOnce v2 | 62.8 [22.4, 111.8] | 65.7 [25.1, 113.5] | 40.1 [28.0, 53.0] | 101.8 [68.2, 135.1] |
| Sum of per-photo counts | 61.0 [21.1, 108.9] | 68.2 [28.1, 115.6] | 68.2 [51.9, 88.9] | 157.4 [120.2, 203.1] |
| Max per-photo count | 66.2 [23.7, 118.8] | 60.1 [17.7, 110.4] | 31.1 [14.1, 50.2] | 153.8 [109.8, 187.3] |
| Median per-photo count | 72.6 [26.8, 127.4] | 57.9 [14.4, 111.5] | 43.8 [21.4, 67.3] | 185.0 [139.1, 219.5] |

</details>

## Cite

```bibtex
@software{babusreegeetha_countonce,
  author  = {Babu Sreegeetha, Shreevatson},
  title   = {CountOnce: counting objects in 3D from a few photos, without counting any object twice},
  version = {0.1.0},
  url     = {https://github.com/shreev2703/countonce},
  license = {Apache-2.0}
}
```

Or use [CITATION.cff](CITATION.cff). The code is Apache-2.0 ([LICENSE](LICENSE)). Model weights
and datasets keep their own licences.
