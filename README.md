# CountOnce

[![CI](https://github.com/shreev2703/countonce/actions/workflows/ci.yml/badge.svg)](https://github.com/shreev2703/countonce/actions/workflows/ci.yml)

Count objects in 3D from a few photos or a short video, without counting any object twice.

**Status: research prototype. It is not yet accurate on real photos.** On held-out orchard trees the
errors are large (table below), and the project's own "geometry beats simple baselines" gate was not
met. What has and has not been run is listed per component in [docs/STATUS.md](docs/STATUS.md).

## Main finding (Pivot A)

On 9 FruitNeRF scenes (6 synthetic, 3 real), CountOnce v2 (VGGT) beats the Max-per-photo baseline at k = 3, 5, 10 views (MAPE 56.3%, 54.4%, 62.1% vs 77.1%, 78.5%, 74.8%) but loses at k = 20 (174.3% vs 72.4%), so 3D association is not better than Max overall (86.8% vs 75.7% pooled over all runs). Tracking is the best of the five methods on the 3 real trees pooled (55.3% vs Max 68.9% and v2 90.4%), but not at k = 3 (90.3%) and not on the synthetic trees. The sample is small (6 synthetic and 3 real trees; scene-level 95% CI of the k=10 advantage includes 0),
so this is descriptive, not a general claim. Details, per-tree and per-seed tables:
[docs/REPORT.md](docs/REPORT.md#pivot-a-controlled-fruitnerf-sweep-f1).

![Where 3D beats Max](docs/assets/pivot_a_where_3d_beats_max.png)

**v4 rerun (triangulated association, leave-one-scene-out).** v4 has MAPE 65.1% / 57.6% / 47.5% / 72.9% at k = 3, 5, 10, 20, against 56.3% / 54.4% / 62.1% / 174.3% for v2 and 77.1% / 78.5% / 74.8% / 72.4% for Max. It beats Max at k = 3, 5, 10 but not at k = 20, improves on v2 at k = 10 and 20 but not at k = 3, does not beat Sum at k = 3 or 5, and still over-counts the apple tree at k = 20 (MAPE 142%). The "engine works" gate is not met. Details: [docs/REPORT.md](docs/REPORT.md#pivot-a-v4-triangulated-association-leave-one-scene-out-a2).
<!-- results/pivot_a_v4/finding.json, before_after.csv, per_tree.csv -->

**Live demo:** not hosted yet. To run the demo site locally, `cd web && npm ci && npm run dev`, then
open <http://localhost:3000/demo/tiny> (synthetic scene, CPU stand-in outputs).

## Three ways to use it

| Mode | What you run | GPU |
|---|---|---|
| **Web showcase and 3D workbench** | `web/`: findings, research and precomputed scenes you can inspect object by object | none |
| **Local Python CLI** | `countonce run` on your own photos or video ([Reproduce](#reproduce)) | yours (CPU stand-ins for the bundled scene) |
| **Self-hosted REST and MCP API** | The full site with uploads, the `/v1` API and the MCP tool, via Docker on any Linux GPU box or a scale-to-zero Modal GPU that costs nothing while idle | yours, or Modal |

Setup for all three, every environment variable and the cost caps: [docs/SELF_HOSTING.md](docs/SELF_HOSTING.md).

## Example: five views, five red spheres

Input photos. This is a **synthetic test scene** rendered by
[`examples/tiny_scene/generate.py`](examples/tiny_scene/generate.py), with blue and green
distractors. The true count, **5**, is known by construction; there are no hand-counted real photos
yet.

![Five input views of the synthetic scene](docs/assets/tiny_inputs.png)

**Predicted 5, true 5**, with the same ID on each sphere in every view. This run uses stand-ins (a
colour detector and the scene's known cameras and depth), so it shows that lifting and association
work when their inputs are good. It says nothing about model accuracy.

![The same five IDs drawn across all five views](docs/assets/tiny_ids_standin.png)

### Run it (CPU, no model weights)

```bash
pip install -e ".[dev]" && countonce run examples/tiny_scene --prompt "red sphere" --detector color_blob --backbone fixture --assoc v2 --config examples/tiny_scene/all_views.yaml --out results/tiny
```

It prints `red sphere: 5` and writes annotated views, `counts.csv` and `result.json` to
`results/tiny/`. Use a Python 3.11+ virtual environment.

## A representative failure

The same five views through the real models (GroundingDINO-tiny + VGGT-1B, v2): **predicted 14,
true 5**.

![Real models split spheres into different IDs across views](docs/assets/tiny_failure_real.png)

IDs change between views, so one sphere is counted several times; a blue distractor is counted (9);
and one partly hidden red sphere is missed in the third view. VGGT recovers poor cameras on this
small, flat-shaded, symmetric scene, so views of one sphere do not land close enough to merge
([root-cause notes](docs/DEVIATIONS.md)).

| Real models on this scene (v1 and v2, true count 5) | v1 | v2 |
|---|---|---|
| Default settings (near-duplicate filter keeps 1 of 5 views) | 7 | 7 |
| Detector threshold 0.5, per-frame NMS (1 view) | 5 | 5 |
| All 5 views, default threshold | 23 | 18 |
| All 5 views, threshold 0.5, per-frame NMS | 17 | 14 |

The one correct real-model result uses a single view and a threshold picked on this scene.
Measured 2026-11-25 on an RTX 5070 Laptop GPU (8 GB).

## Appendix: pre-fix results on real trees (Fuji-SfM, superseded)

Mean absolute count error **in apples** (lower is better) with 95% bootstrap CIs over the 8 test
trees, by number of views `k`. Thresholds were frozen on training trees first.

> **Pre-fix numbers, rerun in progress.** These Fuji-SfM rows were measured before the window-alignment
> bug was fixed ([note](docs/RESULTS_FUJI.md)) and are not final. Do not cite them as results.

| Method | k=3 | k=5 | k=10 | k=20 |
|---|---|---|---|---|
| CountOnce v1 | 61.6 [21.7, 110.1] | 67.2 [27.2, 114.8] | 52.6 [39.4, 69.9] | 100.0 [66.1, 130.1] |
| CountOnce v2 | 62.8 [22.4, 111.8] | 65.7 [25.1, 113.5] | 40.1 [28.0, 53.0] | 101.8 [68.2, 135.1] |
| Sum of per-photo counts | 61.0 [21.1, 108.9] | 68.2 [28.1, 115.6] | 68.2 [51.9, 88.9] | 157.4 [120.2, 203.1] |
| Max per-photo count | 66.2 [23.7, 118.8] | 60.1 [17.7, 110.4] | 31.1 [14.1, 50.2] | 153.8 [109.8, 187.3] |
| Median per-photo count | 72.6 [26.8, 127.4] | 57.9 [14.4, 111.5] | 43.8 [21.4, 67.3] | 185.0 [139.1, 219.5] |

- For scale, the mean true count per window is 77, 57, 53 and 197 apples at k = 3, 5, 10 and 20.
  Many short windows contain no ground-truth apple at all (7 of 16 at k=3, 8 of 16 at k=5).
- v1 and v2 beat both Sum and Max only at k=20. At k=10, Max is better than either.
- The detector is the largest error source, followed by duplicates from association.

Full tables, paired tests and caveats: [docs/RESULTS_FUJI.md](docs/RESULTS_FUJI.md). The runs were
made from a working tree with uncommitted changes. Fuji-SfM images are not shown here
(CC BY-NC-SA 4.0).

## Roadmap

Planned, **not done**. Current state per component: [docs/STATUS.md](docs/STATUS.md).

1. Capture 20-30 real scenes, including scenes with none of the target, and hand-count them
   ([capture guide](docs/CAPTURE_GUIDE.md)).
2. Benchmark them with frozen splits, then fix the largest error source shown by the error
   decomposition.
3. Host the demo and the upload flow ([deploy notes](docs/DEPLOY.md)); show real scenes in the demo.
4. Evaluate the learned matcher (v3), so far tested on synthetic data only, on real data after
   training on rendered scenes.
5. Missing comparisons: CountVid and other video baselines, a vision-language model baseline,
   calibrated (conformal) intervals on real data. COLMAP-backbone Fuji-SfM rows exist but need a
   rerun after the window-alignment fix ([results](docs/RESULTS_FUJI.md)).
6. CountGD and CountGD++ detectors (currently stubs that exit with an error).
7. A small user pilot.

## How it works

```
photos / video
   │  ingest      drop blurry and near-duplicate frames, cap frame count
   ▼
open-vocabulary detector (per frame)      "apple" → boxes + scores        countonce/detect/
   │
   ▼
feed-forward reconstruction (VGGT)        cameras + depth + point maps    countonce/recon/
   │
   ▼
lift each detection to a 3D point + size  countonce/lift.py
   │
   ▼
associate detections across views         v1 3D clustering | v2 reprojection + Hungarian (default) | sync
   │  (two detections in one photo are never the same object)
   ▼
count = number of instances, plus a sensitivity range, quality warnings,
overlays, counts.csv, scene.ply, result.json                              countonce/export/
```

A longer walk-through is in [docs/EXPLAINER.md](docs/EXPLAINER.md). Deviations from the original
plan are logged in [docs/DEVIATIONS.md](docs/DEVIATIONS.md).

## Limitations

- **Static scenes only.** Objects that move between photos break the geometry and are counted
  twice or missed. Moving-object detection is not implemented (`possibly_moving` stays at its default).
- **Chunk drift.** Captures larger than the backbone's frame budget are reconstructed in
  overlapping chunks and chained with Sim(3) alignment. Errors accumulate with the chunk count;
  there is no pose-graph optimization yet (see `docs/DEVIATIONS.md`).
- **Relative scale.** VGGT output has no real-world units. All thresholds are relative: merge
  distance is measured in object sizes, and scene scale is the median camera-to-scene distance.
- **The sensitivity range is not coverage.** The reported interval is the 10th–90th percentile of
  counts over a grid of merge strictness and detector thresholds. It shows how fragile the count
  is. It is not a statistical guarantee that the true count lies inside it
  (`confidence_method="sensitivity"`).
- **Photo order.** Shuffling the photos (cameras travelling with them) did not change v1, v2 or sync counts or groupings in 12 Fuji validation windows (10 shuffles each, one reconstruction per window). The same holds for v1, v2, sync and v3 on 16 Fuji test windows when the reconstruction is held fixed (`results/order_invariance_fuji_test.csv`). **It does not hold end to end:** when VGGT is re-run on the photos in a new order, counts change in 60 of 64 window-method pairs (median count range 0.5 to 16, up to 28; v3 is the most stable, v2/sync/v1 the least). The pipeline is therefore order-invariant given a reconstruction, but VGGT itself is order-sensitive, so no order-invariance claim is made for the full pipeline; it holds for the association step only. Evidence: `results/order_invariance_fuji_merging.csv`, `results/order_invariance_fuji_test.csv`, `docs/DEVIATIONS.md`.
- Quality warnings and confidence scores are heuristics and are not calibrated.
- The default detector is HuggingFace GroundingDINO (text prompts only). CountGD and CountGD++ are
  planned, not implemented: selecting them exits with an error. Per-component evidence is in
  `docs/STATUS.md`, which wins if this README disagrees.

## Reproduce

Setup (Python ≥ 3.11; the reconstruction backbone needs a GPU). Verified with `uv pip` (it resolved torch 2.15.0+cu132); plain `pip install -e ".[dev,worker]"` is the same requirement set but was not run:

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev,worker]"        # worker = recon + hf + torchvision + pinned vggt + data (what docker/worker.Dockerfile installs)
countonce env --out results/env.json     # check Python / torch / CUDA / VRAM
```

The `hf` extra and `torchvision` are needed by the default detector and by VGGT; VGGT itself is
installed from its repository. Weights download from Hugging Face on first use.

**Licences:** the default VGGT-1B weights are CC BY-NC 4.0 (non-commercial only); GroundingDINO-tiny is Apache-2.0. See `docs/MODEL_CARD.md`.

Count objects in a folder of photos or a video:

```bash
countonce run --images path/to/photos --prompt "apple" --assoc v2 --out results/run1   # defaults: gdino + vggt
countonce run --video path/to/clip.mp4 --prompt "apple" --fps 2 --out results/run1
```

Or from Python (`import countonce` is light; torch loads only when `run` is first used):

```python
from pathlib import Path

import countonce

cfg = countonce.Config(out_dir="results/run1")
result = countonce.run(Path("path/to/photos"), "apple", cfg)  # -> countonce.CountResult
print(result.count, result.interval)
again = countonce.load_result("results/run1")  # reads results/run1/result.json
```

No GPU or weights? `examples/tiny_scene/` bundles five rendered views of five red spheres (plus
blue and green distractors) with known cameras and depth. The test-only `color_blob` detector and
`fixture` backbone count it on CPU (expected: 5):

```bash
countonce run examples/tiny_scene --prompt "red sphere" --detector color_blob --backbone fixture --assoc v2 --config examples/tiny_scene/all_views.yaml --out results/tiny
```

Without `--config`, the near-duplicate filter keeps one of the five views and the CLI warns about it.

The real-model failure above (GPU):

```bash
countonce run examples/tiny_scene --prompt "red sphere" --assoc v2 --config configs/readme_real_failure.yaml --out results/tiny_real
```

The figures are drawn from those two runs by `python scripts/make_readme_figures.py --standin results/tiny --real results/tiny_real`.

These two backends exist only to exercise the CLI end to end (`tests/test_cli_e2e.py`); they are
not real detection or reconstruction. Regenerate the scene with `python examples/tiny_scene/generate.py`.

Flags: `--detector {gdino,color_blob}` (`countgd` and `countgdpp` are planned and exit with an error), `--backbone {vggt,vggt_omega,vggt_t3,colmap}`,
`--assoc {v1,v2,v3,sync}` (default `v2`), `--config file.yaml` (flags override the file). Not every choice has an
implementation yet; unimplemented ones exit with an error.

Download the Fuji-SfM dataset (about 6.9 GB). It is CC BY-NC-SA 4.0: research and education only, no commercial use. Do not redistribute its images or any GT derived from them, and do not upload them to a Hugging Face dataset. The loader reads `data/fuji_sfm` (gitignored):

```bash
scripts/download_fuji_sfm.sh data/raw/fuji_sfm
```

Run the benchmark. Scenes go in `data/scenes/<id>/{images/,gt.json}`:

```bash
countonce bench --config configs/bench.yaml --dry-run     # print the job grid size
countonce bench --config configs/bench.yaml               # run the sweep -> results/bench.csv
countonce bench --config configs/bench.yaml --figures results/figures
```

Tests and lint:

```bash
ruff check .
pytest -m "not slow and not gpu"
```

## Vercel deployment (gallery mode)

The web app in `web/` deploys as a read-only gallery. Leave `NEXT_PUBLIC_WORKER_URL` unset on
public deploys. Config lives in `web/vercel.json`.

```bash
scripts/deploy_vercel.sh
```

With `VERCEL_TOKEN` exported (create one at vercel.com/account/tokens, optionally with
`VERCEL_ORG_ID` and `VERCEL_PROJECT_ID`) it runs `vercel deploy --prod --yes`. Without a token it
runs `vercel deploy --temporary`, a throwaway preview that needs no login. Requires the CLI:
`npm i -g vercel`. For uploads and the API without Vercel, see
[docs/SELF_HOSTING.md](docs/SELF_HOSTING.md).

## Documentation

| Read | For |
|---|---|
| [docs/STATUS.md](docs/STATUS.md) | What has and has not been run, per component |
| [docs/REPORT.md](docs/REPORT.md) | Full results, every number tied to a committed file |
| [docs/EXPLAINER.md](docs/EXPLAINER.md) | How the method works, in plain words |
| [docs/GATES.md](docs/GATES.md) | Decision gates and the evidence for each |
| [docs/DEVIATIONS.md](docs/DEVIATIONS.md) | Where the work departed from the plan, and why |
| [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | Models used and their licences |
| [docs/SELF_HOSTING.md](docs/SELF_HOSTING.md), [docs/DEPLOY.md](docs/DEPLOY.md) | Running the site, API and worker |
| [docs/API.md](docs/API.md), [docs/MCP.md](docs/MCP.md) | The REST API and the MCP tool |
| [docs/CAPTURE_GUIDE.md](docs/CAPTURE_GUIDE.md) | Taking photos that count well |

Superseded plans and roadmaps are in [docs/archive/](docs/archive/README.md). To cite CountOnce,
use [CITATION.cff](CITATION.cff).

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, test markers and how to add a detector or baseline.

Install the git hooks once per clone (they are local to this repository, not global):

```bash
pip install pre-commit && pre-commit install
```

On commit they run ruff, `ruff format --check`, end-of-file / trailing-whitespace fixers and
`mypy countonce` (strict, a local hook that needs the dev extras). Run them on demand with
`pre-commit run --all-files`.

Schema compatibility fixtures live in `tests/fixtures/schemas/v<version>/`. After a
`schema_version` bump, add an upgrader and run `python scripts/regen_schema_fixture.py`; it writes
only the newest version's directory and refuses to overwrite an existing one.

## Credits, citations and licenses

This repo ships download scripts, not datasets or model weights. Verify each license before use.

| Item | Role | License status |
|---|---|---|
| VGGT (Wang et al., CVPR 2025) | Reconstruction backbone | Original checkpoint is non-commercial; a commercial variant exists by application |
| VGGT-Ω, VGG-T³ | Optional backbones (not wired) | Research only; license terms not verified |
| CountGD (Amini-Naieni et al.) | Open-vocabulary counting detector | MIT |
| CountVid, DG-Net | Video baselines (not run yet) | MIT (repository code; weights and datasets keep their own) |
| CountGD++, GroundingDINO, DINOv2 | Detector / appearance features | Not all verified; see `docs/MODEL_SURVEY.md` |
| Fuji-SfM | Benchmark scenes | CC BY-NC-SA 4.0 (research/education only): no redistribution of its images or derived GT, no HF dataset upload |
| WGISD, MinneApple, AppleGrowthVision, FSC-147 | Other candidate datasets | See `docs/DATASETS.md` |
| Kubric | Planned synthetic data | Open source; asset licenses to be checked |
| Pachauri et al., NeurIPS 2013 | Spectral permutation synchronization (`countonce/merge/sync.py`) | Paper |

Reconstruction wrapper, memory guard, frame extraction, COLMAP wrapper and plotting style are
ported from the author's VGGT benchmark repo (not public yet).

**License.** The code is Apache-2.0 ([LICENSE](LICENSE)). Model weights (for example VGGT, which is
non-commercial) and datasets are not covered by it and keep their own licenses.

Related work and the hypothesis under test: [docs/RELATED_WORK.md](docs/RELATED_WORK.md).

`experimental/` holds unproven Moon-tier code kept off the reliable path (LLM router,
paper draft; see `docs/STATUS.md`). It is not installed with the package and is not in the default
test run; use `pytest experimental`.
