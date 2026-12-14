---
license: apache-2.0
pretty_name: SparseCount-Synth
task_categories:
  - object-detection
  - image-segmentation
  - depth-estimation
tags:
  - counting
  - multi-view
  - synthetic
  - 3d
  - instance-segmentation
size_categories:
  - n<1K
configs:
  - config_name: default
    data_files:
      - split: train
        path: manifest/train.csv
      - split: validation
        path: manifest/validation.csv
      - split: test
        path: manifest/test.csv
---

<!-- DRAFT dataset card. Nothing has been uploaded to the Hugging Face Hub. Every number below is
read from a committed file named in the comment next to it. -->

# SparseCount-Synth

Procedural multi-view scenes for **counting distinct objects across a few photos**: 504 scenes, 6
views each, seven everyday domains, with exact instance IDs, instance masks, depth and cameras for
every view. It was built to test cross-view association ("is this the same object I saw in the other
photo?") under controlled density, occlusion, lighting and distractors. It does **not** measure
real-world accuracy.
<!-- docs/SPARSECOUNT_DATASHEET.md; configs/sparsecount/manifest.csv (504 rows); configs/sparsecount/grid.yaml (views: 6) -->

- **Code and generator:** https://github.com/shreev2703/countonce (`synth/sparsecount.py`,
  `synth/render_cpu.py`)
- **Datasheet:** `docs/SPARSECOUNT_DATASHEET.md` in the repository
- **Status:** draft card. The renders are reproducible from the committed generator and manifest.
  The upload layout below is a proposal.

## Domains

| Domain | Target (detector prompt) | What is rendered |
|---|---|---|
| `retail_shelf` | cereal box | boxes in shelf rows |
| `warehouse_boxes` | carton | cartons |
| `nursery_pots` | potted plant | pot plus foliage |
| `fruit_tree` | apple | spheres in a 3D canopy, no trunk |
| `chairs_room` | chair | seat, back, four legs |
| `bike_rack` | bicycle | two wheels plus a frame |
| `small_parts` | screw | screws |
<!-- synth/sparsecount.py PROMPTS; docs/SPARSECOUNT_DATASHEET.md "Domains and generators" -->

## How the scenes were generated

- **Grid.** 7 domains × 3 densities × 2 occlusion levels × 3 lighting levels × 2 distractor
  levels = 252 cells, 2 scenes per cell, 504 scenes in total.
- **Density.** 8, 24 or 60 targets per scene. Slot pitch is 2.4, 1.7 or 1.25 target diameters.
  Targets are jittered, yaw-randomised instances on non-overlapping layout slots, with slight
  colour variation.
- **Occlusion.** 2 small or 7 large green plane occluders inside the layout.
- **Lighting.** dim, normal or harsh: sun intensity, ambient and sun elevation. Hard shadows are
  ray-traced.
- **Distractors.** off, or 25% extra look-alike objects in other colours. They are never targets.
- **Cameras.** 6 views on a 120° azimuth arc with a random start angle, 50° field of view, a
  per-domain elevation, all looking at the layout centre. Resolution is 96 × 96.
- **Renderer.** A pure-NumPy ray caster over analytic ellipsoids and oriented boxes with a ground
  plane, Lambert shading and shadow rays. No GPU, no OpenGL, no third-party assets. Depth and IDs
  are exact. Images are flat-shaded primitives: no textures, no HDRI, no photographic noise.
- **Seeds.** Consecutive from 100000. Cell parameters come from `configs/sparsecount/grid.yaml`;
  everything else in a scene comes from its seed.
<!-- configs/sparsecount/grid.yaml; docs/SPARSECOUNT_DATASHEET.md "Controls", "Renderer", "Grid and splits" -->

Regenerate locally (CPU only):

```bash
python -m synth.sparsecount manifest                      # rewrites the frozen manifest from grid.yaml
python -m synth.sparsecount render --subset all --out data/sparsecount_full
```

## Data fields

One record per scene. In the repository each scene is one `<scene_id>.npz`:

| Field | Type | Meaning |
|---|---|---|
| `images` | uint8 (V, H, W, 3) | the V = 6 rendered views |
| `depth` | float32 (V, H, W) | camera-space z in metres (0 = sky, no hit) |
| `ids` | uint16 (V, H, W) | instance mask: 0 = ground or sky; targets 1..n, then distractors, then occluders. Masks record the nearest surface, so a fully hidden target has no pixels in that view |
| `K`, `R`, `t` | float | intrinsics and world-to-camera rotation and translation per view |
| `metadata` | JSON string | seed, domain, controls, target ids, 3D object positions, per-instance kind, centre and bounding radius, measured occlusion, target pixel fraction, visible targets per view, and `n_objects` |

The count to recover is `n_objects` (targets only).

Manifest columns (`configs/sparsecount/manifest.csv`, one row per scene): `scene_id`, `seed`,
`split`, `domain`, `density`, `occlusion`, `lighting`, `distractors`, `pilot`.
<!-- docs/SPARSECOUNT_DATASHEET.md "Outputs per scene"; configs/sparsecount/manifest.csv header -->

**Proposed Hub layout (not uploaded):** `manifest/{train,validation,test}.csv` (the manifest rows
of each split, which the dataset viewer shows) and `scenes/{train,validation,test}/<scene_id>.npz`.
The `configs` block above points the viewer at the manifest files. Load the arrays with
`numpy.load(path, allow_pickle=False)`.

## Splits

The split is a function of the scene seed alone (`sha256("sparsecount-v1:<seed>") % 100`: below 70
is train, below 85 is validation, the rest is test). It does not move if the grid grows.

| Split | Scenes | bike_rack | chairs_room | fruit_tree | nursery_pots | retail_shelf | small_parts | warehouse_boxes |
|---|---|---|---|---|---|---|---|---|
| train | 357 | 49 | 52 | 55 | 50 | 49 | 50 | 52 |
| validation | 77 | 9 | 6 | 8 | 16 | 12 | 14 | 12 |
| test | 70 | 14 | 14 | 9 | 6 | 11 | 8 | 8 |
<!-- configs/sparsecount/manifest.csv: counts of split x domain -->

The domain mix per split is uneven because the split comes from a hash. Test scenes were read
once, for final reporting.

## Reference results (test split, 70 synthetic scenes, k = 5 views)

From the repository's frozen protocol: the detector threshold was fixed on validation before test
was read. These are counting-engine results on these renders, not real-photo accuracy.

| Method | MAPE (%) | Signed error (objects) | MAE (objects) |
|---|---|---|---|
| Median per-photo count | 79.5 | -11.5 | 21.7 |
| Max per-photo count | 97.3 | -4.7 | 23.0 |
| Tracking | 97.5 | -33.3 | 33.3 |
| CountOnce v4 with true cameras and depth | 125.6 | +3.8 | 26.3 |
| CountOnce v4 (VGGT) | 140.1 | +7.7 | 29.1 |
| CountOnce v2 (VGGT) | 224.5 | +25.9 | 44.1 |
| Sum of per-photo counts | 482.7 | +79.7 | 84.4 |
<!-- bench/sparsecount/submissions/synth_only_pooled.csv -->

On these renders the detector bounds the score: even with true cameras and depth, CountOnce v4
stays above Max and Median. The repository's `docs/REPORT.md` ("SparseCount test split") has
per-domain numbers and bootstrap CIs (`bench/sparsecount/submissions/scores.csv`), plus a VLM
baseline that sees the images directly.

## Intended use

- Testing and training **cross-view association** with exact identity labels.
- Controlled sweeps over density, occlusion, lighting and distractors, the axes used to slice
  counting errors.
- Unit-scale regression tests for multi-view counting pipelines. The renderer is CPU-only and
  deterministic per seed.

## Limitations

- **Synthetic, with a large domain gap.** Flat-shaded primitives at 96 px, with no textures, noise
  or real clutter. No result on this set may be reported as a real-photo number. Detectors trained
  on photos see unrealistic inputs, so detector precision and recall here say little about real
  scenes.
- **Easier geometry than reality.** Targets never fully overlap by construction, and real piles
  are harder. There are no moving, reflective or transparent objects.
- **Six views only.** The rendered arc has 6 cameras, so evaluations use k ≤ 6. Studies at 10 or
  20 views need a re-render.
- **Occlusion levels are domain-relative.** Measured occlusion varies by domain (pilot means from
  0.025 for `fruit_tree` to 0.209 for `retail_shelf`).
  <!-- configs/sparsecount/pilot_stats.csv via docs/SPARSECOUNT_DATASHEET.md -->
- **Synthetic-only gains may not transfer.** A matcher trained on the train split scored well on
  validation but did not transfer to real trees (repository `docs/REPORT.md`, E7 and F7).

## Licence

Apache-2.0, the repository licence. All scenes are produced by the project's own code, with no
third-party assets and no gated downloads.

## Citation

If you use SparseCount-Synth, please cite the CountOnce software:

```bibtex
@software{babusreegeetha_countonce,
  author  = {Babu Sreegeetha, Shreevatson},
  title   = {CountOnce: counting objects in 3D from a few photos, without counting any object twice},
  version = {0.1.0},
  url     = {https://github.com/shreev2703/countonce},
  license = {Apache-2.0}
}
```
<!-- CITATION.cff -->
