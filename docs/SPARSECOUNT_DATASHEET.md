# SparseCount-Synth datasheet (A10, first slice)

Related: [[HANDOFF]] [[DECISIONS]]

Procedural multi-view counting scenes for the seven showcase domains, with exact instance IDs,
masks and depth. Everything is synthetic (own code, no third-party assets, no gated downloads), so
the data carries the repository licence. This is a **component-test dataset**: it measures
association and counting logic under controlled density and occlusion, not real-world accuracy.

## What it is for
- Training and evaluating cross-view association (A2/CountOnce-Match) with exact identity labels.
- Controlled sweeps over density, occlusion, lighting and distractors (the error-slicing axes).
- NOT evidence about real photos: no result here may be reported as a real-data number.

## Domains and generators
`retail_shelf` (cereal boxes, rows), `warehouse_boxes` (cartons), `nursery_pots` (pot + foliage),
`fruit_tree` (spheres in a 3D canopy, no trunk), `chairs_room` (seat, back, 4 legs), `bike_rack`
(two wheels + frame), `small_parts` (screws). Targets are jittered, yaw-randomised instances on
non-overlapping layout slots; colours vary slightly per instance. Prompts: `PROMPTS` in
`synth/sparsecount.py`.

## Controls (`configs/sparsecount/grid.yaml`)
| Axis | Levels | Meaning |
|---|---|---|
| density | low / medium / high | 8 / 24 / 60 targets; slot pitch 2.4 / 1.7 / 1.25 target diameters |
| occlusion | low / high | 2 small / 7 large green plane occluders placed in the layout |
| lighting | dim / normal / harsh | sun intensity, ambient, elevation; hard shadows are traced |
| distractors | off / on | 25% extra look-alike objects of other colours (ids > n_targets, never targets) |

Views: 6 cameras on a 120 degree azimuth arc (random start angle), 50 degree FOV, per-domain
elevation, looking at the layout centre. Resolution 96 x 96.

## Outputs per scene (`<scene_id>.npz`)
`images` (V,H,W,3) uint8; `depth` (V,H,W) float32 camera-space z in metres (0 = sky, no hit);
`ids` (V,H,W) uint16 instance mask (0 = ground/sky; targets 1..n, then distractors, then
occluders); `K`, `R`, `t` (world to camera); `metadata` JSON: seed, domain, controls, target ids,
3D object positions, per-instance kind/centre/bounding radius, measured occlusion
(1 - visible target pixels / visible target pixels with occluders removed), target pixel fraction,
visible targets per view. The count to recover is `n_objects` (targets only).
Masks record the nearest surface; a fully hidden target has no pixels in that view.

## Renderer
`synth/render_cpu.py`: pure-numpy ray-caster over analytic ellipsoids and oriented boxes with a
ground plane, Lambert shading and shadow rays. No GPU, no OpenGL. **Deviation from the plan:**
pyrender/trimesh were not installed and need EGL/OSMesa, so the renderer is analytic instead of
mesh-based. Consequence: depth and IDs are exact, but images are flat-shaded primitives (no
textures, no HDRI, no photographic noise). Domain randomisation knobs from `synth/recipe.py`
(blur, noise, JPEG) are not applied in this slice. `synth/recipe.py` (Kubric/BlenderProc
recipes) is unchanged and independent.

## Grid and splits
Full grid: 7 domains x 3 densities x 2 occlusion x 3 lighting x 2 distractor levels = 252 cells x 2
scenes = **504 scenes** (`configs/sparsecount/manifest.csv`, committed and frozen). The split is a
function of the scene seed alone (`sha256("sparsecount-v1:<seed>") % 100`: train < 70, val < 85,
else test), so it does not move if the grid is extended with new seeds. Full-grid split counts:
357 train / 77 val / 70 test (`tests/test_sparsecount.py` regenerates the manifest and compares it). Test scenes are
touched once for final reporting.
Seeds are consecutive from 100000; cell parameters come from the grid config, scene randomness
from the seed.

## Pilot (rendered, measured)
Lighting `normal` only, 1 scene per cell: 7 x 3 x 2 x 2 (distractors) = **84 scenes**
(56 train / 16 val / 12 test), 3.2 MB at 96 px (kept out of git; `data/` is ignored; regenerate
with `python -m synth.sparsecount render --subset pilot --out data/sparsecount_pilot`).
Per-scene stats: `configs/sparsecount/pilot_stats.csv` (committed, 84 rows).
Quarantine gates (`synth/validate.py`): 0 of 84 quarantined.

<!-- source: configs/sparsecount/pilot_stats.csv -->
| Control | Level | Measured (pilot means) |
|---|---|---|
| density | low / medium / high | visible targets per view 7.5 / 22.1 / 53.7; target pixel fraction 0.024 / 0.062 / 0.106 |
| occlusion | low / high | measured occlusion 0.013 / 0.212 |

Measured occlusion by domain (mean, both levels): retail_shelf 0.209, bike_rack 0.145,
small_parts 0.112, nursery_pots 0.106, chairs_room 0.099, warehouse_boxes 0.094, fruit_tree 0.025.
Occlusion is lowest for `fruit_tree` because occluders sit at the canopy height only partly in front of
the fruit; treat the "high" level as domain-relative.

## Known limits
- Rendering is primitive-based; the sim-to-real gap is large. Use for association logic, not
  detector evaluation (a real detector will see unrealistic textures).
- Targets are never fully overlapping by construction; real clutter piles are harder.
- Occlusion level is a recipe control; the measured value varies by scene and domain.
- No moving objects (out of scope for the product), no reflective or transparent surfaces.
- The multi-domain detector P/R table (C6 note) still needs real or realistic renders; this set
  cannot supply it.

## Full-grid status
The 504-scene render is run detached (log `logs/sparsecount_full.log`, output
`data/sparsecount_full/`, resumable) and is tracked in `docs/GATES.md` if it outlives the session.

## Regenerating
```
python -m synth.sparsecount manifest                     # rewrite the frozen manifest from grid.yaml
python -m synth.sparsecount render --subset all --out data/sparsecount_full
```
Changing `grid.yaml` or the generator changes scenes: bump `GENERATOR_VERSION` and re-freeze.
