# CountOnce: 5-minute technical talk outline

Audience: ML/CV engineers or a lab meeting. Six slides plus backups. Every number comes from a
committed file, named in the comment under it, and every figure below is committed. Say losses
out loud. Related: [REPORT](REPORT.md), [K20_DIAGNOSIS](K20_DIAGNOSIS.md),
[ORACLE_EXPERIMENT](ORACLE_EXPERIMENT.md), [INTERVIEW_PREP](INTERVIEW_PREP.md).

| Time | Slide | Figure |
|---|---|---|
| 0:00-0:40 | 1. Problem | `docs/assets/tiny_inputs.png`, `docs/assets/tiny_ids_standin.png` |
| 0:40-1:30 | 2. First result: more photos made it worse | `docs/assets/pivot_a_where_3d_beats_max.png` (left panel) |
| 1:30-2:30 | 3. Depth diagnosis | `results/k20_diagnosis/k20_diagnosis.png` |
| 2:30-3:20 | 4. Fix: triangulation (v4) | `docs/assets/pivot_a_v4_where_3d_beats_max.png` (right panel) |
| 3:20-4:20 | 5. What still fails | table from `results/pivot_a_v4/before_after.csv` |
| 4:20-5:00 | 6. Next steps | none (text) |

## 1. Problem (0:00-0:40)

- Counting objects you can walk around (fruit on a tree, boxes on a shelf) from a few ordinary
  photos. A single photo misses things, but adding photos double-counts anything seen twice.
- The per-photo baselines bracket the truth. **Sum** over-counts (every overlap counted again).
  **Max** under-counts (no photo sees everything).
- Idea: put every detection into one reconstructed 3D scene (VGGT gives cameras and depth from
  the photos alone), then merge detections of the same physical object. Two detections in one
  photo are never merged.
- Show the five synthetic views, then the same five IDs across all views. Say it plainly: this
  run uses stand-in detector and cameras, so it proves the merging logic, not accuracy.

## 2. First result: more photos made it worse (0:40-1:30)

- Benchmark: 9 FruitNeRF trees (6 synthetic, 3 real, hand-counted), k = 3, 5, 10, 20 photos, 4
  view samples each.
- v2 (lift each box with VGGT depth, then match by reprojection) beats Max at k = 3, 5, 10 (MAPE
  56.3%, 54.4%, 62.1% vs 77.1%, 78.5%, 74.8%), but at k = 20 it **collapses** to 174.3% vs 72.4%.
  <!-- results/pivot_a/finding.json: finding -->
- Point at the red k = 20 column. Ask: why would more evidence make a count worse?

## 3. Depth diagnosis (1:30-2:30)

One scene (synthetic apple, 283 fruit), three conditions at k = 20, with true identities rebuilt
from true poses and masks:

- (a) VGGT cameras and depth: v2 counts 1430. Camera error is small: 2.4° rotation.
- (b) **True cameras**, VGGT depth: 1404. Perfect cameras barely help.
- (c') True cameras and a proxy for true depth: 878. True matches inside the merge gate go from
  19% to 89%. Median lift error drops from 4.12 to 0.53 fruit diameters.
<!-- results/k20_diagnosis/summary.csv: a_vggt, b_truepose, c_proxydepth at k=20 (pred_mean, cam_rot_err_deg_median, match_within_gate_mean, lift_err_over_diam_median) -->

- Takeaway: **cameras are good enough; monocular depth is not.** Each new photo adds detections
  lifted several fruit diameters off, which never merge, so the over-count grows with k (panel B).
- Caveats to say: one scene, and (c') uses proxy depth, not real true depth.

## 4. Fix: triangulate instead of trusting depth (2:30-3:20)

- v4 (`countonce/merge/triangulate.py`): for each pair of photos, match box centres by
  **epipolar distance** (using VGGT's cameras, not its depth) plus DINOv2 crop similarity, then
  Hungarian assignment. Pairwise matches are joined into tracks with **union-find** (never two
  boxes from one photo in a track). Tracks seen in 2 or more photos are **DLT-triangulated** and
  reprojection-checked. Single-view boxes fall back to depth and are flagged.
- Tuning hygiene: the epipolar threshold and similarity weight are chosen by leave-one-scene-out,
  so a scene is never scored with settings tuned on it.
- Result: k = 20 drops from 174.3% (v2) to 72.9% (v4). v4 beats Max at k = 3, 5, 10 (65.1%,
  57.6%, 47.5%).
  <!-- results/pivot_a_v4/before_after.csv; results/pivot_a_v4/finding.json -->

**Figure note:** in the committed v4 heatmap the colour bar overlaps the k = 20 column. Crop to the
right panel and read the k = 20 values from `results/pivot_a_v4/per_tree.csv` (or regenerate the
figure) before putting it on a slide.

## 5. What still fails (3:20-4:20)

| k | v2 MAPE | v4 MAPE | scenes where v4 is better |
|---|---|---|---|
| 3 | 56.3% | 65.1% | 0 of 9 |
| 5 | 54.4% | 57.6% | 2 of 9 |
| 10 | 62.1% | 47.5% | 3 of 9 |
| 20 | 174.3% | 72.9% | 7 of 9 |
<!-- results/pivot_a_v4/before_after.csv -->

- **Gate G-A ("the engine works") is not met.** v4 at k = 20 (72.9%) is still worse than at
  k = 10 (47.5%), and v4 does not beat Sum at k = 3 or 5.
  <!-- results/pivot_a_v4/finding.json; docs/GATES.md "G-A part 1: NOT met" -->
- On the apple tree at k = 20, v4 still predicts 685 for 283 fruit. Only about 27% of its merges
  join the same true fruit: it removes duplicates, but it does not associate accurately.
  <!-- results/pivot_a_v4/apple_merges.csv (k=20 means: pred, merges_true, merges_false) -->
- A pre-registered fix (v5: trim the worst 25% of each track) failed its own criterion. Apple went
  from 17.0% at k = 10 to 101.0% at k = 20. It was not adopted.
  <!-- results/pivot_a_v5/per_tree.csv; results/pivot_a_v5/before_after.csv -->
- On 70 multi-domain synthetic test scenes, v4 (140.1%) loses to Max (97.3%) and Median (79.5%),
  even with true cameras (125.6%). The detector bounds the score there.
  <!-- bench/sparsecount/submissions/synth_only_pooled.csv -->

## 6. Next steps (4:20-5:00)

- **Oracle-detection check** (pre-registered, not run). Give v4 the true boxes with the same VGGT
  geometry. If it then beats the baselines and stops rising with k, the detector is the bottleneck;
  if not, association still needs work. On Synth validation, oracle detections already remove 66%
  of v4's error, but there the geometry is a perturbed oracle, not VGGT.
  <!-- results/failure_sources_sparsecount.json: attribution v4; docs/ORACLE_EXPERIMENT.md -->
- Depending on the outcome: a stronger detector (CountGD++), or closed-loop association (v6:
  refine cameras, a noise-calibrated gate, consensus track checks). Both are pre-registered in
  `docs/ABLATIONS_V6.md`.
- Real captures across several domains (Gate G-C): none exist yet.
- Close: "Most of this project has been measuring why the simple version fails. The k = 20
  diagnosis is the result I trust most."

## Backup slides

- **A real-model failure on the toy scene:** `docs/assets/tiny_failure_real.png`. It predicts 14
  for 5 true spheres, because poor VGGT cameras on a flat, symmetric scene split one sphere into
  several IDs. This was a single run on 2026-11-25. The committed figure is its only record (no
  CSV), so present it as one example, not a measurement.
  <!-- docs/assets/tiny_failure_real.png -->
- **Next-best-view in simulation:** `docs/assets/nbv_error_vs_k.png`. Guided beats random by 0.7
  points at k = 5, but the CI [-1.36, +0.03] includes 0, so the benefit is not demonstrated.
  <!-- results/nbv/paired.csv; results/nbv/summary.csv -->
- **Cost:** v4 takes 44.6 s per tree at k = 10 and 125.5 s at k = 20 on an RTX 5070 laptop GPU,
  with peak VRAM 6.0 GB at k = 20.
  <!-- results/pivot_a_v4/cost.csv -->
- **The real demo tree** (workbench, tree 1): 12 photos, 171 detections kept, 156 objects counted,
  hand count 179. On the same photos and detections, Sum gives 178, closer than CountOnce.
  <!-- web/public/demo/fruitnerf-tree-01/comparison.json; web/public/demo/fruitnerf-tree-01/result.json -->
