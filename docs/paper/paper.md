# Counting unique fruit from a handful of photos: where 3D association helps, and where it breaks

*Draft v2 (Markdown, about seven pages). Research prototype, not peer reviewed. Every number sits next to an HTML comment naming the committed CSV it comes from; Status of the evidence: the triangulated v4 rerun (A2) is done and reported in section 4b; the Fuji rerun (SC8) did **not** happen, so section 8 says so instead of reporting results.*

## Abstract
We study counting the distinct objects in a static scene from k = 3 to 20 photos. CountOnce detects objects per photo (GroundingDINO), lifts them to 3D with VGGT depth and cameras, and merges detections that land at the same 3D place. On 9 FruitNeRF scenes (6 synthetic, 3 real) the merge beats the Max-per-photo baseline at k = 3, 5 and 10, but collapses at k = 20, where it over-counts. A diagnosis on the apple tree attributes the collapse to monocular depth, not to cameras or association. A tracking baseline is the best of five methods on the three real trees pooled, but not elsewhere. Five of nine scenes are limited by the detector, not by counting. Overall, 3D merging with v2 is **not** better than Max (pooled MAPE 86.8% vs 75.7%). <!-- results/pivot_a/finding.json: summary.pooled_mape co_v2_vggt=0.8677, max=0.7570 -->

A triangulated association (v4), which does not use monocular depth to decide matches, tuned leave-one-scene-out, reaches MAPE 47.5% at k = 10 (v2 62.1%, Max 74.8%) and cuts the k = 20 error from 174.3% to 72.9%, but is not better than Max at k = 20 (72.4%), is worse than v2 at k = 3, and still over-counts the apple tree at k = 20 (MAPE 142%). The engine gate is not met. <!-- results/pivot_a_v4/finding.json: summary.by_k.*.mape; results/pivot_a_v4/per_tree.csv: synth_apple k=20 -->

## 1. Sparse-view counting
Given k photos of one static scene and a text prompt, output the number of distinct physical objects. Per-photo counts are wrong in opposite directions: summing detections double-counts objects seen twice; taking the largest single-photo count misses occluded or out-of-frame objects. The question is whether sharing 3D geometry across photos fixes both, when k is small (3 to 20) instead of the 300 to 350 images used by NeRF-based fruit counters. Prior work (FruitNeRF, FruitNeRF++) evaluates with hundreds of images and reports unreliable counts below about 20 on one synthetic tree; neither evaluates below 5 views (`docs/RELATED_WORK.md`, page-cited). Liu et al. count with tracking plus SfM on video. Hypothesis: geometry-aware association beats Sum, Max, Median and tracking on the same sparse photos. We find it holds only at small k.

## 2. Method
1. **Detect.** GroundingDINO prompted with each scene's own fruit name ("apple", "pear", "lemon", "plum", "mango", "peach"; the Fuji and demo apple trees use "apple"), score threshold 0.3, untiled.
2. **Reconstruct.** VGGT gives cameras and per-pixel depth with confidence; all k photos go through one pass up to k = 20.
3. **Lift.** Each box becomes a 3D point from the median confident depth in the box.
4. **Associate (v2).** Merge detections within a radius, subject to reprojection and depth-visibility checks; two detections in one photo are never merged. The count is the number of groups.
4b. **Associate (v4).** For each pair of views, match boxes by the epipolar distance of their centres under the VGGT cameras plus DINOv2 crop similarity (Hungarian per pair); join pair matches into tracks (never two boxes of one view in a track); triangulate tracks seen in at least two views and reject those with a large reprojection error; single-view boxes fall back to depth lifting and are flagged. The merge radius scales with box size times depth. Epipolar threshold and similarity weight are tuned leave-one-scene-out (`configs/v4.yaml`, `results/v4/loso_folds.csv`).
5. **Baselines on the same detections:** Sum, Max, Median, and an in-repo Tracking baseline on the sampled photos (not video).

## 3. Experimental design
Nine FruitNeRF scenes: 6 synthetic trees and 3 real trees (Zenodo 10869455, CC BY 4.0). k in {3, 5, 10, 20}, four view samples per k, 144 runs per method, 720 runs, none failed. <!-- results/pivot_a/finding.json: sweep_check n_rows=720, n_errors=0, runs_per_method=144; per_tree.csv scenes -->
Metrics are signed error and MAPE. The scene, not the run, is the unit of analysis, since runs on a scene share detections and geometry. The analysis plan was written before the diagnosis and rerun (`docs/REPORT.md`, Analysis plan). All methods see the same sparse sampled photos.

## 4. Pivot A: v2 against the baselines
MAPE pooled over scenes and view samples. <!-- results/pivot_a/finding.json: summary.by_k[k].mape -->

| k | Sum | Max | Median | Tracking | CountOnce v2 | scenes where v2 beats Max |
|---|---|---|---|---|---|---|
| 3 | 54.8% | 77.1% | 85.0% | 90.3% | 56.3% | 9 of 9 |
| 5 | 53.5% | 78.5% | 88.3% | 84.2% | 54.4% | 9 of 9 |
| 10 | 67.6% | 74.8% | 88.5% | 70.4% | 62.1% | 7 of 9 |
| 20 | 192.7% | 72.4% | 88.2% | 68.0% | 174.3% | 2 of 9 |
| all | 92.1% | 75.7% | 87.5% | 78.2% | 86.8% | 107 of 144 runs |

<!-- results/pivot_a/finding.json: summary.by_k.{3,5,10,20}.mape, scenes_3d_beats_max; summary.pooled_mape; summary.runs_3d_beats_max=[107,144] -->
The mean per-scene advantage of v2 over Max is +0.21, +0.24 and +0.13 at k = 3, 5, 10, with the 95% CI over 9 scenes excluding 0 only at k = 3 and 5 (k = 10: -0.23 to +0.45) and at k = 20 it is -1.02 (CI -1.95 to -0.24). <!-- results/pivot_a/finding.json: summary.by_k.*.mean_scene_advantage, advantage_ci95 -->
Sum is as good as v2 at k = 3 and 5. Beating Max at small k therefore mostly reflects that Max under-counts; v2 is not clearly better than the cheapest over-counter there. Both Sum and v2 over-count at k = 20 by similar amounts.

The original v2 numbers above are unchanged; the v4 rerun follows in section 4b.

## 4b. Pivot A with v4 (leave-one-scene-out)
Same 9 scenes, same 144 runs per method, v4 settings for each scene tuned on the other eight; 864 runs in all, none failed. <!-- results/pivot_a_v4/finding.json: sweep_check n_rows=864, n_errors=0 -->

| k | v2 MAPE | v4 MAPE | Max MAPE | scenes where v4 beats Max | scenes where v4 beats v2 |
|---|---|---|---|---|---|
| 3 | 56.3% | 65.1% | 77.1% | 9 of 9 | 0 of 9 |
| 5 | 54.4% | 57.6% | 78.5% | 9 of 9 | 2 of 9 |
| 10 | 62.1% | 47.5% | 74.8% | 8 of 9 | 3 of 9 |
| 20 | 174.3% | 72.9% | 72.4% | 7 of 9 | 7 of 9 |

<!-- results/pivot_a_v4/before_after.csv: mape_v2, mape_v4, scenes_v4_better; results/pivot_a_v4/finding.json: summary.by_k.*.mape.max, v4_vs.max.scenes_a_better -->
The scene-level advantage of v4 over Max is +12.1, +20.9 and +27.3 points at k = 3, 5, 10 (95% CI over scenes excludes 0 each time) and -0.6 points at k = 20 (CI -49.6 to +39.4). v4 does not beat Sum at k = 3 (-10.3 points) or k = 5 (-4.1, CI -13.1 to +6.2). Pooled over all runs v4 is 60.8%, Max 75.7%, v2 86.8%, Sum 92.1%. <!-- results/pivot_a_v4/finding.json: summary.by_k.*.v4_vs, summary.pooled_mape -->
Gate G-A part 1 (v4 error at k = 20 no worse than at k = 10, and better than Sum and Max at k >= 5 on most scenes) is not met: v4 is 72.9% at k = 20 against 47.5% at k = 10, and only 5 of 9 scenes have k = 20 no worse than k = 10. <!-- results/pivot_a_v4/per_tree.csv: mape_co_v4_vggt by scene and k; docs/GATES.md G-A part 1 -->
On the apple tree (283 fruit) v4 makes 32.0 and 122.8 correct merges at k = 10 and 20 against 7.2 and 24.0 for v2, but also 150.5 and 330.2 false merges (v2: 4.8 and 22.2), and the k = 20 count is still 685.2. The labelling for v4 uses the detection centre, so the comparison is indicative. <!-- results/pivot_a_v4/apple_merges.csv (means over 4 samples); results/k20_diagnosis/summary.csv a_vggt k=10,20; DEVIATIONS A2 -->
v4 costs 125.5 s per tree at k = 20 against 77.6 s for v2 (44.6 vs 46.0 s at k = 10), with the same peak VRAM of 6.0 GB. <!-- results/pivot_a_v4/cost.csv -->

## 5. Diagnosis of the k = 20 collapse
Scope: apple tree only (283 fruit), 4 view samples, true poses from `transforms.json`; true IDs rebuilt from the 25 binary masks that ship, and "true depth" is a proxy (fruit-sphere depth from rebuilt centres). So condition (c') is optimistic. <!-- results/k20_diagnosis/summary.csv: gt_total=283 -->

| Condition at k = 20 | v2 count | true matches inside gate | median lift error (fruit diameters) |
|---|---|---|---|
| (a) VGGT cameras and depth | 1430 | 10% | 6.35 |
| (b) true cameras, VGGT depth | 1404 | 19% | 4.12 |
| (c') true cameras, proxy depth | 878 | 89% | 0.53 |

<!-- results/k20_diagnosis/summary.csv: a_vggt,b_truepose,c_proxydepth rows at k=20: pred_mean, match_within_gate_mean, lift_err_over_diam_median -->
Visible fruit are about 266 (so (a) over-counts about 5.4x). <!-- results/k20_diagnosis/summary.csv: gt_visible_mean=266.5, pred_over_visible a_vggt k=20 -->
Findings: perfect cameras barely change the count (1430 to 1404), so pose is not the cause; replacing depth removes most of the error (lift error 4.1 to 0.5 diameters, count down 37%); 10-frame chunks (1445) and 336 px input (1319) do not help. <!-- results/k20_diagnosis/summary.csv: a_chunk10, a_res336 at k=20 -->
Each extra view adds detections lifted several fruit diameters off, which never merge and become new instances. This motivated v4 (section 4b). Even with good depth, 878 is still 3.3x visible fruit, so association is a secondary limit. One scene, proxy depth: this is a diagnosis, not a proof for all scenes.

## 6. Tracking comparison
Tracking runs on the sampled photos, not on continuous video, so this is not a test of video tracking. Signed error / MAPE, pooled over k: <!-- results/pivot_a/tracking_table.csv -->

| Group | Sum | Max | Tracking | CountOnce v2 |
|---|---|---|---|---|
| 3 real trees | +68.4 / 101.2 | -68.9 / 68.9 | -37.3 / 55.3 | +54.6 / 90.4 |
| 6 synthetic trees | -2.7 / 87.6 | -79.1 / 79.1 | -88.5 / 89.7 | -6.8 / 85.0 |

<!-- results/pivot_a/tracking_table.csv: real and synthetic pooled columns; results/pivot_a/finding.json: summary.domain_mape -->
Tracking is best on the real trees only because it improves with k (MAPE 80.0% at k = 3, 33.4% at k = 10, 43.6% at k = 20) while Sum and v2 grow past +250% and +220% signed error at k = 20. At k = 3 and 5 it is worse than Sum and v2. On synthetic trees Max is best. We make no claim against video trackers (CountVid and DG-Net were not run).

## 7. Detector-limited scenes
We define detector-limited a priori as Max-per-photo recall below 20%. Five of nine scenes qualify: synthetic apple, lemon, mango, plum and real tree 03; peach, pear, real trees 01 and 02 are detector-adequate. <!-- results/detector_limited/recall_rule.csv: detector_limited column; REPORT SC6 table for real-tree bounds -->
On mango (GT 1150) and plum (781) max recall is 5.3% and 2.9%; precision is about 91%, so the detector is right when it fires but finds few fruit. <!-- results/detector_limited/recall_rule.csv: mango max_recall=0.0529, plum; frame precision 0.91 -->
Prompt wording is not a fix (the plain fruit name lifts apple recall from 9.0% to 33.8% but mango falls to 0.1%); tiling helps most (apple 40.0%, mango 10.9%, plum 7.7%) yet leaves mango and plum under 20%. <!-- results/detector_limited/variants.csv -->
Pooled MAPE by group, v2: adequate 82.3%, limited 90.3%; Max: 66.6% and 83.0%. <!-- results/pivot_a/tracking_table.csv: detector-adequate and detector-limited groups, pooled column -->
We cannot judge counting on these scenes: the methods are starved of detections. Whether tiled detections fix counts was not tested.

## 8. Fuji orchard (secondary)
Not done. The pre-fix Fuji-SfM run (protocol `fuji_core_v2`, 8 test trees) found Max better than v2 at k = 10 (MAE 31.1 vs 40.1), and that run predates a window-alignment fix. <!-- results/benchmark_summary.csv: fuji_sfm,max,10,mae; fuji_sfm,countonce_v2,10,mae=40.125; protocol fuji_core_v2 --> The protocol rerun (`fuji_core_v4`) is blocked because the west-overview alignment gate fails (SC8, `docs/GATES.md`). These numbers are superseded and are not evidence for or against the method.

## 9. Limits
- Nine scenes; the k = 10 advantage interval includes 0. Descriptive only. <!-- results/pivot_a/finding.json: by_k.10.advantage_ci95 -->
- One detector, one prompt, one VGGT checkpoint; detector-limited scenes measure the detector.
- The diagnosis covers one scene with a proxy for true depth.
- v4 was developed on the same nine scenes it is scored on (leave-one-scene-out tuning only); no Fuji rerun, no own captures, no held-out real photos, no video tracking, no CountVid run.
- Static scenes only; an earlier oracle-degradation panel on synthetic stand-in episodes was withdrawn (see DEVIATIONS, X3); no oracle claim is made. <!-- docs/DEVIATIONS.md: X3 -->

## References
FruitNeRF (arXiv 2408.06190), FruitNeRF++ (2505.19863), Liu et al. (1804.00307), VGGT, GroundingDINO; see `docs/RELATED_WORK.md`.
