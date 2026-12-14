# Counting unique fruit from a handful of photos: where 3D association helps, and where it breaks

*Draft v3 (Markdown). Research prototype, not peer reviewed. Every number sits next to an HTML comment naming the committed file it comes from (checked by `tests/test_paper_citations.py`). Status of the evidence: the triangulated v4 rerun (A2) is done (section 4b); next-best-view (A7), calibrated ranges (A8), the collection estimator (A9) and the VLM baseline (A12) are reported in sections 9 to 12; the Fuji rerun stopped at an alignment gate (section 13) and own-photo capture has not happened.*

## Abstract
We study counting the distinct objects in a static scene from k = 3 to 20 photos. CountOnce detects objects per photo (GroundingDINO), lifts them to 3D with VGGT depth and cameras, and merges detections that land at the same 3D place. On 9 FruitNeRF scenes (6 synthetic, 3 real) the merge beats the Max-per-photo baseline at k = 3, 5 and 10, but collapses at k = 20, where it over-counts. A diagnosis on the apple tree attributes the collapse to monocular depth, not to cameras or association. A tracking baseline is the best of five methods on the three real trees pooled, but not elsewhere. Five of nine scenes are limited by the detector, not by counting. Overall, 3D merging with v2 is **not** better than Max (pooled MAPE 86.8% vs 75.7%). <!-- results/pivot_a/finding.json: summary.pooled_mape co_v2_vggt=0.8677, max=0.7570 -->

A triangulated association (v4), which does not use monocular depth to decide matches, tuned leave-one-scene-out, reaches MAPE 47.5% at k = 10 (v2 62.1%, Max 74.8%) and cuts the k = 20 error from 174.3% to 72.9%, but is not better than Max at k = 20 (72.4%), is worse than v2 at k = 3, and still over-counts the apple tree at k = 20 (MAPE 142%). The engine gate is not met. <!-- results/pivot_a_v4/finding.json: summary.by_k.*.mape; results/pivot_a_v4/per_tree.csv: synth_apple k=20 -->

Beyond fruit, we release a synthetic multi-domain benchmark (SparseCount-Synth, seven domains, 504 scenes). In simulation with oracle association, choosing the next photo by expected uncertainty reduction lowers error over a random next photo by 0.7 points at k = 5, but the paired interval just reaches 0, so we do not claim a benefit for the parameter-free estimator. A free-tier vision-language model asked to count from 6 photos has a MAPE of 42.1% and undercounts (-31.6%). Sensitivity ranges contain the hand count on only 1 of 9 real trees at k = 3; conformal ranges reach 89% at the 80% level only by being thousands of objects wide. A collection estimator for many spots keeps its nominal 90% interval in simulation for 20 of 400 trees, and undercovers for skewed counts at small samples. No own-photo data, no held-out real photos and no video tracker are evaluated. <!-- results/nbv/paired.csv: coverage k=5; results/nbv/summary.csv; results/a12_vlm/REPORT.md: ALL row; results/calibration/coverage.csv: fruitnerf_real k=3 sensitivity, split_conformal 0.8; docs/COLLECTION_COVERAGE.md; configs/sparsecount/manifest.csv: 504 rows, 7 domains -->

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

## 8. SparseCount-Synth: multi-domain scenes and baselines
SparseCount-Synth is a procedural benchmark with exact instance IDs, masks and depth: 504 scenes over seven domains (retail shelf, warehouse boxes, nursery pots, fruit tree, chairs room, bike rack, small parts), 72 scenes each, split 357 train, 77 val and 70 test, each rendered from 6 views at 96 x 96. <!-- configs/sparsecount/manifest.csv: 504 rows; split and domain counts; docs/SPARSECOUNT_DATASHEET.md -->
Density (8, 24, 60 targets), occlusion, lighting and distractors vary by scene. The images are flat-shaded primitives from an analytic ray-caster, so this is a component test of association and counting logic, not evidence about real photos (datasheet).
All methods were then run once on the 70 test scenes under a protocol frozen on val (detector threshold chosen on val box F1 before test was read; k = 5 headline; the 9 FruitNeRF test scenes complete the 79-scene ALL row). CountOnce v4 has a MAPE of 130.6% [101.2, 163.5], worse than the per-photo Max (95.1%) and Median (80.5%). Sum over-counts heavily (433.8%, signed +42.2 objects per scene), while Max and Median under-count (signed -43.1 and -51.7). <!-- bench/sparsecount/submissions/scores.csv: ALL rows, k=5, mape and signed_error; configs/sparsecount/detector_frozen.yaml -->

Two controls locate the error. The oracle-geometry arm exists on the 70 Synth scenes only, so it is compared on those: true cameras and depth lower v4 from 140.1% to 125.6% (and v2 from 224.5% to 129.8%), so geometry is a real error source, but even with true geometry v4 stays above Max (97.3%) and Median (79.5%). With the detector at val box precision 0.33 and recall 0.32, geometry alone cannot make v4 competitive here. The frozen learned matcher (CountOnce-Match v3, trained on clean synthetic detections, run once) scores 431.7%, the same as Sum: on real detector output it merges almost nothing, as it also fails to transfer to real trees. The VLM (section 9) scores lower, 42.1%, but it sees the images directly and is not a like-for-like counting engine. The multi-domain gate (G-A part 2) is not met. A failure-source split on the validation split (77 scenes, k = 3 to 6) agrees: oracle detections remove 66% of v4's mean absolute error and perturbed-oracle geometry 22%, so the detector is the larger source and geometry the second. <!-- results/failure_sources_sparsecount.json: attribution (v4 removed_by_oracle_detections 21.85, removed_by_oracle_geometry 7.32 of mae 33.10) --> <!-- bench/sparsecount/submissions/synth_only_pooled.csv: 70 Synth scenes (scripts/pool_synth_scores.py); bench/sparsecount/submissions/scores.csv: countonce-v3, baseline-vlm ALL rows; configs/sparsecount/detector_frozen.yaml: val precision/recall; results/sparsecount_synth/v3_runs.csv; results/match_v3_real/v3_vs_v2_v4_by_k.csv -->

## 9. A free-tier VLM baseline
One call per scene to `gemini-3.5-flash-lite` (free tier, fixed prompt `count_unique.v1`, 6 photos) on the 70 SparseCount-Synth test scenes plus the 3 real FruitNeRF trees. All 73 scenes were answered, none refused. Overall MAPE is 42.1% and the signed error is -31.6%, so the model undercounts. <!-- results/a12_vlm/REPORT.md: ALL row; results/a12_vlm/predictions.csv -->

| Domain | Scenes | MAPE | Signed error |
|---|---|---|---|
| bike rack | 14 | 89.3% | -89.3% |
| nursery pots | 6 | 61.3% | -54.0% |
| small parts | 8 | 42.0% | -18.0% |
| fruit tree | 9 | 32.6% | -27.0% |
| retail shelf | 11 | 23.5% | -17.4% |
| warehouse boxes | 8 | 19.1% | -5.9% |
| chairs room | 14 | 17.6% | +4.5% |
| FruitNeRF real | 3 | 56.2% | -56.2% |

<!-- results/a12_vlm/REPORT.md: per-domain rows -->
On the three real trees at 10 photos the VLM has a MAPE of 56.2%, against 32.7% for CountOnce v4 and 32.7% for the tracking baseline, and 67.8% for Max (note the VLM saw its own sample of up to 10 photos, which is not guaranteed to be the same frames). <!-- results/a12_vlm/REPORT.md: fruitnerf:real; bench/sparsecount/submissions/scores.csv: k=10, fruitnerf:real rows -->
Sixteen of 73 replies stated a range; range detection is a regex over the end of the reply. This is one small free model, a floor and not a frontier comparison. <!-- results/a12_vlm/REPORT.md: Stated a range column -->

## 10. Next-best-view in simulation
Question: does telling the user where to take the next photo beat a random next photo? Protocol frozen before the run (`docs/NBV_PROTOCOL.md`): 147 val and test SparseCount-Synth scenes, 3 starting photos, 36 candidate poses per step, oracle association, detection probability 0.9, 3 seeds, paired scene bootstrap. Candidates are scored by the expected drop in per-object uncertainty. <!-- results/nbv/summary.csv: n_scenes=147; docs/NBV_PROTOCOL.md -->

| k | Guided MAPE | Random MAPE | Paired difference (95% CI) |
|---|---|---|---|
| 4 | 2.9% | 4.0% | -1.1 (-1.7, -0.4) points |
| 5 | 1.5% | 2.2% | -0.7 (-1.4, +0.03) points |
| 8 | 0.57% | 0.57% | 0.0 (-0.4, +0.6) points |

<!-- results/nbv/summary.csv: guided and random, coverage, k=4,5,8 mape; results/nbv/paired.csv: coverage diff_guided_minus_random, ci_low, ci_high -->
With the parameter-free coverage estimator at k = 5 the interval reaches 0, so by the frozen rule the benefit at k = 5 is not demonstrated; it is ahead at k = 4 only. With a stylised triangulation-aware estimator whose parameters were invented, guided is better at k = 4 to 7 (k = 5: 5.8% against 7.1%, paired difference -1.3 points, CI -2.0 to -0.5). <!-- results/nbv/summary.csv: triangulation k=5 guided 0.058352 random 0.071296; results/nbv/paired.csv: triangulation k=5 -->
Gains are small because random views from a ring already see most objects. The largest per-domain gaps at k = 5 are bike rack (-2.3 points) and retail shelf (-1.3). <!-- results/nbv/by_domain.csv: coverage k=5 bike_rack diff=-0.022705, retail_shelf=-0.013043 -->
This tests the viewpoint heuristic with oracle association on 96 px renders. It does not test real photos or users following the instruction.

## 11. Calibrated ranges
The pipeline reports a range from re-running with perturbed settings (a sensitivity range). On the nine FruitNeRF trees with v4 it contains the hand count on 1 of 9 trees at k = 3 (coverage 0.11), 2 of 9 at k = 5 (0.22), 5 of 9 at k = 10 (0.56) and 4 of 9 at k = 20 (0.44). <!-- results/calibration/coverage.csv: fruitnerf_real, sensitivity rows, coverage -->
Leave-one-scene-out split-conformal intervals reach 0.89 coverage at the 80% level for every k, but the mean width is between 3,487 and 4,556 objects on trees of 113 to 1,150 fruit, so they carry almost no information; Jackknife+ is about 1,400 to 1,520 wide. At the 90% level no interval exists, since eight calibration trees are fewer than the nine a finite quantile needs. <!-- results/calibration/coverage.csv: fruitnerf_real split_conformal 0.8 mean_width k=3..20; jackknife_plus; min_n_for_level=9 -->
As a method check on 100 synthetic episodes (not SparseCount-Synth) the same code reaches 0.80 and 0.90 coverage at the 80% and 90% levels, as the exchangeability guarantee predicts; this confirms the implementation only. <!-- results/calibration/coverage.csv: dag_v3_synthetic coverage 0.8000, 0.9000 -->
Nine trees is below the 15 real scenes our plan requires, so none of these is a guarantee.

## 12. Estimating a whole collection
For many spots (trees, shelves, rooms) we count a random sample of n spots, estimate the total as N times the sample mean, and give a t interval, optionally after a calibration against hand counts. A Monte Carlo check at a nominal 90% level with tolerance 3 points, 2,000 repetitions per row, gives coverage 0.894 for 20 of 400 trees (k = 8, coefficient of variation 0.4) and 0.899 for 5 of 60 shelves, but 0.940 for 3 of 12 rooms (over-covers). <!-- docs/COLLECTION_COVERAGE.md: rows 1 to 3 -->
With skewed spot counts (coefficient of variation 1.0) coverage is 0.872 for 20 of 400 trees (within tolerance), 0.829 for 5 of 60 shelves and 0.742 for 3 of 12 rooms (both under-cover). <!-- docs/COLLECTION_COVERAGE.md: skewed rows -->
We therefore treat intervals from fewer than about 10 sampled spots as optimistic; the API warns below 5. The check simulates spot counts, not real orchards: the estimator is a sampling method, and per-spot count error is not modelled here. <!-- docs/COLLECTION_COVERAGE.md: closing note -->

## 13. Fuji orchard (appendix, negative result)
The pre-fix Fuji-SfM run (protocol `fuji_core_v2`, 8 test trees) found Max better than v2 at k = 10 (MAE 31.1 vs 40.1), and that run predates a window-alignment fix. <!-- results/benchmark_summary.csv: fuji_sfm,max,10,mae; fuji_sfm,countonce_v2,10,mae=40.125; protocol fuji_core_v2 --> These numbers are superseded.
After the fix the west-overview gate passes (registration candidate 5, monotonic fraction 0.80). The rerun on the training trees then stopped after 2 of 12 configurations because 6 of 12 windows fail the a-priori 10 degree camera-rotation gate (12.7 to 14.9 degrees). No configuration could be frozen, so the test trees were not run and no Fuji number is reported. <!-- docs/GATES.md: A14 section, window table; results/fuji_tune4_s0.2_k0.3.csv -->

## 14. Limits
- Nine real and synthetic fruit scenes; the k = 10 advantage interval for v2 includes 0. Descriptive only. <!-- results/pivot_a/finding.json: by_k.10.advantage_ci95 -->
- One detector, one prompt, one VGGT checkpoint; detector-limited scenes measure the detector.
- The diagnosis covers one scene with a proxy for true depth.
- v4 was developed on the same nine scenes it is scored on (leave-one-scene-out tuning only); no working Fuji rerun, no own captures, no held-out real photos, no video tracking, no CountVid run.
- SparseCount-Synth is synthetic and 96 px, and its detector is the bottleneck there (section 8); the VLM baseline is a single free-tier model.
- The next-best-view result uses oracle association and does not show that real users benefit; the benefit for the primary estimator is not demonstrated.
- Calibrated ranges are not calibrated on real data: n = 9 and the conformal intervals are uninformatively wide.
- The collection estimator assumes a simple random sample of spots and was checked on simulated counts only.
- Static scenes only; an earlier oracle-degradation panel on synthetic stand-in episodes was withdrawn (see DEVIATIONS, X3); no oracle claim is made. <!-- docs/DEVIATIONS.md: X3 -->

## 15. Positioning against 2025-2026 work
Four recent systems bound where this work sits. **FruitNeRF++** (arXiv 2505.19863) counts fruit with a contrastive instance field after per-scene NeRF training on hundreds of images; CountOnce uses no per-scene training and targets 3 to 20 photos, a regime neither FruitNeRF paper evaluates below 5 views. **MapAnything** (arXiv 2509.13414) is a feed-forward metric reconstructor with an Apache-2.0 checkpoint; it is wired in as a backbone but not yet run, and its pre-registered test is metric object size plus count parity with VGGT (`docs/ABLATIONS_V6.md`). **CountGD++** (arXiv 2512.23351) adds negative text and visual exemplars to open-world counting; since section 8 shows the detector is the binding error on SparseCount-Synth, it is the pre-registered detector ablation (val only). **VGGT-Omega** (arXiv 2605.15195) is a successor to the reconstructor used here; not run, and its licence is unverified. Its authors reported (Aug 2026) possible benchmark contamination in an ancestor checkpoint of the released 1B model, so its paper results should be treated with care. None of these results are claimed; each is a planned or untested comparison. <!-- docs/RELATED_WORK.md: §2.0 and §2b (arXiv IDs, licences); docs/ABLATIONS_V6.md -->

The k = 20 collapse has a second, architectural reading (`docs/V4_K20_DIAGNOSIS.md`, `docs/ARCHITECTURE_AUDIT.md`): feed-forward cameras are treated as exact while their error is larger than a fruit, so a fixed reprojection gate fragments tracks as k grows. A closed-loop association (v6: robust camera refinement, a noise-calibrated gate, consensus track checks) is pre-registered against v4 and v5 under the same leave-one-scene-out protocol; it has not been run on real data. v5 (v4 with a fixed 25% trim of each track's worst boxes before the reprojection check, pre-registered) has run and failed its rule: the 9-scene mean MAPE at k = 20 falls from 72.9% to 60.0% with k = 3 to 10 unchanged within a point, but on the apple scene it still rises from 17.0% at k = 10 to 101.0% at k = 20, so it is not adopted and G-A part 1 stays unmet. <!-- results/pivot_a_v5/before_after.csv: mape_v4 (= v5); results/pivot_a_v4/before_after.csv: mape_v4; results/pivot_a_v5/per_tree.csv: fruitnerf_synth_apple; configs/pivot_a_v5.yaml: P1-P3 -->

## References
FruitNeRF (arXiv 2408.06190), FruitNeRF++ (2505.19863), Liu et al. (1804.00307), VGGT, GroundingDINO, MapAnything (2509.13414), CountGD++ (2512.23351), VGGT-Omega (2605.15195); see `docs/RELATED_WORK.md`.
