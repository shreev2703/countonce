# CountOnce write-up (skeleton)

Status: skeleton, 2026-12-09. Every number below sits next to an HTML comment naming the CSV or JSON it was
copied from. A cell reads `TODO: fill from results` only where the producing task is `[!]` in
`TASKS_OVERNIGHT.md` (R1, R2, R3 full sweep, R4, R5, R7, R9). Nothing here is estimated or recalled unsourced.


> **Read this first.** All Fuji-SfM numbers currently on disk use protocol `fuji_core_v2`, produced before the
> window-alignment fix (`docs/RESULTS_FUJI_ANALYSIS.md`, "Known problem"). They are kept below as a labelled
> *pre-R1 reference* and are **not** the result of this report. The result tables (R1, R5, R7) are empty until
> the joint rerun (R1) and the frozen-config test run (R5) are done.

## Abstract

CountOnce counts unique objects (here, apples on a tree) from a small set of photos of one static scene by detecting
objects per image, lifting detections to 3D with a feed-forward reconstruction (VGGT), and merging detections
of the same object across views. The hypothesis under test (PLAN §2.4) is that geometry-aware association
improves unique-object counting from sparse views over per-image baselines (Sum, Max, Median), over simple 3D
clustering (v1), and over video tracking.

Status of the evidence: TODO: fill from results (R1, R5, R7 are blocked, see `docs/GATES.md`). The only
real-data evidence so far is the pre-R1 Fuji-SfM run, which is mixed: gate G3 is recommended *not met*, and
the per-image Max baseline has the lowest MAE at k=10
<!-- results/benchmark_summary.csv: fuji_sfm,max,10,mae = 31.06; countonce_v2,10,mae = 40.12 (protocol fuji_core_v2, superseded) -->.
No claim of superiority over video tracking is made: CountVid and DG-Net were not run, and the in-repo tracking baseline is best on the 3 real FruitNeRF trees pooled (Pivot A).

## Problem

Given k photos of one scene (association is order-invariant given a reconstruction; end-to-end counts can still change with photo order because VGGT is order-sensitive) and a text prompt ("apple"), output one integer: the number of distinct
physical objects, with an uncertainty range. Per-image detectors count each object once per view in which it
appears, so naive sums over-count, and taking the maximum over images under-counts occluded objects. Headline
metrics are count metrics (MAE, signed bias, MAPE with 95% bootstrap CIs over trees); association F1 is used
only to explain errors (PLAN §9.4).

## Method

Pipeline (see `docs/EXPLAINER.md`, `docs/MODEL_CARD.md`):

1. **Detection.** Open-vocabulary detector (GroundingDINO via Hugging Face) with a score threshold.
   Tiled detection is the R3 candidate and is not yet part of the frozen config.
2. **Reconstruction.** VGGT per window gives camera poses and per-pixel depth/confidence; COLMAP is an
   alternative backbone.
3. **Lifting.** Each detection is lifted to a 3D point by the median over confident depth pixels in its box.
4. **Association.** v1: 3D clustering with merge radius `k`. v2: adds reprojection and depth-consistency
   gates. sync: cycle-consistent synchronization on top of pairwise scores. v3: learned matcher trained on
   synthetic data only.
   v4 (geometric, triangulated) is what v1.0 counts with. `assoc: learned` is a plug-in point only: v1.0 uses
   geometric matching and a learned matcher is in progress; its `score_pairs` contract and Pivot A usage are in
   docs/ARCHITECTURE.md (Q8).
5. **Count and interval.** Number of merged instances, plus a sensitivity range (not a coverage claim).

Baselines computed from the same detections: Sum (all detections), Max (largest per-image count), Median.

## Experimental setup

- **Dataset:** Fuji-SfM, 8 test trees x 2 sides = 16 windows per k, k in {3, 5, 10, 20} photos
  <!-- results/benchmark_summary.csv: n=8 trees per cell -->. Settings are frozen on training-split trees
  before test trees are touched (`configs/fuji_core.yaml`: score 0.2, merge_k 0.3).
- **Protocol in the on-disk results:** `fuji_core_v2` <!-- results/benchmark_summary.csv protocol column -->,
  superseded by the R1 rerun (protocol name TODO: fill from results).
- **Uncertainty:** 95% percentile bootstrap over trees, 1000 resamples in the Fuji report
  <!-- docs/RESULTS_FUJI.md header --> (benchmark CSV `low`/`high` columns).
- **Zero-shot set:** FruitNeRF (CC BY 4.0, Zenodo 10869455), loader in `bench/datasets/fruitnerf.py`. Data is
  not downloaded, so no FruitNeRF number exists (R7 blocked).
- **Compute:** RTX 5070 Laptop GPU, torch 2.11.0+cu128 <!-- docs/GATES.md R5 entry -->.

## Results

### R1: joint Fuji rerun after the alignment fix

TODO: fill from results (R1 is `[!]`: blocked, see `docs/GATES.md`, "R1 joint Fuji rerun"). Expected source:
`results/benchmark_summary.csv` with the new protocol name.

| Method | k=3 MAE [CI] | k=5 MAE [CI] | k=10 MAE [CI] | k=20 MAE [CI] |
|---|---|---|---|---|
| countonce_v1 | TODO: fill from results | TODO: fill from results | TODO: fill from results | TODO: fill from results |
| countonce_v2 | TODO: fill from results | TODO: fill from results | TODO: fill from results | TODO: fill from results |
| countonce_sync | TODO: fill from results | TODO: fill from results | TODO: fill from results | TODO: fill from results |
| countonce_v3 | TODO: fill from results | TODO: fill from results | TODO: fill from results | TODO: fill from results |
| Sum / Max / Median | TODO: fill from results | TODO: fill from results | TODO: fill from results | TODO: fill from results |

#### Pre-R1 reference (protocol `fuji_core_v2`, superseded, shown only so the gap is visible)

MAE in apples, estimate [95% CI], n = 8 trees.
<!-- All cells: results/benchmark_summary.csv, dataset=fuji_sfm, metric=mae, protocol=fuji_core_v2 (same values in results/bench.csv via bench.fuji_report, docs/RESULTS_FUJI.md) -->

| Method | k=3 | k=5 | k=10 | k=20 |
|---|---|---|---|---|
| countonce_v1 | 61.6 [21.7, 110.1] | 67.2 [27.2, 114.8] | 52.6 [39.4, 69.9] | 100.0 [66.1, 130.1] |
| countonce_v2 | 62.8 [22.4, 111.8] | 65.7 [25.1, 113.5] | 40.1 [28.0, 53.0] | 101.8 [68.2, 135.1] |
| countonce_sync | 61.7 [21.7, 110.1] | 66.8 [26.8, 114.4] | 41.7 [29.0, 55.9] | 102.2 [69.2, 134.2] |
| countonce_v3 | 61.1 [21.2, 109.0] | 68.1 [28.0, 115.4] | 65.6 [49.7, 85.8] | 149.8 [117.4, 189.0] |
| sum | 61.0 [21.1, 108.9] | 68.2 [28.1, 115.6] | 68.2 [51.9, 88.9] | 157.4 [120.2, 203.1] |
| max | 66.2 [23.7, 118.8] | 60.1 [17.7, 110.4] | 31.1 [14.1, 50.2] | 153.8 [109.8, 187.3] |
| median | 72.6 [26.8, 127.4] | 57.9 [14.4, 111.5] | 43.8 [21.4, 67.3] | 185.0 [139.1, 219.5] |

Reading (from `docs/RESULTS_FUJI_ANALYSIS.md`, same rows): v2 beats v1 on MAE only at k=10 (paired diff -12.5,
CI [-20.5, -4.6]) <!-- docs/RESULTS_FUJI.md paired table, from results/bench.csv -->; Max has the lowest MAE at
k=10; at k=3 and k=5 all methods are within noise. Gate G3 is recommended not met.

### R5: frozen R3+R4 config on the test trees

TODO: fill from results (R5 is `[!]`: no frozen config exists because R2, R3, R4 are `[!]`; see `docs/GATES.md`).
Expected sources: `results/benchmark_summary.csv` (new protocol), k=10 failure breakdown CSV.

| Method | k | MAE [CI] | signed bias | paired diff vs best baseline |
|---|---|---|---|---|
| v2 | 3, 5, 10, 20 | TODO: fill from results | TODO: fill from results | TODO: fill from results |
| sync | 3, 5, 10, 20 | TODO: fill from results | TODO: fill from results | TODO: fill from results |
| Sum / Max / Median | 3, 5, 10, 20 | TODO: fill from results | TODO: fill from results | TODO: fill from results |

### R7: FruitNeRF zero-shot

TODO: fill from results (R7 is `[!]`: `data/fruitnerf/` not downloaded and R5 config not frozen; see
`docs/GATES.md`). Expected source: `fruitnerf` block of `results/benchmark_summary.csv`. No published
FruitNeRF numbers are quoted here because their table citations were not verified.

| Method | k=10 MAE [CI] | k=20 MAE [CI] | wall-clock per scene |
|---|---|---|---|
| CountOnce (frozen R5 config, prompt only changed) | TODO: fill from results | TODO: fill from results | TODO: fill from results |
| Sum / Max / Median | TODO: fill from results | TODO: fill from results | TODO: fill from results |

### R8: error versus number of photos

The figure itself is not committed (`results/` is ignored by git); `bench/figures.py::fig_error_vs_views` regenerates it under `results/figures/`.

Generated by `bench/figures.py::fig_error_vs_views` from `results/benchmark_summary.csv`; the website copy is
`web/content/benchmark/error_vs_views.json`. The figure currently plots the pre-R1 `fuji_core_v2` rows
(table above), so it must be regenerated after R1 and R5. Shape in the current data: MAE is lowest at k=10
for v2, v1, sync, Max and Median, and highest at k=20 for every method
<!-- results/benchmark_summary.csv, rows in the table above -->.

## Ablations

### R2: detector precision/recall baseline (training split)

TODO: fill from results. the R2 train CSV (`detector_pr_fuji_train`) does not exist (checked 2026-12-10): the
GPU sweep has not completed because `scripts/run_cv_gpu_sweeps.sh` refuses to start while the west overview
fails the validity gate (see "R1 readiness" below). The 2026-12-08 partial CSV is quarantined in
`results/stale_pre_overview_gate/` and is not quoted.

### R3: detector tiling (per-frame precision/recall, training split)

TODO: fill from results. the R3 sweep CSV and the frozen tiled config do not
exist (checked 2026-12-10), so no tiling conclusion is drawn. The earlier partial sweep was withdrawn
(2026-12-09): its west frames were scored against GT projected through the degenerate `fuji_core_v3` west
overview, where every training tree falls into the same window. `scripts/run_cv_gpu_sweeps.sh` refuses to
sweep a side that fails the gate.

### R4: ghost filter (`hallucination: drop`)

TODO: fill from results. the R4 ghost-sweep CSV does not exist (checked 2026-12-10), so the
train-split signed bias at k=10 and the frozen ghost settings are not available.

### R1 readiness (west-overview gate, no R5)

State on 2026-12-10, from `run_fuji_core.py check-overview` on the saved overviews
<!-- runs/fuji_core overview_east.json / overview_west.json, check-overview output 2026-12-10 -->:

| Side | Gate | Detail |
|---|---|---|
| east | ok | |
| west | FAIL | camera span 0.87 m vs 10.40 m GT row (needs >= 0.5x); monotonic fraction 0.54 (needs >= 0.75); Tree01-06 share window 259 and Tree08-11 share window 0 |

So the west overview frame is still degenerate, R2-R4 are not summarized (above), and R5 must not run. Only the
east side passes; `CV_SIDES=east scripts/run_cv_gpu_sweeps.sh` would sweep east alone, but a joint rerun needs west.

Manual order (each step is GPU time, nothing here was run by this task):

1. Rebuild the west overview and re-check the gate. Stop here if west still fails.
   <!-- check-overview thresholds 0.5x span, 0.75 monotonic: bench/fuji_core.py overview_problems -->
   ```
   PYTHONPATH=. .venv/bin/python scripts/run_fuji_core.py overview --sides west --force
   PYTHONPATH=. .venv/bin/python scripts/run_fuji_core.py check-overview
   ```
   The registration change that prefers candidates whose camera path passes the gate is in place but untested
   on GPU; if west still fails, the fix belongs in `register_to_gt` candidate selection (log it in `docs/GATES.md`).
2. Only after both sides pass, run R2 -> R3 -> R4 on the training trees (resumable, detached):
   ```
   setsid nohup scripts/run_cv_gpu_sweeps.sh > runs/cv_sweeps/driver.log 2>&1 &
   ```
3. R1 (`fuji_core_v4`): set `PROTOCOL = "fuji_core_v4"` in `bench/fuji_core.py`, add `"fuji_core_v3"` to
   `STALE_PROTOCOLS`, re-tune on the training trees with the `run_fuji_core.py bench --split val` grid
   printed by `scripts/run_cv_gpu_sweeps.sh` (`print_r1`), and refreeze `configs/fuji_core.yaml`.
4. R5, once, only after steps 1-3 pass and the frozen config is committed:
   ```
   PYTHONPATH=. .venv/bin/python scripts/run_fuji_core.py bench --split test --ks 3 5 10 20 --assocs v1 v2 sync v3 --budget-min 600
   PYTHONPATH=. .venv/bin/python -m bench.fuji_report && (cd web && npm run sync:results)
   ```
   Never re-run the test split to tune anything; Tree01-08 are read once.

### Association variants

From the pre-R1 table: sync is within 1.6 apples of v2 at every k, and v3 (synthetic-only training) is worse
than v2 at k=10 (paired diff 25.5 [9.8, 40.2]) <!-- docs/RESULTS_FUJI.md paired table; results/bench.csv -->.
Synthetic component results are in `docs/RESULTS_V3_SYNTH.md`
<!-- results/synth_component_summary.csv, results/v3_capped_synth_eval.csv -->.

## Pivot A: controlled FruitNeRF sweep (F1)

**Finding.** On 9 FruitNeRF scenes (6 synthetic, 3 real), CountOnce v2 (VGGT) beats the Max-per-photo baseline at k = 3, 5, 10 views (MAPE 56.3%, 54.4%, 62.1% vs 77.1%, 78.5%, 74.8%) but loses at k = 20 (174.3% vs 72.4%), so 3D association is not better than Max overall (86.8% vs 75.7% pooled over all runs).
Tracking is the best of the five methods on the 3 real trees pooled (55.3% vs Max 68.9% and v2 90.4%), but not at k = 3 or 5 (Sum and v2 are better there) and not on the synthetic trees, where Max is better.
<!-- results/pivot_a/finding.json, per_tree.csv, per_seed.csv (bench.pivot_a_report) -->

<!-- results/pivot_a/finding.json, made by `python -m bench.pivot_a_report` from results/pivot_a/sweep.csv -->

Check: `results/pivot_a/sweep.csv` has 720 rows, 0 errors (all `status=ok`), and the same
144-run grid for each of `sum`, `max`, `median`, `tracking` and `co_v2_vggt` (9 scenes x k in 3, 5, 10, 20 x 4
view samples).
Metric: mean absolute percentage error (MAPE) of the unique-object count, averaged over the view samples.
<!-- results/pivot_a/finding.json, per_tree.csv, per_seed.csv (bench.pivot_a_report) -->

![Where 3D beats Max](assets/pivot_a_where_3d_beats_max.png)

*MAPE(Max) minus MAPE(CountOnce v2) per scene and k, in points (blue = 3D better); the colour bar uses the units printed in the cells (MAPE points, clipped at ±100).*
<!-- docs/assets/pivot_a_where_3d_beats_max.png, made by bench.pivot_a_report from results/pivot_a/per_tree.csv -->

| k | Max MAPE | v2 MAPE | scenes where v2 beats Max | mean scene advantage (points) [95% CI, scenes bootstrapped] |
|---|---|---|---|---|
| 3 | 77.1% | 56.3% | 9 of 9 | +20.8 [+11.4, +30.8] |
| 5 | 78.5% | 54.4% | 9 of 9 | +24.1 [+14.1, +34.0] |
| 10 | 74.8% | 62.1% | 7 of 9 | +12.7 [-23.4, +44.6] |
| 20 | 72.4% | 174.3% | 2 of 9 | -101.9 [-195.5, -24.4] |
<!-- results/pivot_a/finding.json, per_tree.csv, per_seed.csv (bench.pivot_a_report) -->

Per tree, MAPE in percent as `Max / v2` (`results/pivot_a/per_tree.csv`, all five methods):
<!-- results/pivot_a/finding.json, per_tree.csv, per_seed.csv (bench.pivot_a_report) -->

| scene | domain | true count | k=3 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|---|
| real_tree_01 | real | 179 | 79 / 60 | 71 / 21 | 71 / 37 | 68 / 167 |
| real_tree_02 | real | 113 | 57 / 21 | 56 / 22 | 53 / 133 | 47 / 383 |
| real_tree_03 | real | 291 | 84 / 64 | 83 / 46 | 79 / 18 | 78 / 113 |
| synth_apple | synthetic | 283 | 60 / 10 | 61 / 40 | 61 / 136 | 58 / 405 |
| synth_lemon | synthetic | 326 | 76 / 55 | 78 / 47 | 80 / 10 | 75 / 115 |
| synth_mango | synthetic | 1150 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 99 |
| synth_peach | synthetic | 152 | 73 / 58 | 92 / 77 | 61 / 13 | 61 / 81 |
| synth_pear | synthetic | 250 | 68 / 43 | 69 / 45 | 71 / 25 | 68 / 131 |
| synth_plum | synthetic | 781 | 98 / 97 | 97 / 92 | 97 / 87 | 96 / 73 |
<!-- results/pivot_a/finding.json, per_tree.csv, per_seed.csv (bench.pivot_a_report) -->

Per view sample (pooled over scenes and k, `results/pivot_a/per_seed.csv`): Max is 75.5, 75.7, 75.6 and 76.1%
for `random0`, `random1`, `random2` and `even`; v2 is 86.0, 87.3, 91.3 and 82.5%. v2 beats Max in 107 of 144 individual runs.
The sign of the k-dependence does not change with the view sample.
<!-- results/pivot_a/finding.json, per_tree.csv, per_seed.csv (bench.pivot_a_report) -->

By domain (pooled over k): on the 6 synthetic trees Max is 79.1% and v2 85.0%; on the 3 real
trees Max is 68.9%, v2 90.4% and Tracking 55.3%.
<!-- results/pivot_a/finding.json, per_tree.csv, per_seed.csv (bench.pivot_a_report) -->

**Tracking comparison (SC5).** Signed error is (predicted - true) / true, so negative means undercount; each cell is
`signed / MAPE` in percent, averaged over the 4 view samples per scene and then over scenes
(`results/pivot_a/tracking_table.csv`, from `python -m bench.tracking_table`). Real and synthetic are separate.
<!-- results/pivot_a/tracking_table.csv (bench.tracking_table) -->

**Real (3 scenes)**: signed error / MAPE, in percent; lowest MAPE per column in bold.
<!-- results/pivot_a/tracking_table.csv (bench.tracking_table) -->

| method | k=3 | k=5 | k=10 | k=20 | pooled |
|---|---|---|---|---|---|
| Sum | **-44.6 / 45.2** | **-13.6 / 27.9** | +75.3 / 75.3 | +256.5 / 256.5 | +68.4 / 101.2 |
| Max | -73.3 / 73.3 | -69.9 / 69.9 | -67.8 / 67.8 | -64.4 / 64.4 | -68.9 / 68.9 |
| Median | -83.4 / 83.4 | -83.8 / 83.8 | -82.9 / 82.9 | -82.7 / 82.7 | -83.2 / 83.2 |
| Tracking | -80.0 / 80.0 | -64.2 / 64.2 | **-29.4 / 33.4** | **+24.4 / 43.6** | **-37.3 / 55.3** |
| CountOnce v2 | -48.1 / 48.1 | -16.9 / 29.7 | +62.4 / 62.6 | +221.1 / 221.1 | +54.6 / 90.4 |
<!-- results/pivot_a/tracking_table.csv (bench.tracking_table) -->

**Synthetic (6 scenes)**: signed error / MAPE, in percent; lowest MAPE per column in bold.
<!-- results/pivot_a/tracking_table.csv (bench.tracking_table) -->

| method | k=3 | k=5 | k=10 | k=20 | pooled |
|---|---|---|---|---|---|
| Sum | **-59.6 / 59.6** | **-52.0 / 66.3** | -3.1 / 63.8 | +104.0 / 160.7 | -2.7 / 87.6 |
| Max | -79.1 / 79.1 | -82.8 / 82.8 | -78.3 / 78.3 | **-76.3 / 76.3** | **-79.1 / 79.1** |
| Median | -85.9 / 85.9 | -90.5 / 90.5 | -91.3 / 91.3 | -90.9 / 90.9 | -89.7 / 89.7 |
| Tracking | -95.5 / 95.5 | -94.2 / 94.2 | -88.9 / 88.9 | -75.5 / 80.2 | -88.5 / 89.7 |
| CountOnce v2 | -60.4 / 60.4 | -53.3 / 66.7 | **-6.7 / 61.8** | +93.4 / 150.9 | -6.8 / 85.0 |
<!-- results/pivot_a/tracking_table.csv (bench.tracking_table) -->

Where Tracking wins: on the 3 real trees at k = 10 (33.4% vs Sum 75.3%, v2 62.6%, Max 67.8%) and k = 20 (43.6% vs
Max 64.4%), and pooled over k (55.3% vs Max 68.9%, v2 90.4%). It does not win at k = 3 or 5 on real trees (Sum and v2 are
better), and it never wins on synthetic trees: pooled it ties Median (89.7%) and trails Max (79.1%) and v2 (85.0%); at k = 20 it
is within 4 points of Max (80.2% vs 76.3%). Tracking undercounts at every k on synthetic trees, and on real trees up to k = 10;
only at real k = 20 does it overshoot (+24.4%). Three real trees is a small sample, so the real-tree win is descriptive.
<!-- results/pivot_a/tracking_table.csv (bench.tracking_table) -->

*Input type.* Every method, Tracking included, gets the same sampled frames: k photos picked by the view sample
(`random0`-`random2` or `even`), in capture order. With k = 3 to 20 photos taken from a whole tree, consecutive
frames are far apart, which is a hard case for a frame-to-frame tracker. Continuous video has small gaps between frames, which is
what trackers are built for, so Tracking would probably do better there. That was **not run**: FruitNeRF ships image sets,
not continuous video, and a dense-frame rerun of the tracker is not cheap here. The comparison above is therefore for sparse
photos only, and says nothing about tracking on video.
<!-- results/pivot_a/tracking_table.csv (bench.tracking_table) -->



### Detector-limited scenes (SC6)

**Group rule (SC7, applied blindly).** A scene is detector-limited if Max-per-photo recall is below 20%:
recall = (correct detections in the best of the k sampled photos) / (true object count of the whole scene),
averaged over k in {3, 5, 10, 20} and the 4 view samples; score 0.3, untiled. **Prompt caveat (X4 audit):** the Pivot A sweep prompted each scene with its own fruit name, but this SC6/SC7 recall was measured with the generic prompt "fruit", a different detector input; the group split is therefore descriptive and was not re-derived with the sweep prompt (see DEVIATIONS, X4).
Per-frame truth on the synthetic scenes is the connected components of the FruitNeRF semantic mask (a lower bound on
visible fruit, since touching fruit merge); a detection is correct if its box centre falls on a not-yet-matched
component. The 3 real trees have no per-frame masks, so their value is an upper bound
(min(Max predicted count, GT) / GT); a real scene above 20% by that bound cannot be called limited.
<!-- results/detector_limited/recall_rule.csv (bench.detector_limited rule) -->

| Scene | GT | Max recall | Detections / frame | Visible fruit / frame | Per-frame recall | Per-frame precision | Group |
|---|---|---|---|---|---|---|---|
| synth apple | 283 | 9.0% | 12.8 | 185.6 | 6.3% | 90.6% | limited |
| synth lemon | 326 | 17.4% | 30.0 | 115.9 | 24.3% | 94.0% | limited |
| synth mango | 1150 | 5.3% | 36.0 | 224.6 | 14.6% | 91.2% | limited |
| synth peach | 152 | 45.2% | 36.4 | 122.1 | 27.8% | 93.3% | adequate |
| synth pear | 250 | 28.0% | 27.4 | 111.0 | 23.1% | 93.4% | adequate |
| synth plum | 781 | 2.9% | 10.8 | 248.4 | 4.0% | 91.9% | limited |
| real tree 01 | 179 | <= 27.8% (bound) | | | | | adequate |
| real tree 02 | 113 | <= 46.7% (bound) | | | | | adequate |
| real tree 03 | 291 | <= 18.9% (bound) | | | | | limited |
<!-- results/detector_limited/recall_rule.csv -->

Mango and plum are limited, as expected, and so are apple, lemon and real tree 03 by the rule; none was added
by hand. The detector is precise (about 90% of detections hit a real fruit) but finds only 4-15% of the visible
fruit on mango, plum and apple, so the counting methods are starved of detections, not wrong about geometry.

**Prompt variants and tiling (one try, these scenes only; the sweep config is unchanged).** Max recall by the same
definition, untiled unless noted (per-frame recall / precision in `variants.csv`). The mango variants are the three
the task named; for the other scenes the analogous prompts were used ("<fruit>", "<fruit> fruit", "<colour> fruit")
and the tiled column is R3 tiling (640 px tiles, 20% overlap, NMS merge, full frame included) with the main prompt.
<!-- results/detector_limited/variants.csv (bench.detector_limited variants) -->

| Scene | "fruit" (SC6 probe; not the sweep prompt) | "<fruit>" | "<fruit> fruit" | "<colour> fruit" | "fruit" + tiling | "<fruit>" + tiling |
|---|---|---|---|---|---|---|
| apple | 9.0% | 33.8% | 4.0% | 0.5% (red) | 40.0% | 43.6% |
| lemon | 17.4% | 21.0% | 11.1% | 11.3% (yellow) | 27.2% | 30.3% |
| mango | 5.3% | 0.1% | 2.8% | 0.1% (green) | 10.9% | 3.7% |
| plum | 2.9% | 3.2% | 2.5% | 1.7% (purple) | 7.7% | 8.8% |
<!-- results/detector_limited/variants.csv -->

What this shows: tiling is the only variant that helps on every scene (per-frame recall, main prompt: apple 6% to 45%,
lemon 24% to 45%, mango 15% to 32%, plum 4% to 13%) at a cost of 2-8x more detections per frame and up to 6 points of precision (precision rises on plum).
Prompt wording is not a fix: the plain fruit name lifts apple and lemon but collapses mango (0.1%: the detector
almost never fires on "mango"), and colour prompts are worse everywhere. Even the best variant leaves mango at 11% and
plum at 9% Max recall, still under the 20% line, so both stay in the detector-limited group. Nothing here re-ran the
counting pipeline with the new settings, and none is promoted to the main config: the variants were chosen on the same
scenes they are reported on, so they are descriptive. Whether tiled detections would fix the counts is untested.

<!-- results/detector_pr_domains.csv (bench.detector_pr_domains) -->
**Per-domain detector precision / recall (C6).** `results/detector_pr_domains.csv` (`bench.detector_pr_domains`) pools the
per-frame P/R already on disk: real Fuji-SfM apple trees (`bench.detector_pr`, GDINO-tiny, thresholds 0.1-0.3) and the six
synthetic FruitNeRF scenes (SC6 rule run, prompt "fruit", score 0.3). The two use different ground-truth rules, so compare
within a domain only. Synthetic precision is about 91-94% with recall 4-28%; on the real Fuji trees both are near zero at
0.3 (precision 5% at threshold 0.1, recall 5%). **SparseCount-Synth pilot, per domain (D3).** `python -m bench.detector_pr_domains --pilot` (`bench/detector_pr_pilot.py`):
pilot test split (12 scenes, 5 views each; view 0 holds the exemplar and is not scored), frozen `Config` defaults (score 0.3,
exemplar size band 0.5-2.0), nothing tuned. The pilot has no `warehouse_boxes` test scene, so that row is from the val split.
GT = bbox of each visible target instance, IoU >= 0.5. Cells are precision % / recall % at 0.3.

| domain (split) | GDINO prompt | OWLv2 prompt | OWLv2 exemplar | OWLv2 both | exemplar recall @0.05 |
|---|---|---|---|---|---|
| bike_rack (test) | 0 / 0 | - / 0 | 24 / 57 | 24 / 57 | 58 |
| chairs_room (test) | 8 / 0 | - / 0 | 22 / 66 | 22 / 66 | 66 |
| fruit_tree (test) | 95 / 12 | - / 0 | 40 / 89 | 40 / 89 | 89 |
| nursery_pots (test) | 0 / 0 | - / 0 | 31 / 12 | 31 / 12 | 58 |
| retail_shelf (test) | 0 / 0 | - / 0 | 37 / 46 | 37 / 46 | 58 |
| small_parts (test) | 0 / 0 | - / 0 | 38 / 75 | 38 / 75 | 78 |
| warehouse_boxes (val) | 8 / 0 | - / 0 | 33 / 41 | 33 / 41 | 61 |

Findings. (1) **Exemplar beats prompt in every domain except fruit** (GDINO "fruit" 95/12 at 0.3, but 51/85 at the 0.05 floor,
so GDINO is just badly calibrated; its scores rarely reach 0.3 on these flat 96 px renders). (2) **`both` equals `exemplar`
here**: OWLv2 text scores never exceed 0.3 (and mostly stay under the 0.05 floor) on flat-shaded primitives, so the text half
adds nothing; mode comparison cannot separate them on this set. (3) Exemplar precision is low (22-40%) because crowded scenes
yield many partial/merged boxes. Caveats: images are analytic flat-shaded primitives at 96 px upscaled 4x, not realistic, so
this says little about real-photo detector quality; run on CPU (v4run held the GPU); the OWLv2 image-guided path was exercised
on a real model here for the first time (needed two transformers-5 API fixes). Per-scene rows: `results/detector_pr_domains.csv`.
<!-- results/detector_pr_domains.csv -->

**Group split in the tables.** Scene is still the unit. The group is fixed by the rule above, not by CountOnce results.
Detector-limited: synth apple, lemon, mango, plum, real tree 03 (5 scenes). Detector-adequate: synth peach, pear,
real tree 01, 02 (4 scenes). Same format as the SC5 tables above (signed error / MAPE, percent); the all-scenes
numbers and the real / synthetic tables remain, and the groups are an additional split.
<!-- results/pivot_a/tracking_table.csv (bench.tracking_table), groups from results/detector_limited/recall_rule.csv -->

**Detector-adequate group (4 scenes)**: signed error / MAPE, in percent; lowest MAPE per column in bold.
<!-- results/pivot_a/tracking_table.csv (bench.tracking_table) -->


| method | k=3 | k=5 | k=10 | k=20 | pooled |
|---|---|---|---|---|---|
| Sum | **-41.9 / 42.3** | **-28.1 / 39.3** | +55.6 / 61.1 | +221.9 / 221.9 | +51.9 / 91.2 |
| Max | -69.2 / 69.2 | -72.0 / 72.0 | -64.0 / 64.0 | **-61.1 / 61.1** | **-66.6 / 66.6** |
| Median | -81.5 / 81.5 | -86.7 / 86.7 | -87.2 / 87.2 | -86.8 / 86.8 | -85.5 / 85.5 |
| Tracking | -88.2 / 88.2 | -77.7 / 77.7 | -56.8 / 59.8 | -22.7 / 73.7 | -61.3 / 74.8 |
| CountOnce v2 | -45.5 / 45.5 | -31.4 / 41.1 | **+44.6 / 52.0** | +190.7 / 190.7 | +39.6 / 82.3 |

**Detector-limited group (5 scenes)**: signed error / MAPE, in percent; lowest MAPE per column in bold.
<!-- results/pivot_a/tracking_table.csv (bench.tracking_table) -->


| method | k=3 | k=5 | k=10 | k=20 | pooled |
|---|---|---|---|---|---|
| Sum | **-64.7 / 64.8** | **-48.1 / 64.8** | -3.0 / 72.9 | +101.2 / 169.3 | -3.7 / 92.9 |
| Max | -83.5 / 83.5 | -83.7 / 83.7 | -83.4 / 83.4 | -81.4 / 81.4 | -83.0 / 83.0 |
| Median | -87.9 / 87.9 | -89.5 / 89.5 | -89.6 / 89.6 | -89.3 / 89.3 | -89.1 / 89.1 |
| Tracking | -92.0 / 92.0 | -89.4 / 89.4 | -78.9 / 78.9 | **-57.8 / 63.5** | **-79.5 / 80.9** |
| CountOnce v2 | -65.0 / 65.0 | -48.9 / 65.1 | **-6.3 / 70.1** | +92.2 / 161.1 | -7.0 / 90.3 |
<!-- results/pivot_a/tracking_table.csv (bench.tracking_table) -->

Only the group means differ in level, not in ranking story: v2 and Sum have the lowest MAPE at k = 3 to 10 in both
groups, v2 over-counts at k = 20 in both, and Max is best pooled in both groups except that Tracking leads pooled in the
detector-limited group (80.9% vs Max 83.0%), a gap of two points over 5 scenes, which is not distinguishable from
noise. v2 pooled MAPE is 82.3% on the adequate group and 90.3% on the limited group. Treat the limited-group numbers
as measuring the detector, not the counting method. The pooled headline for the detector-adequate group
(4 scenes) is the one to quote for method comparisons; both rows stay next to the all-scenes row.
<!-- results/pivot_a/tracking_table.csv -->

**Caveats.** The sample is 9 scenes: **6 synthetic trees and 3 real trees**. Scenes, not runs, are the unit
of analysis, because the runs on one scene share its detections and geometry; the 144 runs per method are not
independent. The bootstrap CIs over 9 scenes are wide, and the k=10 interval includes 0. Mango and plum
(true counts 1150 and 781) are undercounted by about 100% by every method, so they carry no signal either
way; they are reported as part of the detector-limited group (SC6 above). One detector, one prompt and one VGGT checkpoint, single sweep. v2 tracks the Sum baseline at k=20
(over-counting), which suggests the merge radius is not holding up at 20 views; that is a hypothesis, not tested here.
The Fuji-SfM results above are a separate, pre-fix dataset and are not comparable.
<!-- results/pivot_a/finding.json, per_tree.csv, per_seed.csv (bench.pivot_a_report) -->

**Oracle degradation map: withdrawn (X3).** The earlier panel degraded oracle detections on synthetic flat-disc episodes, a stand-in rather than FruitNeRF geometry, so it supports no claim about real scenes and is removed from every figure, doc and page. A rebuild on the SC2 apple truth is not possible here: only 25 of 300 views ship masks, with no instance masks or depth.
<!-- results/pivot_a/finding.json, per_tree.csv, per_seed.csv (bench.pivot_a_report) -->

## Pivot A v4: triangulated association, leave-one-scene-out (A2)

**Finding.** On the same 9 FruitNeRF scenes and the same 144-run grid, leave-one-scene-out CountOnce v4 (VGGT, triangulated association) has MAPE 65.1% / 57.6% / 47.5% / 72.9% at k = 3, 5, 10, 20 views, against 56.3% / 54.4% / 62.1% / 174.3% for v2 and 77.1% / 78.5% / 74.8% / 72.4% for Max-per-photo. v4 has lower MAPE than Max at k = 3, 5, 10 but not at k = 20 (mean advantage -0.6 points, CI includes 0). It improves on v2 at k = 10 and 20 but is worse at k = 3. It does not beat Sum at k = 3 or 5. Pooled over all runs: v4 60.8%, Max 75.7%, v2 86.8%, Sum 92.1%. **Gate G-A part 1 is not met** (`docs/GATES.md`): v4 at k = 20 is worse than at k = 10 (72.9% vs 47.5%), and only 5 of 9 scenes have k = 20 no worse than k = 10.
<!-- results/pivot_a_v4/finding.json: finding, summary.pooled_mape, summary.by_k.*.mape, v4_vs.max -->

Check: `results/pivot_a_v4/sweep.csv` has 864 rows, 0 errors, 144 runs per method; the five original methods are copied from `results/pivot_a/sweep.csv`, so v2 and v4 are compared on identical runs. v4 settings per scene come from `configs/v4.yaml` `folds` (tuned on the other eight scenes only, `results/v4/loso_folds.csv`). The analysis plan is unchanged.
<!-- results/pivot_a_v4/finding.json: sweep_check -->

![Where v4 beats Max](assets/pivot_a_v4_where_3d_beats_max.png)

*MAPE(Max) minus MAPE(CountOnce v4) per scene and k, in points (blue = v4 better).*
<!-- docs/assets/pivot_a_v4_where_3d_beats_max.png, made by bench.pivot_a_v4_report from results/pivot_a_v4/per_tree.csv -->

Before/after (pooled over 9 scenes; advantage = scene-level mean of MAPE(v2) - MAPE(v4), bootstrap 95% CI over scenes):

| k | v2 MAPE | v4 MAPE | change (points) | scenes where v4 better | CI of advantage (points) |
|---|---|---|---|---|---|
| 3 | 56.3% | 65.1% | +8.7 | 0 of 9 | [-14.5, -4.0] |
| 5 | 54.4% | 57.6% | +3.2 | 2 of 9 | [-11.6, +6.4] |
| 10 | 62.1% | 47.5% | -14.6 | 3 of 9 | [-10.4, +44.2] |
| 20 | 174.3% | 72.9% | -101.4 | 7 of 9 | [+51.3, +154.8] |
<!-- results/pivot_a_v4/before_after.csv -->

v4 against the other baselines (scene-level advantage in points, positive = v4 better; `finding.json` `v4_vs`): vs Max +12.1 (k=3), +20.9 (k=5), +27.3 (k=10), -0.6 (k=20), CI excludes 0 for k = 3, 5, 10; vs Sum -10.3, -4.1, +20.2, +119.7, CI excludes 0 at k = 3 (Sum better) and k = 20 only.
<!-- results/pivot_a_v4/finding.json: summary.by_k.*.v4_vs.max, v4_vs.sum -->

By domain (pooled over k): on the 6 synthetic trees v4 is 63.6%, Max 79.1%, v2 85.0%; on the 3 real trees v4 is 55.0%, Tracking 55.3%, Max 68.9%, v2 90.4%.
<!-- results/pivot_a_v4/finding.json: summary.domain_mape.{synthetic,real}.all -->

Per tree, MAPE in percent as `Max / v2 / v4` (`results/pivot_a_v4/per_tree.csv`):
<!-- results/pivot_a_v4/per_tree.csv -->

| scene | true count | k=3 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|
| real_tree_01 | 179 | 79 / 60 / 65 | 71 / 21 / 42 | 71 / 37 / 10 | 68 / 167 / 55 |
| real_tree_02 | 113 | 57 / 21 / 33 | 56 / 22 / 12 | 53 / 133 / 68 | 47 / 383 / 206 |
| real_tree_03 | 291 | 84 / 64 / 67 | 83 / 46 / 56 | 79 / 18 / 21 | 78 / 113 / 26 |
| synth_apple | 283 | 60 / 10 / 37 | 61 / 40 / 13 | 61 / 136 / 29 | 58 / 405 / 142 |
| synth_lemon | 326 | 76 / 55 / 65 | 78 / 47 / 62 | 80 / 10 / 39 | 75 / 115 / 14 |
| synth_mango | 1150 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 99 / 99 |
| synth_peach | 152 | 73 / 58 / 64 | 92 / 77 / 80 | 61 / 13 / 36 | 61 / 81 / 12 |
| synth_pear | 250 | 68 / 43 / 58 | 69 / 45 / 60 | 71 / 25 / 35 | 68 / 131 / 19 |
| synth_plum | 781 | 98 / 97 / 97 | 97 / 92 / 93 | 97 / 87 / 90 | 96 / 73 / 83 |
<!-- results/pivot_a_v4/per_tree.csv -->

**Apple scene, correct merges per k (SC2 truth).** Each detection is labelled with the true fruit under it (true poses, masks and rebuilt fruit positions of `docs/K20_DIAGNOSIS.md`); a merge of two detections of the same true fruit is correct, of different fruits false. Means over the 4 view samples, 283 true fruit:

| k | v4 count | correct merges | false merges | split excess | v2 count (SC2) | v2 correct / false merges |
|---|---|---|---|---|---|---|
| 3 | 178.5 | 1.2 | 34.8 | 37.0 | 255.5 | 0.2 / 0.2 |
| 5 | 245.8 | 3.0 | 78.8 | 109.0 | 397.5 | 1.0 / 1.2 |
| 10 | 365.5 | 32.0 | 150.5 | 267.2 | 668.2 | 7.2 / 4.8 |
| 20 | 685.2 | 122.8 | 330.2 | 698.2 | 1430.0 | 24.0 / 22.2 |
<!-- results/pivot_a_v4/apple_merges.csv (means over samples); v2 columns: results/k20_diagnosis/summary.csv a_vggt -->

v4 makes about five times more correct merges than v2 at k = 10 and 20, but also far more false merges (only about 27% of its merges at k = 20 join the same true fruit), and the apple count at k = 20 is still 685 for 283 fruit (the known over-count of DEVIATIONS C2). So the count improves mainly because there are fewer unmerged duplicates, not because association is accurate. The labelling here uses the detection centre, not the box (`result.json` does not store boxes), and a 0.6-radius rule, so the v2 columns (box rule, `bench.k20_diagnosis`) are indicative, not exactly comparable; about 70% of detections get a label.
<!-- results/pivot_a_v4/apple_merges.csv: labelled_rate; DEVIATIONS A2 -->

**Cost** (mean per tree, 36 runs per cell; `results/pivot_a_v4/cost.csv`): v4 takes 16.3, 18.9, 44.6, 125.5 s at k = 3, 5, 10, 20 against 22.0, 29.2, 46.0, 77.6 s for v2; association alone is 6.5-9.0 s (v2: 0.9-5.7 s). Peak VRAM is 3.8, 4.4, 5.5, 6.0 GB at k = 3, 5, 10, 20, identical to v2 (VGGT dominates).
<!-- results/pivot_a_v4/cost.csv -->

Limits: nine scenes, all of which were used to develop v4 (LOSO folds avoid tuning on the scored scene, but the design was chosen after seeing these scenes); five scenes are detector-limited, so they say little about association; the apple labelling is approximate.

## Pivot A v5: trimmed track check, pre-registered (G6)

**Finding: negative result; v5 is not adopted.** v5 is v4 with one change fixed before the run: a track of 4 or more boxes drops its worst 25% by reprojection error before the reprojection check (`v4_trim_frac: 0.25`, not a grid axis). Same 9 scenes, same 144-run grid, same LOSO fold selection as v4. It has MAPE 64.7% / 57.8% / 46.8% / 60.0% at k = 3, 5, 10, 20 (v4: 65.1% / 57.6% / 47.5% / 72.9%). By the pre-registered rule: **P1 fails** (apple: 17.0% at k = 10, 101.0% at k = 20, against a bound of 27.0%); P2 passes (k = 20 mean 60.0% against at most 62.9%); P3 passes (k = 3, 5, 10 means 64.7 / 57.8 / 46.8 against at most 68.1 / 60.6 / 50.5). Success needed all three. Per the registration, no second candidate is tried.
<!-- results/pivot_a_v5/per_tree.csv: fruitnerf_synth_apple mape_co_v4_vggt k=10,20; results/pivot_a_v5/before_after.csv: mape_v4 (= v5) by k; results/pivot_a_v4/before_after.csv: mape_v4; configs/pivot_a_v5.yaml: header P1-P3 -->

In the v5 output files the `co_v4_vggt` columns and the "CountOnce v4" wording in `finding.json` refer to the v5 configuration: the v4 associator with `v4_trim_frac: 0.25`, checked in all 144 v5 result files and all 648 LOSO grid rows. The five other methods (Sum, Max, Median, Tracking, v2) match the v4 sweep exactly, so the runs are paired.
<!-- results/pivot_a_v5/sweep.csv, results/pivot_a_v5/runs/*/result.json: config.v4_trim_frac; results/v5/loso_grid.csv: config_json -->

**G-A part 1 is still not met.** Error at k = 20 (60.0%) is above k = 10 (46.8%). Against Max, v5 is better at every k (mean advantage +12.4, +20.7, +28.0, +12.4 points at k = 3, 5, 10, 20), but at k = 20 the CI [-32.3, +48.4] includes 0. Against Sum it is worse at k = 3 (-9.9, CI [-15.7, -4.8]), and at k = 5 (-4.3, CI [-13.0, +5.7]) and k = 10 (+20.8, CI [-9.8, +56.1]) neither is better. Three scenes still get worse by more than 10 points from k = 10 to k = 20: the synthetic apple and real trees 01 and 02.
<!-- results/pivot_a_v5/finding.json: summary.by_k.*.v4_vs.max, summary.by_k.*.v4_vs.sum (mean_advantage, ci95); results/pivot_a_v5/per_tree.csv -->

What the trim did: it removed 12.9 points (18%) of v4's k = 20 error (72.9% to 60.0%) and changed small k by under a point. It did not stop the k = 20 rise on the scene it was designed for. Cost is in line with v4 (128 s per tree at k = 20, association 9.5 s). Runs were made from a working tree with uncommitted changes at `0b28eb2` (`git_dirty` true in the grid), the known G6 limitation of chaining steps that re-import the tree.
<!-- results/pivot_a_v5/before_after.csv: mape_v4 k=20; results/pivot_a_v5/cost.csv: co_v4_vggt k=20; results/v5/loso_grid.csv: git_commit, git_dirty -->

## Pivot A v6 full: closed-loop association, pre-registered (gpuq `v6_full`)

**Finding: negative result; v6 is not adopted.** v6 `full` (`configs/ablate_v6_full.yaml`) refines each camera from confident tracks, gates by the measured noise and accepts tracks by MSAC consensus. Protocol, grid and LOSO fold selection are the same as v5; the rule was fixed before the run in `docs/ABLATIONS_V6.md`. v6 has MAPE 65.1% / 58.2% / 48.5% / 60.5% at k = 3, 5, 10, 20. The better of v4 and v5 at each k is 64.7% / 57.6% / 46.8% / 60.0%. By the pre-registered rule: **P1 fails** (apple: 21.6% at k = 10 and 94.3% at k = 20, bound 31.6%). **P2 fails** (k = 20 mean 60.5% needed to be at most 50.0%; it is 0.5 points above v5). P3 passes (k = 3, 5, 10 means 65.1 / 58.2 / 48.5, limits 67.7 / 60.6 / 49.8). Adoption needed all three. The registration says the single-switch arms are never selected from.
<!-- results/pivot_a_v6_full/before_after.csv: mape_v4 (= v6 full) by k; results/pivot_a_v4/before_after.csv and results/pivot_a_v5/before_after.csv: mape_v4 by k (best = min per k); results/pivot_a_v6_full/per_tree.csv: fruitnerf_synth_apple mape_co_v4_vggt k=10,20; docs/ABLATIONS_V6.md: P1-P3 -->

Mechanism check (reported, not a gate): on the apple at k = 20, 62.7% of candidate unions are still refused (reprojection reject plus robust eject), against the pre-registered target of under 50%. It rises with k: 17.9%, 43.0%, 55.3%, 62.7% at k = 3, 5, 10, 20. The refinement did not shrink camera error enough on real VGGT poses to let fragmented tracks join. This matches the synthetic development run at 2.4 deg, where v6 still grew with k.
<!-- results/v6_k20_diagnosis_full/mechanism_all_scenes.csv: fruitnerf_synth_apple refused_share by k; docs/ABLATIONS_V6.md: synthetic table, 2.4 deg rows -->

**G-A part 1 is still not met.** Error at k = 20 (60.5%) is above k = 10 (48.5%). Three scenes get worse by more than 10 points from k = 10 to k = 20: the synthetic apple and real trees 01 and 02 (tree 02: 64.4% to 185.4%). Against Max, v6 is better at k = 3, 5, 10 (+12.0 [+6.6, +17.4], +20.3 [+10.3, +30.8], +26.2 [+11.4, +40.3] points), but at k = 20 the CI includes 0 (+11.8 [-32.6, +47.2]). Against Sum it is worse at k = 3 (-10.3 [-16.2, -4.9]); at k = 5 (-4.7 [-13.6, +5.3]) and k = 10 (+19.1 [-11.2, +53.9]) neither is better.
<!-- results/pivot_a_v6_full/finding.json: summary.by_k.*.v4_vs.max, summary.by_k.*.v4_vs.sum (mean_advantage, ci95); results/pivot_a_v6_full/per_tree.csv: mape_co_v4_vggt k=10,20 -->

What v6 did: it cut v4's k = 20 error by 12.4 points (72.9% to 60.5%), about the same as v5's trim, and moved k = 3, 5, 10 by at most a point. It costs much more: 540 s per tree at k = 20 against 125.5 s for v4. Association itself takes 24.8 s (v4 9.0 s). Most of the extra time is in the confidence stage (496 s against 97 s), which re-runs the associator. Peak VRAM is unchanged (6.0 GB). Figure: `docs/assets/pivot_a_v6_full.png`.
<!-- results/pivot_a_v6_full/cost.csv and results/pivot_a_v4/cost.csv: co_v4_vggt k=20 pipeline_s_per_tree, associate_s_per_tree, peak_vram_mb_max; results/pivot_a_v6_full/v6_full_runs.csv and results/pivot_a_v4/v4_runs.csv: timings_json.confidence mean at k=20 -->

Provenance. In the v6 output files the `co_v4_vggt` columns and the "CountOnce v4" wording in `finding.json` mean the v6 `full` configuration. All 144 v6 rows carry `assoc: v6` with the registered settings, and all 144 are `ok`. The other five methods match the v4 sweep on all 144 runs each, so the comparison is paired. The LOSO grid (648 of 648 rows ok) ran at a clean `1deb36b`. The Pivot A step ran over about 8 h while other branches were merged, so its rows come from 6 commits (`24ab8dd` to `17431e7`), some dirty. Between those commits the v6 path changed only by two new switches, singleton pruning and a depth pre-gate. Both default off and neither appears in any run config or `result.json`.
<!-- results/pivot_a_v6_full/v6_full_runs.csv: status, config_json, git_commit, git_dirty; results/pivot_a_v6_full/sweep.csv vs results/pivot_a_v4/sweep.csv: pred by method; results/ablate_v6_full/loso_grid.csv: status, git_commit, git_dirty -->

## Incremental vs batch counting on real trees (E5)

<!-- results/incremental_vs_batch.csv -->
`python -m bench.incremental_vs_batch` added the same 12 photos per tree one at a time (FruitNeRF real trees 01-03, prompt "fruit", v4 associator, VGGT). At each step the incremental count (`IncrementalState.count`) is compared with a batch v4 run on the same k-photo reconstruction. GT is the whole-tree count, so both are expected to under-count at small k.

| tree (GT) | k=3 inc / batch | k=5 | k=10 | k=12 | stale objects at k=12 |
|---|---|---|---|---|---|
| tree_01 (179) | 34 / 34 | 57 / 48 | 201 / 121 | 264 / 146 | 118 |
| tree_02 (113) | 74 / 74 | 103 / 90 | 301 / 168 | 412 / 190 | 222 |
| tree_03 (291) | 78 / 75 | 123 / 109 | 280 / 172 | 375 / 209 | 166 |

<!-- results/incremental_vs_batch.csv -->
**What the data say.** The A5 acceptance criterion (one-by-one ends within 1 of batch) holds on the unit-test fixtures but **fails on real trees**: from k=4 (tree_03 from k=2) the incremental count drifts above batch, reaching +118, +222 and +166 at k=12. In all 36 rows the gap equals the number of `stale` objects exactly (incremental = batch + stale). Root cause, by construction of `countonce/incremental.py`: an object that the newest re-association no longer supports is kept and still counted (IDs are never retired, for stability), and on real trees VGGT re-runs shift and re-associate enough that many earlier objects find no partner. This is a counting-policy bug, not a geometry result. Candidate fix (not run): count only objects supported by the latest reconstruction and keep stale IDs for display only; it must be checked against batch on these same recordings (`results/incremental_vs_batch_rec/*.npz`) before any claim.

## Calibrated ranges: leave-one-scene-out coverage (A8, partial)

**Finding.** The sensitivity range is not a calibrated interval: on the nine FruitNeRF real trees it contains the hand count in only 1 of 9 trees at k = 3 (11%), 2 of 9 at k = 5 (22%), 5 of 9 at k = 10 (56%) and 4 of 9 at k = 20 (44%). Split-conformal and Jackknife+ intervals built from the other eight trees reach 8 of 9 (89%) at the 80% level for every k, but only because they are very wide (mean width 1,400 to 4,600 objects on trees with 113 to 1,150 fruit), so they say almost nothing. At the 90% level no interval can be built: eight calibration trees are fewer than the nine a finite 90% split-conformal quantile needs. Nine trees is below the 15 real scenes PLAN 8.8 requires, so **none of the real-tree numbers is a guarantee**; they describe this set only.
<!-- results/calibration/coverage.csv: dataset=fruitnerf_real, coverage, mean_width, n_valid -->

Method check on **synthetic** data (not SparseCount-Synth: no CountOnce predictions with ranges are committed for it; this uses the 100 DAG-v3 synthetic episodes in `results/bench_synth_assoc_v3_capped.csv`, v3 association, and no sensitivity range, so sigma is the constant floor). Leave-one-scene-out over n = 100 reaches coverage 0.80 / 0.90 at the 80% / 90% levels for split conformal (mean width 57.9 / 73.0 objects) and 0.80 / 0.90 for Jackknife+ with a global scale parameter (mean width 13.6 / 21.1). That is what the finite-sample guarantee predicts when scenes are exchangeable, which confirms the implementation, not that real intervals are calibrated.
<!-- results/calibration/coverage.csv: dataset=dag_v3_synthetic, coverage, mean_width -->

Fallback: when `interval_method` is not `sensitivity` but no calibration artifact applies (too few real scenes, none given), `result.json` keeps the sensitivity range and labels it `interval.method = "sensitivity"` with a `conformal_fallback` warning (`tests/test_conformal.py`). Reproduce with `python -m bench.calibration_coverage`; rows and notes are in `results/calibration/coverage.csv`.

Limits: n = 9 trees, all test-split and all used to develop v4 (this is a coverage description, not a deployable artifact; `bench.calibration` still refuses test scenes). Own captures are absent, so the real-capture part waits on H1.

## Next-best-view in simulation (A7)

**Finding.** On the primary cell (parameter-free *coverage* estimator, k = 5, i.e. two added photos), guided next-view selection has lower error than a random next view by 0.7 points (MAPE 1.5% vs 2.2%), but the paired scene-bootstrap CI is [-1.36, +0.03] points, so by the frozen rule the benefit is **not demonstrated**. Guided is ahead at k = 4 (-1.1 points, CI [-1.7, -0.4]) and indistinguishable from random by k = 8 (0.57% vs 0.57%). With the stylised *triangulation-aware* estimator (secondary, parameters invented) guided is better at k = 4 to 7 (about -1.4, -1.3, -1.2, -0.8 points; k = 5: MAPE 5.8% vs 7.1%, CI [-2.0, -0.5]) and equal at k = 8. The gain is small in absolute terms because random views from a ring also see most objects.
<!-- results/nbv/paired.csv: diff_guided_minus_random, ci_low, ci_high; results/nbv/summary.csv: mape -->
<!-- results/nbv/paired.csv, results/nbv/summary.csv -->

Setup (frozen in `docs/NBV_PROTOCOL.md` before the run): 147 SparseCount-Synth val + test scenes, 3 starting photos from the dataset's own arc, 36 candidates per step (12 azimuths x level / +25 / -20 degrees), oracle association, p_det 0.9, position noise 5% of scene extent, 3 seeds, 10,000-resample scene bootstrap. `countonce/nbv.py` scores candidates by expected drop in A6 per-object uncertainty over objects visible and unoccluded from the candidate; the ghost camera and the instruction ("Step about 2 m to your right, ... aim slightly down and turn left.") come from the same pose. Files: `results/nbv/{runs,summary,paired,by_domain}.csv`, figure `docs/assets/nbv_error_vs_k.png`, code `bench/nbv_sim.py`.

![guided vs random error by k](assets/nbv_error_vs_k.png)
<!-- results/nbv/runs.csv -->

Domains: the largest guided-vs-random gaps at k = 5 (coverage) are in bike_rack (-2.3 points) and retail_shelf (-1.3); fruit_tree is -0.3 and the rest are near zero (`results/nbv/by_domain.csv`).
<!-- results/nbv/by_domain.csv -->

Limits: association is oracle, renders are 96 px primitives on one arc, and the guide only knows objects it has already detected, so it cannot aim at unseen objects (the main source of error here). The triangulation-aware estimator is a stylised model (seen once: counted with p 0.6), not fitted to v4. This tests the viewpoint heuristic, not the pipeline, and says nothing yet about real photos or about users following the instruction.

## Analysis plan (pre-registered, written before the SC2 diagnosis and the SC4 rerun)

This section is fixed before any rerun. SC4 applies it unchanged; any departure is logged in
DEVIATIONS and labelled "post hoc" wherever it is reported. Its commit must be older than every SC4 row.

**Unit of analysis.** The scene is the unit (9 FruitNeRF scenes: 6 synthetic, 3 real). View samples
(4 per scene and k) are averaged within a scene first and are never treated as independent.

<!-- results/pivot_a/per_tree.csv (design spec; numbers here are protocol parameters, not results) -->

**Metrics.** Primary: MAPE of the unique-object count, `|pred - gt| / gt`, per scene and k, then
averaged over scenes. Also reported always: signed error `(pred - gt) / gt` (to show over- versus
under-counting; MAPE alone hides direction) and MAE in objects. Methods: Sum, Max, Median, Tracking,
CountOnce v2. k in {3, 5, 10, 20}.

<!-- results/pivot_a/per_tree.csv (design spec; numbers here are protocol parameters, not results) -->

**Inference.** For each k and each pair (CountOnce, baseline), the per-scene difference in MAPE is
summarised by its mean with a 95% percentile bootstrap CI (10,000 resamples of scenes, fixed seed),
and tested with a two-sided Wilcoxon signed-rank test over the 9 scenes. With n = 9 the smallest
possible two-sided p is 0.0039 and power is low, so intervals are the main evidence and p-values are
secondary. No multiplicity correction is applied across the 4 values of k; all 4 are reported, so
readers can judge. Synthetic and real scenes are reported separately as well as pooled.

<!-- results/pivot_a/per_tree.csv (design spec; numbers here are protocol parameters, not results) -->

**Detector-limited scenes.** A scene is "detector-limited" if the Max-per-photo baseline's recall of
true objects is below 20% (recall = Max count of correct detections / GT, at the k used by the
sweep, averaged over k and view samples; computed from the committed sweep outputs). The rule is
decided now and applied blindly: no scene is added or removed after seeing CountOnce results. Those
scenes are reported as a separate group everywhere (SC6) and excluded from the "detector-adequate"
headline, but remain in the all-scenes row.

<!-- results/pivot_a/per_tree.csv (design spec; numbers here are protocol parameters, not results) -->

**Setting selection: leave-one-scene-out (LOSO).** CountOnce has tunable settings (merge radius and
the association threshold; SC3 may add settings only as allowed below). For each of the 9 scenes, the
settings are tuned on the other 8 scenes (minimising their mean MAPE over all k and view samples) and
the held-out scene is reported with those settings. A scene is never scored with settings that saw
it. Baselines are tuned the same way where they have a setting. The settings chosen in each fold are
recorded in the SC3 config `pivot_a_v2fix.yaml` (created in SC3) and the fold table in REPORT. Folds whose chosen settings
differ widely are reported as instability, not hidden. Tuning uses a fixed grid declared in the
config before the run, with ties broken to the smaller setting.

<!-- results/pivot_a/per_tree.csv (design spec; numbers here are protocol parameters, not results) -->

**Permitted algorithm changes.** Algorithm changes in SC3 are allowed only if justified by SC2's
diagnosis (named primary cause, backed by its figure and CSV). Anything not named by SC2 is out of
scope for the rerun.

<!-- results/pivot_a/per_tree.csv (design spec; numbers here are protocol parameters, not results) -->

**Limitations of this plan.**
- The 9 scenes were already seen in the first Pivot A sweep, and SC2 diagnoses its failure on
  synthetic trees from those scenes. The algorithm change is therefore informed by the same scenes it
  is then evaluated on. LOSO controls tuning of settings, not this design-level leakage, so the fixed
  results are optimistic and should be read as development-set results, not a clean held-out test.
- n = 9 scenes, two domains, so effects specific to one domain are weakly powered.
- The detector-limited threshold (20%) is a judgement call fixed in advance, not an estimated value.
<!-- results/pivot_a/per_tree.csv (design spec; numbers here are protocol parameters, not results) -->

## SparseCount test split, all methods (E4, k=5)

<!-- bench/sparsecount/submissions/scores.csv; source rows results/sparsecount_synth/runs.csv (6720 runs, 0 errored) and results/pivot_a_v4/sweep.csv -->
The frozen protocol (`configs/sparsecount/detector_frozen.yaml`, threshold fixed on **val** before test was read) ran every method on the 70 SparseCount-Synth test scenes: 6720 runs, all `ok`. Synth scenes have 6 views, so k is {3, 5, 6}, not Pivot A's {3, 5, 10, 20}; the headline is k=5. A scene's prediction is the mean over the 4 view samples (3 random + even). The test split also holds the 9 FruitNeRF scenes (from the Pivot A v4 sweep at k=5), so the ALL row covers 79/79 scenes. MAPE is in %, 95% CIs are bootstrapped over scenes. The VLM row is A12 (up to 10 photos, 6 on Synth; 73 of 79 answered).

| method | ALL MAPE (n) | FruitNeRF real (3) | FruitNeRF synth (6) | Synth bike rack (14) | chairs (14) | fruit tree (9) | pots (6) | shelf (11) | parts (8) | boxes (8) |
|---|---|---|---|---|---|---|---|---|---|---|
| Sum | 434 [327, 553] (79) | 28 | 66 | 378 | 621 | 652 | 155 | 242 | 392 | 901 |
| Max | 95 [76, 117] (79) | 70 | 83 | 79 | 131 | 86 | 70 | 61 | 59 | 191 |
| Median | 81 [66, 97] (79) | 84 | 91 | 61 | 107 | 45 | 82 | 54 | 62 | 154 |
| Tracking | 96 [94, 98] (79) | 64 | 94 | 97 | 100 | 99 | 100 | 96 | 100 | 90 |
| CountOnce v2 | 205 [151, 265] (79) | 28 | 67 | 109 | 293 | 445 | 114 | 74 | 183 | 390 |
| **CountOnce v4** | **131 [101, 164] (79)** | 35 | 68 | 97 | 196 | 216 | 77 | 63 | 74 | 252 |
| CountOnce-Match v3 (frozen v002, G4) | 432 [325, 550] (79) | 28 | 67 | 374 | 620 | 644 | 158 | 240 | 392 | 898 |
| v4, known cameras (oracle) | 126 [95, 158] (70, Synth only) | - | - | 90 | 192 | 136 | 79 | 63 | 69 | 238 |
| VLM (A12) | 42 [35, 50] (73) | 56 | - | 89 | 18 | 33 | 61 | 23 | 42 | 19 |

<!-- bench/sparsecount/submissions/scores.csv -->
**What the data say.** CountOnce v4 does **not** beat the per-photo Max or Median on this split (131% vs 95% / 81%, CIs overlap Max only partly). Sum over-counts heavily (MAPE 434%, signed +42 objects per scene) while Max and Median under-count (signed -43 and -52). The known-camera rows cover the 70 Synth scenes only, so they are compared on those 70 (`bench/sparsecount/submissions/synth_only_pooled.csv`, `scripts/pool_synth_scores.py`): true cameras and depth lower v4 from 140.1% to 125.6% and v2 from 224.5% to 129.8%, so geometry is a real error source, but even with true geometry v4 stays above Max (97.3%) and Median (79.5%). With the detector at val box precision 0.33 and recall 0.32, geometry alone cannot make v4 competitive on these 96 px renders. (Corrected 2026-12-12: an earlier version compared v4 on 79 scenes with known-camera v4 on 70 and called the gap negligible.) The VLM row ranks first, but it sees the images directly and uses a different photo budget on FruitNeRF, so it is not a like-for-like comparison of counting engines. **G-A part 2 is not met** (it was already moot because part 1 is not met). Frozen v3 (G4, run once on the same cached detections and VGGT reconstructions, `results/sparsecount_synth/v3_runs.csv`, 840 runs, 0 errored) lands within a few points of Sum in every Synth domain (432% vs 434%): with real detector output it merges almost nothing, which is consistent with its training on clean synthetic detections (E7) and with its failure to transfer to real trees (F7). Per-run rows: `results/sparsecount_synth/runs.csv`; per-domain CIs: `bench/sparsecount/submissions/scores.csv`. Reproduce: `python -m bench.sparsecount_synth submit` (CPU).

## CountOnce-Match v3 retrained on SparseCount-Synth (E7, validation split)

<!-- results/match_v3_sparsecount/sanity.json -->
Episodes are built from the SparseCount-Synth renders (`synth/sparsecount_episodes.py`): one detection per visible target instance per view (pixel centroid, median depth, exact instance id as identity; uv noise 0.5 px at 96 px, depth noise 1%, no false positives or drops, so this is an easier input than a real detector gives). Train 357 scenes, val 77 scenes; **the test split was not read**. Model: width 96, 3 layers, 20 epochs on CPU, seeds 0-2. Sanity checks passed first (overfit 10 episodes to pair Jaccard 0.95; permutation difference 5e-7).

<!-- results/match_v3_sparsecount/val_summary.csv -->
All methods get the same val episodes and lifted detections. 95% CIs are bootstrapped over the 77 val scenes.

| method | assoc F1 | duplicate rate | count error (abs) |
|---|---|---|---|
| v1 | 0.51 [0.41, 0.61] | 0.46 | 55.2 [38.5, 72.4] |
| v2 | 0.58 [0.51, 0.65] | 0.45 | 41.5 [29.6, 53.8] |
| v4 | 0.60 [0.55, 0.66] | 0.37 | 22.7 [16.7, 29.0] |
| v3 (seed 0 / 1 / 2) | 0.972 / 0.960 / 0.969 | 0.04 / 0.07 / 0.06 | 2.8 / 6.5 / 4.4 |
| v3 (seed mean) | 0.967 [0.949, 0.981] | 0.054 | 4.6 [2.2, 7.8] |

<!-- results/match_v3_sparsecount/val_summary.csv -->
Caveats: v3 is trained on this distribution while v1/v2/v4 are not tuned on it, and the gap is far larger than the seed spread, but this is in-distribution synthetic evidence only. It says nothing about real data (G4 real part waits on H1). Seed 0 (best val F1) is registered as model v002 in `models/registry.json`, not promoted. Files: `results/match_v3_sparsecount/{sanity.json,val_per_scene.csv,val_summary.csv,curves_seed*.csv}`.

## CountOnce-Match v3 on real FruitNeRF trees (F7, frozen registry v002)

<!-- results/match_v3_real/v3_vs_v2_v4_by_k.csv -->
Checkpoint v002 (the E7 seed-0 model, trained on SparseCount-Synth only) was run frozen through the Pivot A protocol on the 9 FruitNeRF trees: same scenes, k in {3, 5, 10, 20}, same three random samples plus the even sample, same cached detections and VGGT reconstructions as v2/v4 (`bench/match_v3_real.py`). No retraining, no fine-tuning, association threshold left at the 0.5 default fixed on E7 val. All 144 runs finished with status ok (0 errored, 0 skipped), so no row was dropped. Count MAPE is the mean over trees of the per-tree mean absolute percentage error; 95% CIs are bootstrapped over the 9 trees. The paired columns are v3 minus the other method on the same trees (negative = v3 better).

| k | v2 MAPE | v4 MAPE | v3 MAPE | v3 - v2 | v3 - v4 |
|---|---|---|---|---|---|
| 3 | 0.563 [0.378, 0.748] | 0.651 [0.512, 0.794] | 0.554 [0.365, 0.744] | -0.009 [-0.019, -0.002] | -0.096 [-0.155, -0.045] |
| 5 | 0.544 [0.374, 0.728] | 0.576 [0.380, 0.766] | 0.539 [0.366, 0.725] | -0.005 [-0.011, 0.001] | -0.037 [-0.124, 0.065] |
| 10 | 0.621 [0.311, 0.945] | 0.475 [0.294, 0.675] | 0.662 [0.344, 1.006] | +0.042 [0.016, 0.076] | +0.188 [-0.083, 0.502] |
| 20 | 1.743 [1.045, 2.612] | 0.729 [0.353, 1.167] | 1.871 [1.112, 2.790] | +0.129 [0.058, 0.204] | +1.142 [0.585, 1.730] |

<!-- results/match_v3_sparsecount/val_summary.csv -->
**What the data say.** The synthetic-val advantage of v3 (E7: assoc F1 0.97 vs 0.58/0.60) does not transfer to real trees. v3 tracks v2 almost exactly at every k (paired differences of at most 0.13 MAPE, with the sign flipping from slightly better at k=3 to worse at k=10 and 20). Against v4, v3 is better only at k=3 (CI excludes 0) and clearly worse at k=20 (+1.14, CI excludes 0); at k=5 and k=10 the CIs include 0. At k=20 both v2 and v3 overcount heavily (MAPE above 1.7) while v4's triangulated merging holds it near 0.73. The shared failure mode is duplicate instances from many views, which a model trained on clean synthetic detections (no false positives or drops, exact depth) does not learn to merge.

Caveats: 9 trees from one dataset, so the CIs are wide; the training distribution is synthetic and cleaner than a real detector's output. This is real-data evidence for gate G4, not the G4 decision, which needs the owner's own captures (H1). Files: `results/match_v3_real/{v3_runs.csv,v3_vs_v2_v4_by_k.csv,finding.json}`. The SparseCount-Synth test-split submission (`countonce-v3`, the task's `baseline-v3`) is now in the E4 table above: MAPE 432% [325, 550] on 79 scenes, about equal to Sum, so v3 merges almost nothing on real detector output there either.

## Pre-registration: oracle-detection check (not run; superseded)

*Superseded on 2026-12-14, before any run, by "Pre-registration: Q4 oracle check, v4 and v6 with true
boxes" below, which adds v6 and k = 10, 20 on Synth. Kept as written.*
<!-- protocol change only, no result: configs/oracle.yaml -->

Written 2026-12-13, before any oracle-box run. Config, prerequisites and commands are in
`docs/ORACLE_EXPERIMENT.md`. The question: with true boxes and the same VGGT reconstruction, does v4
count well? Arms: v4 with the frozen real detector, v4 with oracle boxes, and Max, Sum and Median
computed on the same oracle boxes. Primary data: SparseCount-Synth **validation** (77 scenes, k = 3,
5, 6; the test split is not reused). Secondary data: the FruitNeRF synthetic apple tree (k = 3, 5,
10, 20; the only Pivot A scene with validated per-fruit truth). Metric: scene-level MAPE, the mean
over the 4 view samples, with paired scene-bootstrap 95% CIs as in the analysis plan below.
<!-- protocol parameters, not results: docs/ORACLE_EXPERIMENT.md, configs/sparsecount/detector_frozen.yaml, docs/K20_DIAGNOSIS.md -->

Criteria, fixed now:

- **O1 (beats the baselines given true boxes).** On Synth validation at k = 5 and k = 6, v4 with
  oracle boxes has lower MAPE than Max and than Sum on the same oracle boxes, and each paired CI
  excludes 0.
- **O2 (error stops rising with more photos).** Synth validation: v4-oracle MAPE at k = 6 is at
  most its k = 3 value + 5 points. Apple: v4-oracle MAPE at k = 20 is at most its k = 10 value + 10
  points (the v5 P1 tolerance).
- **O3 (the detector is most of the error).** On Synth validation at k = 5, oracle boxes remove at
  least half of v4's real-detection MAPE: MAPE(real) - MAPE(oracle) >= 0.5 × MAPE(real).
<!-- pre-registered thresholds, protocol parameters, not results: docs/ORACLE_EXPERIMENT.md -->

Outcomes:

- **"3D method works; the detector is the bottleneck"** = O1 and O2 and O3. Next: the detector
  (CountGD++ on validation, `docs/ABLATIONS_V6.md`).
- **"Association still needs work"** = O1 fails or O2 fails, whatever O3 says. With perfect boxes,
  v4 either cannot beat a per-photo baseline or still gets worse with more photos. Next: geometry
  and association (v6 closed loop, `docs/ABLATIONS_V6.md`).
- **Mixed** = O1 and O2 pass but O3 fails. Association works with true boxes, but most of the
  real-detection error is not the detector's alone. Report it as it is; there is no second
  candidate inside this registration.
<!-- decision rule only; no result yet. Prior evidence: results/failure_sources_sparsecount.json, bench/sparsecount/submissions/synth_only_pooled.csv -->

Limits written in advance: the apple tree is one scene, and its boxes come from rebuilt fruit
centres, not instance masks. Synth renders are 96 px primitives. The outcome does not decide Gate
G-A, which is defined on real detections.

## Pre-registration: Q4 oracle check, v4 and v6 with true boxes

Written 2026-12-14 and committed before any evaluated run. Only inputs exist so far: the re-rendered
frames, the true-box files and their audit (`results/oracle/oracle_boxes_audit.csv`), plus a
plumbing and timing test on two SparseCount-Synth **train** scenes (not part of this check) whose
counts were not read. Config: `configs/oracle.yaml`. Code: `bench/oracle.py`,
`countonce/detect/oracle.py` (true boxes served through the normal pipeline, so the true-box arm and
the real-detector arm share the same cached VGGT reconstruction of the same frames). Nothing is tuned.
<!-- protocol parameters, not results: configs/oracle.yaml, results/oracle/oracle_boxes_audit.csv -->

**Question.** Given true boxes and VGGT geometry, does CountOnce count well? If yes, merging works and
the detector is the bottleneck. If no, merging still needs work before a better detector can help.

**Data.**
- *SparseCount-Synth validation, primary.* The 77 val scenes, re-rendered with 20 views on the same
  120 degree arc (`synth.sparsecount.render_scene` with `views: 20`; same scene, lighting and arc
  end points; the first and last views are byte-identical to the 6-view renders, checked for every
  scene). This makes k = 10 and 20 possible; the 6-view renders stop at k = 6. True boxes use the E4
  rule (`bench.sparsecount_synth._gt_boxes`): every target id with at least 4 visible pixels in the
  exact instance mask, box = min/max of its pixels, x4 for the upscaled detector input. Distractors
  and occluders are never boxed. k = 3, 5, 10, 20; view samples even + random0 (seed 0). At k = 20
  both samples are all 20 frames, so that run is done once and recorded for both. The test split is
  not read.
- *FruitNeRF synthetic apple, secondary.* The Zenodo extract has **no instance masks** (only binary
  fruit masks, 25 of 300 views), so "true boxes from instance masks" cannot be built for any
  FruitNeRF tree. The apple tree is the one scene with validated per-fruit truth: 287 fruit centres
  rebuilt from the binary masks and true poses (`bench.k20_truth`; known count 283). A fruit is boxed
  in a view when the fruit mask is set within max(3, r/2) px of its projected centre and no nearer
  fruit's projected disc covers that centre; the box is the projected sphere. k = 3, 5, 10, 20 with
  the Pivot A samples (random0-2 + even). The other five synthetic trees (the rebuild recovers 72 of
  250 pears) and the three real trees (hand counts only) have no per-fruit truth and are not run.
<!-- protocol parameters, not results: configs/oracle.yaml -->

**Arms.** v4 with true boxes; v6 (`v6_full` switches) with true boxes; Sum, Max and Median on the same
true boxes. Real-detector arms: on Synth, v4 and Sum/Max/Median with the frozen E4 detector
(GroundingDINO, threshold 0.05, dedup 0.0, `configs/sparsecount/detector_frozen.yaml`); on apple, the
committed Pivot A rows are reused, not re-run (v4: `results/pivot_a_v4/v4_runs.csv`; v6:
`results/pivot_a_v6_full/v6_full_runs.csv`; baselines: `results/pivot_a_v4/sweep.csv`). Settings:
Synth v4 = the frozen E4 cell (e0.25_s1, from the FruitNeRF folds); Synth v6 = the modal v6 LOSO
cell (e0.25_s1, `results/ablate_v6_full/loso_folds.csv`); apple v4 and v6 = apple's own LOSO cells
(v4 e0.25_s1, v6 e0.25_s0), i.e. the settings of the reused real rows.
<!-- protocol parameters, not results: configs/oracle.yaml -->

**Metric.** Per scene, the absolute percentage count error averaged over its view samples; MAPE =
the mean over scenes, in points. 95% CIs: paired percentile bootstrap over scenes, 10,000 resamples,
seed 0. Apple is one scene: no CI.
<!-- protocol parameters, not results: configs/oracle.yaml -->

**Criteria, fixed now.** v4 (the shipped method) decides the outcome.

- **O1 (beats the per-photo baselines given true boxes).** Synth, at each of k = 5, 10 and 20:
  v4-true MAPE is below Max-true and below Sum-true, and each paired CI of the difference lies
  below 0.
- **O2 (error stops rising with more photos).** Synth: v4-true MAPE(k=20) <= MAPE(k=10) + 5 points
  and MAPE(k=10) <= MAPE(k=5) + 5 points. Apple: v4-true MAPE(k=20) <= MAPE(k=10) + 10 points (the
  v5/v6 P1 tolerance).
- **O3 (the detector is most of the error).** Synth k = 5: MAPE(v4 real) - MAPE(v4 true) >= 0.5 x
  MAPE(v4 real).
<!-- pre-registered thresholds, protocol parameters, not results: configs/oracle.yaml -->

**Outcomes.**

- **"Merging works, detection is the bottleneck"** = O1 and O2 and O3. Next: the detector (Q2, Q3).
- **"Merging still needs work"** = O1 or O2 fails, whatever O3 says.
- **Mixed** = O1 and O2 pass, O3 fails. Reported as it is; no other reading inside this registration.

v6 is scored with O1 and O2 only (no real-detector v6 arm on Synth) and reported next to v4 as
"works with true boxes" or "needs work". It changes nothing about v6's adoption (Q1: not adopted).

**Limits written in advance.** Synth renders are 96 px primitives on one arc, so the 20 views are
closer together than the 6; apple is one tree with rebuilt (not instance-mask) truth; true boxes
remove false positives, misses and box jitter together, so O3 bounds the detector's share, it does
not split it. The outcome does not decide Gate G-A, which is defined on real detections.
<!-- decision rule only; no result yet -->

## Q4 oracle check: results (merging still needs work)

<!-- results/oracle/finding.json; results/oracle/summary.csv; results/oracle/paired.csv; per-run rows results/oracle/synth_runs.csv, results/oracle/apple_runs_incomplete.csv (snapshot of the unfinished apple CSV) -->
**Answer: merging still needs work.** Even with perfect boxes, CountOnce v4 loses to the per-photo
Max on the same boxes at every k, and its error rises with more photos. True boxes do remove most of
v4's real-detection error (O3 passes), so the detector is also a large error source, but a better
detector alone will not make v4 beat Max. Rule: "Pre-registration: Q4 oracle check" above. Synth:
5544 of 5544 runs ok (77 val scenes); apple: 77 of 80 new runs ok plus 80 reused real-detector rows
(the 3 missing runs are explained below). Figure: `results/oracle/oracle_error_vs_k.png`.

<!-- results/oracle/summary.csv (synth rows; MAPE %, 95% scene-bootstrap CI) -->
| SparseCount-Synth val, MAPE % | k = 3 | k = 5 | k = 10 | k = 20 |
|---|---|---|---|---|
| v4, real detector | 130.5 [105.6, 156.9] | 162.7 [130.8, 196.3] | 224.9 [176.2, 275.9] | 285.4 [221.6, 352.4] |
| v4, true boxes | 22.1 [18.9, 25.6] | 30.9 [24.5, 37.6] | 69.0 [55.6, 83.7] | 99.9 [80.7, 120.7] |
| v6, true boxes | 20.1 [16.7, 23.6] | 17.5 [13.4, 21.9] | 23.9 [17.0, 31.4] | 32.9 [23.9, 42.9] |
| Max, true boxes | 11.1 [7.9, 14.4] | 9.5 [6.5, 12.7] | 8.0 [5.5, 10.8] | 7.1 [4.7, 9.7] |
| Median, true boxes | 15.1 [11.1, 19.3] | 13.8 [10.1, 17.8] | 13.6 [10.1, 17.4] | 14.1 [10.4, 18.1] |
| Sum, true boxes | 155.3 [143.4, 166.5] | 328.3 [309.1, 346.3] | 759.4 [722.8, 794.0] | 1614.7 [1539.8, 1685.7] |

<!-- results/oracle/summary.csv (apple rows; one tree, mean over 4 view samples, no CI) -->
| FruitNeRF synthetic apple, MAPE % | k = 3 | k = 5 | k = 10 | k = 20 |
|---|---|---|---|---|
| v4, real detector (Pivot A rows) | 36.9 | 13.2 | 29.2 | 142.1 |
| v4, true boxes | 10.5 | 56.4 | 178.6 | 387.7 |
| v6, real detector (Pivot A v6_full rows) | 37.2 | 15.2 | 21.6 | 94.3 |
| v6, true boxes | 9.2 | 54.0 | 134.4 | 226.5 (1 of 4 samples) |
| Max, true boxes | 34.7 | 34.6 | 31.2 | 29.3 |

<!-- results/oracle/finding.json (criteria); results/oracle/paired.csv (paired differences, v4-true minus baseline-true) -->
**Criteria (v4 decides).**
- **O1 fails.** v4 with true boxes beats Sum at k = 5, 10 and 20 (CIs well below 0) but is *worse*
  than Max on the same boxes at every k: +21.4 [14.2, 28.8] points at k = 5, +61.0 [47.2, 76.0] at
  k = 10 and +92.8 [73.5, 113.7] at k = 20. It is also worse than Median at every k.
- **O2 fails.** Synth: 30.9 -> 69.0 -> 99.9 from k = 5 to 10 to 20 (bounds +5 points per step).
  Apple: 178.6 at k = 10 -> 387.7 at k = 20 (bound +10).
- **O3 passes.** Synth k = 5: true boxes lower v4 from 162.7 to 30.9, removing 81% of its error
  (bound 50%).

<!-- results/oracle/summary.csv (mean_signed_error); results/oracle/paired.csv (v6-true minus v4-true) -->
**What the data say.** With true boxes the remaining error is over-counting, and it grows with k:
v4's mean signed error on Synth is +4.3 objects at k = 3 and +29.5 at k = 20; on the apple tree it
is +1097 fruit at k = 20 (true 283). These are the same object's boxes from different photos
not being merged, so the failure is in lifting and association, not detection. v6's closed loop
helps a lot with true boxes on Synth (v6 minus v4: -13.4 [-17.1, -9.9] points at k = 5 and -67.0
[-80.4, -54.5] at k = 20) but also fails O1 and O2 (Max is still 8-26 points better, and v6 rises
from 17.5 at k = 5 to 32.9 at k = 20), so it too "needs work". On the apple tree, the real-detector
rows look better than the true-box rows at k >= 5 only because the real detector finds fewer fruit
per photo (about 74 vs 167 true boxes per view), so it has fewer duplicates to fail to merge; its
misses and its unmerged duplicates partly cancel. Next step, per the registration: geometry and
association before the detector. A better detector (Q2, Q3) is still worth it, since it is the larger
share of today's real-detection error (O3), but it cannot bring v4 below Max on its own.

<!-- results/oracle/finding.json (apple_missing_runs); results/oracle/oracle_boxes_audit.csv -->
**Deviations and limits.** (1) Three apple runs are missing: v6 with true boxes at k = 20 for
random1, random2 and even. One such run takes 631 s, over the queue's 10-minute foreground-command
limit, so only random0 was run; the v6 apple k = 20 cell is one sample, labelled as such. It does
not touch the decision (v4 is complete) or v6's reading: v6's O2 already fails on Synth (k = 10 is
23.9 vs a bound of 22.5; k = 20 is 32.9 vs 28.9), and on apple the three missing samples would need
to average below 117 points (random0: 226.5) for the apple part to pass. (2) The harness skipped the count-interval sweep
(`bench/oracle.py::_point_counts_only`): counts are unchanged, `low`/`high` in the run CSVs equal the
count. (3) No FruitNeRF scene has instance masks; the apple truth is rebuilt fruit centres (287 vs
283 known) and boxes are projected spheres; the other five synthetic trees and the real trees were
not run. (4) Synth renders are 96 px primitives on a 120 degree arc in which most targets are visible
from every view, which favours Max; a per-photo baseline is weaker when no single photo sees most
objects. (5) Synth uses 2 view samples per k (even + random0), apple 4.

## Pre-registration: Q3 detector comparison

Written 2026-12-14 and committed before any Q3 run. What exists already: GroundingDINO-tiny raw
detections in the shared cache (from the E4 freeze and the Pivot A runs), CountGD++ raw detections
on SparseCount-Synth val (gpuq `countgdpp_pr`, text arm, `results/ablate_sota/countgdpp_val_pr.csv`)
and the Q2 SAM 3 smoke frame (`results/sam3_smoke/smoke.json`). None of the Q3 tables below has been
computed. Config: `configs/detector_comparison.yaml`. Code: `bench/detector_comparison.py`. Frozen
inference only: no detector is fine-tuned or prompted beyond one noun phrase.
<!-- protocol parameters, not results: configs/detector_comparison.yaml -->

**Question.** Is CountGD++ or SAM 3 a better detector than GroundingDINO-tiny for CountOnce, both
photo by photo and after v4 merges the photos?

**Detectors.** GroundingDINO-tiny (baseline row in every table), CountGD++ (the existing
`countonce/detect/countgdpp.py` hook, text only, no negatives or exemplars) and SAM 3 (the Q2
adapter `countonce/detect/sam3.py`, text only). Each gets the same input: the scene's own noun
phrase (SparseCount domain prompt, or the fruit name), the same photo bytes, no tiling, its default
model floor (0.05 for all three). Raw detections go to the shared detection cache once; every
threshold below is applied afterwards to those same detections.
<!-- protocol parameters, not results: configs/detector_comparison.yaml -->

**Data and truth.**
- *SparseCount-Synth val* (77 scenes x 6 views, 384 px). Truth from the exact instance masks: every
  target with at least 4 visible pixels is boxed (E4 rule); a detection is a hit at box IoU >= 0.5,
  greedy by score, one-to-one. Distractors are never boxed. The test split is not read.
- *FruitNeRF synthetic* (6 trees x the 25 Pivot A photos, 1024 px). There are no instance masks
  (Q4); truth is the connected components (>= 20 px) of the binary fruit mask, and a detection is a
  hit when its box centre lies on an unmatched component (`bench/detector_limited.py` rule).
  Touching fruit merge into one component, so this truth is a lower bound and recall is approximate.
- *Real trees* (FruitNeRF tree_01-03, 25 photos each, 6000x4000). Hand counts only, no per-photo
  truth: per-photo counts are reported, and the downstream v4 count error is the accuracy measure.
<!-- protocol parameters, not results: configs/detector_comparison.yaml -->

**Thresholds (leave-one-scene-out, nothing else is tuned).** Grid 0.05, 0.07, 0.1, 0.15, 0.2, 0.23,
0.25, 0.3, 0.35, 0.4, 0.5. On each synthetic dataset, for each held-out scene, a detector's
threshold is the one with the best pooled F1 on the other scenes of that dataset (ties to the
higher threshold); the held-out scene's photos are scored at it. On the real trees, each detector's
threshold is its best pooled F1 over all six FruitNeRF synthetic trees, so no real tree is used to
pick it. GroundingDINO also keeps its Pivot A threshold (0.3) as a reference row; if its selected
threshold is also 0.3, the committed Pivot A v4 rows (`results/pivot_a_v4/v4_runs.csv`) are reused
for it instead of re-running.
<!-- protocol parameters, not results: configs/detector_comparison.yaml -->

**Metrics.** Synthetic: per-photo precision, recall and F1 (= 2 tp / (detections + truth)) at the
LOSO threshold, reported per photo, as the mean over photos, and pooled over photos. Real trees:
per-photo counts at the selected threshold; v4 (`assoc: v4`, VGGT, the real trees' LOSO cell
e0.25_s1 from `configs/v4.yaml`) at k = 3, 5, 10 and 20 with the four Pivot A view samples
(random0-2 + even, seed 0); MAPE in points per k and pooled over k. The count interval is skipped
(`bench/oracle.py::_point_counts_only`, counts unchanged). Cost: sec/frame (median of 5 uncached
photos after one warm-up, first scene of each dataset; SAM 3 timed with its full-resolution masks
on) and peak VRAM (`torch.cuda.max_memory_allocated` and `_reserved`) on the RTX 5070 Laptop
(8 GB). CIs: paired percentile bootstrap, 10,000 resamples, seed 0, over scenes (synthetic) and
over (tree, sample) pairs at each k (real).
<!-- protocol parameters, not results: configs/detector_comparison.yaml -->

**Winner rule, fixed now.** A challenger beats GroundingDINO only if all three hold:
- **W1.** SparseCount-Synth val pooled F1 at least 0.05 above GroundingDINO's, with the per-scene
  paired CI above 0.
- **W2.** FruitNeRF synthetic pooled F1 not below GroundingDINO's (point estimate; 6 scenes).
- **W3.** Real-tree v4 MAPE no more than 5 points above GroundingDINO's (selected-threshold row) at
  k = 10, at k = 20 and pooled over k.

No challenger passes: **"no clear winner"**, GroundingDINO stays the default and the committed
config names it. One passes: it wins. Both pass: the lower pooled real-tree MAPE wins; within 2
points of each other, the higher SparseCount F1 wins. The winner's settings are committed as
`detector_q3_winner.yaml` in `configs/` for Q5 and Q6. The test split, Gate G-A and the default detector
in `countonce/config.py` are not touched by this comparison.
<!-- pre-registered thresholds, protocol parameters, not results: configs/detector_comparison.yaml -->

**Limits written in advance.** FruitNeRF synthetic truth is a lower bound (merged components); the
real trees have no per-photo truth, so their per-photo counts can only be compared with each other
and with the tree's hand count; three trees give wide CIs; real-tree thresholds come from synthetic
renders, which may suit one detector's score scale better than another's. SAM 3 is run in fp32 with
text only. CountGD++ val detections were already computed (and only pooled F1 read) by the gpuq
ablation; that reading chose nothing here.
<!-- decision rule only; no result yet -->

## Q3 detector comparison: results (CountGD++ wins by the rule; see the threshold caveat)

<!-- results/detector_comparison/finding.json; results/detector_comparison/synthetic_summary.csv; results/detector_comparison/real_v4_summary.csv; results/detector_comparison/real_v4_vs_pivot_a_gdino.csv; results/detector_comparison/timing.csv; per photo: results/detector_comparison/per_photo_synthetic.csv, results/detector_comparison/real_per_photo_counts.csv; runs: results/detector_comparison/real_v4_runs.csv -->
**Winner: CountGD++** (W1, W2 and W3 all pass). SAM 3 fails W1 and W3. The committed config is
`configs/detector_q3_winner.yaml`. **Caveat for Q5:** the registered real-tree threshold (0.1, the
best pooled F1 on the synthetic trees, the same for all three detectors) over-counts after v4 for
every detector. CountGD++ at 0.1 beats GroundingDINO at 0.1 by a wide margin, but it is 84.7
[50.7, 120.6] points worse pooled over k than the existing Pivot A GroundingDINO row at 0.3 (a
secondary comparison, added after the run): worse at k = 10 and 20 with CIs above 0, while at
k = 3 (-13.2 [-27.5, 1.6]) and k = 5 (+19.3 [-14.4, 57.6]) the CIs include 0. So the detector is
better photo by photo, and Q5 must pre-register how it picks the threshold.

<!-- results/detector_comparison/synthetic_summary.csv; results/detector_comparison/loso_thresholds.csv; results/detector_comparison/timing.csv -->
**Synthetic, per photo, at leave-one-scene-out thresholds** (pooled over photos; diff = per-scene
paired F1 difference vs GroundingDINO, 95% CI; sec/frame and peak allocated VRAM on the RTX 5070
Laptop, first scene of each dataset):

| Dataset | Detector | Precision | Recall | F1 | F1 diff vs GDINO | sec/frame | peak VRAM MB |
|---|---|---|---|---|---|---|---|
| SparseCount-Synth val (462 photos) | GroundingDINO-tiny | 0.331 | 0.318 | 0.324 | (baseline) | 0.25 | 1480 |
| | CountGD++ | 0.620 | 0.501 | 0.554 | +0.210 [0.165, 0.257] | 0.46 | 1745 |
| | SAM 3 | 0.224 | 0.066 | 0.103 | -0.241 [-0.290, -0.193] | 0.87 | 3840 |
| FruitNeRF synthetic (150 photos) | GroundingDINO-tiny | 0.413 | 0.379 | 0.395 | (baseline) | 0.50 | 1478 |
| | CountGD++ | 0.753 | 0.536 | 0.627 | +0.214 [0.119, 0.315] | 0.61 | 1744 |
| | SAM 3 | 0.733 | 0.406 | 0.522 | +0.098 [-0.010, 0.203] | 1.01 | 3840 |

<!-- results/detector_comparison/loso_thresholds.csv; results/detector_comparison/per_photo_grid.csv; results/ablate_sota/countgdpp_val_pr.csv; configs/sparsecount/detector_frozen.yaml -->
LOSO thresholds were the same in every SparseCount fold (GroundingDINO 0.05, CountGD++ 0.15, SAM 3
0.05) and 0.07-0.15 on FruitNeRF. Two cross-checks hold exactly: GroundingDINO's SparseCount F1 is
the frozen E4 value (0.3242) and CountGD++'s is the gpuq text-arm best (0.5538). SAM 3 returns no
detection above its 0.05 floor on the retail-shelf ("cereal box", 1192 targets) and bike-rack
("bicycle", 813) val scenes. That looks like the presence head rejecting the 96 px primitive
renders, not a box bug: on chairs it finds 452 of 514, and on FruitNeRF its precision is 0.73.

<!-- results/detector_comparison/real_v4_summary.csv; results/detector_comparison/real_v4_vs_pivot_a_gdino.csv; results/detector_comparison/real_v4_runs.csv; results/pivot_a_v4/v4_runs.csv -->
**Real trees, downstream v4** (MAPE in points over 3 trees x 4 view samples per k; diff = paired vs
GroundingDINO at the same selected threshold 0.1, over (tree, sample) pairs; all 144 new runs ok):

| Detector (threshold) | k = 3 | k = 5 | k = 10 | k = 20 | pooled | diff at k = 10 / 20 / pooled |
|---|---|---|---|---|---|---|
| GroundingDINO-tiny (0.1, selected) | 61.1 | 141.6 | 291.3 | 600.2 | 273.6 | (baseline) |
| CountGD++ (0.1) | 41.6 | 56.3 | 133.9 | 327.3 | 139.8 | -157.4 [-196.6, -128.8] / -272.9 [-315.2, -233.6] / -133.8 [-165.4, -100.9] |
| SAM 3 (0.1) | 52.2 | 133.7 | 300.7 | 620.4 | 276.7 | +9.3 [-6.3, 24.8] / +20.1 [12.6, 29.1] / +3.2 [-4.2, 10.2] |
| *Reference: GroundingDINO-tiny (0.3, Pivot A rows)* | 54.8 | 37.0 | 32.7 | 95.8 | 55.0 | not in the rule |

<!-- results/detector_comparison/real_per_photo_counts.csv; results/pivot_a/datasets/fruitnerf/fruitnerf_real_tree_01/gt.json -->
Per-photo counts on the real trees (mean over 25 photos; tree_01 / 02 / 03, hand counts 179 / 113 /
291): GroundingDINO at 0.3 27.6 / 30.3 / 33.1, at 0.1 111.8 / 116.5 / 123.2; CountGD++ at 0.1 63.3 /
72.5 / 66.9; SAM 3 at 0.1 113.5 / 118.6 / 128.2. At 0.1, GroundingDINO and SAM 3 fire about 4x as
often per photo as GroundingDINO at 0.3, and v4's error then grows with k (the Q4 finding: merging
does not absorb extra boxes).

<!-- results/detector_comparison/timing.csv; results/sam3_smoke/smoke.json -->
**Cost on a real 6000x4000 photo:** GroundingDINO 1.38 s and 1883 MB, CountGD++ 1.51 s and 2160 MB,
SAM 3 12.2 s and 3915 MB (with full-resolution masks; the Q2 smoke frame was 7.0 s warm). A v4 run
at k = 20 with threshold 0.1 took about 2-5 minutes on every detector, against 2-3 minutes for the
Pivot A rows at 0.3 (which also ran the count-interval sweep).

<!-- results/detector_comparison/real_v4_runs.csv; docs/DEVIATIONS.md -->
**Deviations (none changes a count or the rule).** (1) The pipeline re-writes each photo without
EXIF (JPEG quality 95) before it detects, so "identical frames" on the real trees means those
sanitized copies (`bench/detector_comparison.py::sanitized`, the pipeline's own function).
GroundingDINO hit the Pivot A cache on all 75, which shows the bytes match. A first real-tree pass
on the raw JPEGs was discarded before any v4 run finished. Synthetic photos are lossless PNGs, scored
as is. (2) One CountGD++ run (tree_02, k = 5, random0) was refused with ERR_MOVING_SCENE under the
default `static_check: refuse`. All Q3 runs then switched to `static_check: warn`, as Pivot A v4 and
v5/v6 did. The check runs after the count and never changes it, so the 47 CountGD++ runs that had
already finished are kept. (3) SAM 3 filled the cache with masks off (same boxes and scores; masks are
not cached) and was timed with masks on. (4) The reference row and its CIs were added after the run.
They are not part of W1-W3.

## Pre-registration: Q6 mask-based lifting

Written 2026-12-15 and committed before any Q6 run. What exists: the code (`f69c870`), its unit
tests, and one plumbing smoke frame (real tree_01 photo 0: the SAM 3 box head loads with no
missing weights, 4 masks, 2.6 s warm, 2146 MB peak). No count, mask statistic or v4 run of either
arm has been looked at. Config: `configs/mask_lift.yaml`. Code: `bench/mask_lift.py`,
`countonce/detect/masks.py` (`Sam3TrackerMaskProducer`), `countonce/lift.py` (`mask_scale`,
`mask_centroid`), `countonce/merge/triangulate.py` (`V4Config.centre`).
<!-- protocol parameters, not results: configs/mask_lift.yaml -->

**Question.** With the Q3 winner (CountGD++ at 0.1), does placing each detection by its instance
mask instead of its box lower v4's count error at k = 10 and k = 20?

**The one change.** *Box arm* = the Q3 winner as committed (`configs/detector_q3_winner.yaml`):
no masks; the 3D lifting point is the median VGGT world point over the central half of the box,
and v4 triangulates the box centre. *Mask arm*: the same cached detections and the same cached
VGGT reconstructions, and every v4 setting the same; each CountGD++ box prompts SAM 3's box head
(`Sam3TrackerModel` from `facebook/sam3`; SAM 3 is available after Q2, so the SAM 2 producer is
not used). The best of its three masks by predicted IoU is kept, clipped to the box, and stored
on a grid with long side 512 px. The lifting point is the median world point over the mask
pixels, and the 2D point v4 uses for the epipolar gate, third-view support, triangulation and
reprojection checks is the mask centroid (the box centre if the mask is empty). Kept from the box
in both arms: the box size as the scale of every relative threshold, the DINOv2 crops, NMS and
the score threshold.
<!-- protocol parameters, not results: configs/mask_lift.yaml -->

**Data and runs.** The nine Pivot A FruitNeRF scenes (6 synthetic, 3 real), k = 3, 5, 10, 20,
view samples random0-2 + even (seed 0): 144 runs per arm. v4 settings per scene are its LOSO fold
cell in `configs/v4.yaml` (tuned on the other eight scenes); nothing is re-tuned for either arm,
so no scene's own data picks its settings. The box arm's 48 real-tree runs are the Q3 CountGD++
rows (`results/detector_comparison/real_v4_runs.csv`, same config; Q3 deviation 2 applies), so
96 synthetic box runs and 144 mask runs are new. `static_check: warn` and the count interval is
skipped (counts unchanged), as in Q3. Masks are made once per photo for all raw boxes, into the
shared mask cache, before any run; runs read masks only from the cache.
<!-- protocol parameters, not results: configs/mask_lift.yaml -->

**Metric.** Per scene, the absolute percentage count error averaged over its four view samples;
MAPE = the mean over the nine scenes, per k. Advantage = MAPE(box) - MAPE(mask), positive = mask
better, with a paired percentile bootstrap CI over scenes (10,000 resamples, seed 0). Also
reported, outside the rule: synthetic and real means, the number of scenes where the mask arm is
better, mean signed error, pooled MAPE over k, run time and peak VRAM, SAM 3 sec/photo and peak
VRAM, and a mechanism check on detections at the run threshold (share of empty masks, mask/box
area ratio, distance from mask centroid to box centre / box size).
<!-- protocol parameters, not results: configs/mask_lift.yaml -->

**Adoption rule, fixed now.** Adopt mask-based lifting (`masks: sam3`, `v4_centre: mask`) for Q5
if and only if the nine-scene MAPE of the mask arm is below the box arm's at k = 10 **and** at
k = 20 (point estimates, as the queue states the rule). The CIs are reported but are not part of
the rule. If it is not adopted, Q5 uses box lifting. No second variant (another mask producer,
grid size, centre rule or threshold) is tried, whatever the result.
<!-- decision rule only; no result yet -->

**Limits written in advance.** Nine scenes give wide CIs, and a point-estimate rule can adopt a
small, noisy gain; the CI is there to say how small. The LOSO cells were tuned with box centres of
GroundingDINO detections, which may favour the box arm. Masks are clipped to their boxes, so a
mask can move a detection only inside its box. At threshold 0.1 v4 over-counts badly at k = 20 on
every detector (Q3 caveat), so this measures the effect of the change, not whether the Gate G-A
rule can pass; Q6 does not decide G-A.
<!-- decision rule only; no result yet -->

## Q6 mask-based lifting: results (not adopted)

<!-- results/mask_lift/finding.json; results/mask_lift/before_after.csv; results/mask_lift/per_tree.csv; runs: results/mask_lift/runs.csv (+ the reused Q3 rows results/detector_comparison/real_v4_runs.csv); masks: results/mask_lift/mask_stats.csv, results/mask_lift/mask_timing.csv -->
**Decision: not adopted.** By the registered rule the mask arm had to have lower nine-scene MAPE at
k = 10 and at k = 20. It is slightly *higher* at both: 107.7% vs 107.2% at k = 10 and 247.4% vs
246.2% at k = 20. Q5 therefore uses box lifting (`masks: none`, `v4_centre: box`). Rule: "Pre-registration:
Q6 mask-based lifting" above (`4c77fb3`). All 240 new runs are ok (96 synthetic box, 144 mask);
the 48 real-tree box runs are the Q3 CountGD++ rows, and they give the same real-tree MAPE as
Q3 (41.6 / 56.3 / 133.9 / 327.3). Figure: `results/mask_lift/mask_lift_error_vs_k.png`.

<!-- results/mask_lift/before_after.csv -->
Before/after (MAPE over the nine scenes; advantage = MAPE(box) - MAPE(mask), positive = mask
better, paired bootstrap over scenes):

| k | box centre (before) | SAM 3 mask (after) | change (points) | scenes where mask better | CI of advantage (points) | synthetic box / mask | real box / mask |
|---|---|---|---|---|---|---|---|
| 3 | 38.0% | 38.2% | +0.2 | 5 of 9 | [-1.0, +0.3] | 36.3 / 36.2 | 41.6 / 42.3 |
| 5 | 52.6% | 52.9% | +0.3 | 3 of 9 | [-0.8, +0.2] | 50.7 / 50.6 | 56.3 / 57.3 |
| 10 | 107.2% | 107.7% | +0.5 | 5 of 9 | [-1.9, +0.7] | 93.9 / 93.9 | 133.9 / 135.4 |
| 20 | 246.2% | 247.4% | +1.3 | 2 of 9 | [-2.2, -0.3] | 205.6 / 206.5 | 327.3 / 329.2 |

<!-- results/mask_lift/per_tree.csv -->
Per tree, APE in percent as `box / mask` (mean over the four view samples):

| scene | true count | k=3 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|
| real_tree_01 | 179 | 25 / 24 | 26 / 27 | 90 / 88 | 255 / 254 |
| real_tree_02 | 113 | 49 / 52 | 115 / 117 | 272 / 277 | 593 / 596 |
| real_tree_03 | 291 | 51 / 50 | 27 / 28 | 40 / 41 | 135 / 137 |
| synth_apple | 283 | 9 / 10 | 62 / 62 | 180 / 179 | 375 / 377 |
| synth_lemon | 326 | 28 / 28 | 17 / 16 | 66 / 65 | 204 / 207 |
| synth_mango | 1150 | 74 / 74 | 69 / 69 | 42 / 42 | 2 / 2 |
| synth_peach | 152 | 28 / 27 | 102 / 103 | 208 / 207 | 405 / 405 |
| synth_pear | 250 | 24 / 24 | 12 / 11 | 60 / 62 | 171 / 173 |
| synth_plum | 781 | 54 / 54 | 42 / 43 | 7 / 7 | 76 / 76 |
<!-- results/mask_lift/per_tree.csv -->

<!-- results/mask_lift/finding.json: mechanism, by_k.*.mean_signed_error, by_k.*.runtime_s -->
**What the data say.** The change hardly moves anything: every per-k difference is within 1.3
points, and only the k = 20 difference has a CI that excludes 0, against the mask. The mechanism
check explains why. Over 23,733 detections at the run threshold, no SAM 3 mask was empty. The
median mask covers 69% of its box, and the median mask centroid lies 6% of the box size from the
box centre (90th percentile 12%). That is far inside v4's gates: the epipolar threshold is 0.25
box sizes and the reprojection check 0.5. VGGT also lifts on a 518 px grid, where the box's
central half and the mask mostly cover the same pixels. So the box centre was not a material
error source for CountGD++ boxes on these trees. The error that dominates is the over-count that
grows with k (mean signed error +145 at k = 10 and +544 at k = 20 in both arms; Q3 caveat, Q4
finding), and it is the same in both arms. Cost: SAM 3 box masks take a median 3.3 s per photo
(peak 3.7 GB, run once per photo before the v4 runs). Mean v4 run time is 85 vs 92 s at k = 10
and 202 vs 221 s at k = 20 (box vs mask; the real-tree box runs were timed in Q3, so this is
indicative). Peak VRAM is the same (VGGT dominates: 6.0 GB at k = 20).

<!-- docs/DEVIATIONS.md "Q6" -->
**Deviations (none changes a count or the rule).** (1) For four synthetic trees (lemon, mango,
peach, plum), the pipeline's sanitizer strips Blender metadata from the PNGs, so the bytes and cache
keys differ from the raw files Q3 detected on. The pixels are identical. CountGD++ was run (frozen, Q3
config, `bench/mask_lift.py detect`) on those 100 sanitized photos before any v4 run, and gives
bit-identical boxes and scores to the raw-file detections on every photo checked (lemon and plum, 50 of
50). (2) Masks are stored on a 512 px grid (registered); the mask cache holds them for all raw
boxes above CountGD++'s 0.05 floor, as the pipeline does. (3) The harness schedules runs inside each
foreground call's time budget; this changes only the order in which runs were made.

## Pre-registration: Q5 final Pivot A rerun

Written 2026-12-15 and committed before any Q5 run. Config: `configs/pivot_a_q5.yaml`. Code:
`bench/pivot_a_q5.py`, tests `tests/test_pivot_a_q5.py`. Already known when this was written: Q3,
Q4 and Q6 as reported above. In particular, v4 with CountGD++ at threshold 0.1 has nine-scene MAPE
38.0 / 52.6 / 107.2 / 246.2% at k = 3, 5, 10, 20 (Q6 box arm), against 65.1 / 57.6 / 47.5 / 72.9%
for v4 with GroundingDINO at 0.3 (A2). So 0.1 over-counts, and that is why this registration tunes
the threshold. No Q5 run at any other threshold, no v6 run with CountGD++ and no CountGD++ baseline
count has been looked at.
<!-- protocol parameters, not results: configs/pivot_a_q5.yaml; known numbers: results/mask_lift/before_after.csv, results/pivot_a_v4/before_after.csv -->

**Question.** Run once with the adopted geometric stack, does Pivot A pass Gate G-A part 1?

**Stack (nothing new).** Detector: CountGD++, the Q3 winner (text prompt only, model floor 0.05).
Lifting: box (Q6 not adopted). Reconstruction: VGGT. Engine: v4 at its committed LOSO fold cells
(`configs/v4.yaml`, each tuned on the other eight scenes). No variant has been adopted: v5, v6 and
Q6 masks failed their rules, and the learned matcher is a stub. v6 `full` is run at its committed
LOSO cells (`results/ablate_v6_full/config.yaml`) as a reported row, because the queue asks for it.
It cannot be adopted, since it failed its registration. v2 is not re-run. `static_check: warn`. The
count interval is skipped, which leaves counts unchanged (as in Q3 and Q6).
<!-- protocol parameters, not results: configs/pivot_a_q5.yaml -->

**The one tuned quantity: the detector score threshold, by leave-one-scene-out.** Grid
{0.1, 0.2, 0.3, 0.4}. In the selection grid, v4 runs on all nine scenes at k = 3, 5, 10, 20 on the
`even` view sample, each scene at its own LOSO fold cell. For held-out scene h, the threshold is the
grid value with the lowest mean APE over the other eight scenes, where each scene's APE is averaged
over the four k. Ties go to the higher threshold. Scene h's own grid runs never take part in its
choice. The chosen t_h is then used for every method on scene h (v4, v6, Sum, Max, Median,
Tracking), so all methods count from the same detections. The v4 rows at 0.1 already exist with an
identical config (Q3 real trees, Q6 synthetic box arm) and are reused.
<!-- protocol parameters, not results: configs/pivot_a_q5.yaml threshold -->

**Scored runs.** Nine scenes × k = 3, 5, 10, 20 × view samples random0-2 + even (seed 0): 144 runs
per method, the same units for every method. A grid run whose config equals the scored config
(scene h at t_h on `even`) is the same run and is reused. The baselines reduce the cached CountGD++
detections of the pipeline's own sanitized copies of the selected photos at t_h: Sum, Max and
Median of the per-photo counts, and Tracking (unique 2D track ids, `bench/baselines/tracking.py`).
These are the exact boxes v4 receives. As a check, the Sum count should equal the number of
detections in v4's `result.json` for every unit.
<!-- protocol parameters, not results: configs/pivot_a_q5.yaml baselines -->

**Metric and statistics (as A2).** Per scene, the APE averaged over its four view samples. MAPE is
the nine-scene mean per k. Advantage of v4 over a baseline = per-scene MAPE(baseline) - MAPE(v4),
reported with a 95% percentile scene-bootstrap CI (10,000 resamples, seed 0), the number of
scenes where v4 is better, and a Wilcoxon p-value. Also reported: v6 against each baseline, mean
signed error, synthetic and real means, pooled MAPE, the selected thresholds, run time and peak
VRAM.

**Gate G-A part 1, decided strictly by its written rule** (`docs/MASTER_PROMPT.md`, applied as in
the A2 entry in `docs/GATES.md`), on the v4 row only. **(i)** The nine-scene v4 MAPE at k = 20 is
at or below k = 10. **(ii)** For each k in {5, 10, 20} and each of Sum and Max, v4 has lower
per-scene MAPE on at least 5 of 9 scenes **and** the CI of its mean advantage lies above 0. Part 1
is met only if (i) and all six checks of (ii) hold. Q5 does not touch the SparseCount-Synth test
split, so G-A part 2 keeps its last scored state (not met, E4 with GroundingDINO). That means G-A
as a whole cannot pass in Q5. If part 1 passes, part 2 needs its own pre-registered CountGD++ test
run.
<!-- decision rule only; no result yet -->

**Limits written in advance.** (1) The v4 and v6 fold cells were tuned on GroundingDINO detections
and are not re-tuned on CountGD++. A re-tune would be a new 648-run grid per engine. The cells are
still held-out-honest, because no scene's own data picked its cell. (2) In the threshold grid, each
other scene runs at its own fold cell, and that cell was picked on GroundingDINO data that included
scene h. This is a second-order coupling, kept because it reuses the scored configuration. (3) The
grid values were chosen after seeing that 0.1 over-counts (above), but before any run at 0.2-0.4.
(4) Nine scenes, all used to develop v4, give wide CIs. Five scenes are detector-limited. (5) v6
inherits v4's threshold rather than tuning its own.
<!-- decision rule only; no result yet -->

## Q5 final Pivot A rerun: results (Gate G-A part 1 not met)

<!-- results/pivot_a_q5/finding.json: gate_ga_part1, by_k.*.mape, by_k.*.v4_vs; results/pivot_a_q5/before_after.csv; results/pivot_a_q5/thresholds.json; results/pivot_a_q5/loso_thresholds.csv -->
**Decision: Gate G-A part 1 is not met.** Rule: "Pre-registration: Q5 final Pivot A rerun" above
(`797ac24`). (i) fails: v4 MAPE at k = 20 is 94.5%, above the 45.7% at k = 10. (ii) fails on two of
its six checks. At k = 5, v4 beats Sum on only 2 of 9 scenes (advantage +5.2 points, CI
[-17.2, +34.4]). At k = 20 it beats Max on 5 of 9 scenes, but the CI includes 0 (-27.7 points,
[-91.8, +29.0]). The other four checks pass: Max at k = 5 and 10, Sum at k = 10 and 20. G-A part 2
keeps its last scored state (not met), so G-A stays not met. The LOSO rule picked threshold 0.4,
the top of the grid, for all nine held-out scenes. Training MAPE fell at every step from 0.1 to 0.4
in every fold (for example, held-out apple: 101.2 / 69.1 / 60.3 / 58.5%). By the registration the
grid was not extended.

**Checks.** 864 of 864 scored rows are ok, 144 per method, on the same units for all methods. The
Sum count equals the number of detections in v4's `result.json` on 144 of 144 units, so the
baselines counted exactly the boxes v4 received. Selection grid: 144 of 144 units, 108 new and 36
reused at 0.1. Scored runs: all new, because no scene selected 0.1. Deviations: docs/DEVIATIONS.md
"Q5". Figure: `results/pivot_a_q5/pivot_a_q5_error_vs_k.png`.
<!-- results/pivot_a_q5/finding.json: sweep_check, row_sources; results/pivot_a_q5/runs.csv -->

MAPE over the nine scenes at each scene's selected threshold (0.4 everywhere). The last two
columns are v4's advantage over Sum and over Max in points, with the number of scenes where v4 is
better and the scene-bootstrap CI.

| k | v4 | v6 (not adopted) | Sum | Max | Median | Tracking | v4 vs Sum | v4 vs Max |
|---|---|---|---|---|---|---|---|---|
| 3 | 57.4% | 57.3% | 47.5% | 73.9% | 80.1% | 53.1% | -9.9, 1 of 9 [-15.4, -4.9] | +16.6, 9 of 9 [+10.8, +22.6] |
| 5 | 47.2% | 46.5% | 52.3% | 73.0% | 81.8% | 50.5% | +5.2, 2 of 9 [-17.2, +34.4] | +25.8, 9 of 9 [+16.8, +35.6] |
| 10 | 45.7% | 43.7% | 102.2% | 70.3% | 81.2% | 69.0% | +56.5, 6 of 9 [+6.7, +111.4] | +24.6, 6 of 9 [+0.7, +46.4] |
| 20 | 94.5% | 64.8% | 281.2% | 66.8% | 81.0% | 149.6% | +186.7, 8 of 9 [+93.8, +287.2] | -27.7, 5 of 9 [-91.8, +29.0] |
<!-- results/pivot_a_q5/before_after.csv; results/pivot_a_q5/finding.json: by_k.*.v4_vs.sum, by_k.*.v4_vs.max -->

<!-- results/sam3_video/summary.csv; results/sam3_video/finding.json: by_k.*.mape_matched -->
Baseline row added by Q7 (not part of the gate; `even` view sample only, so not the same units as
the table above): SAM 3 video tracking has MAPE 79.5 / 71.4 / 50.7% at k = 3, 5, 10, and 69.6% at
k = 20 on the 7 of 9 scenes it finished (two out-of-memory failures). See "Q7 SAM 3 video tracking
baseline: results" below.

Per tree, APE in percent as `Max / Sum / v4 / v6` (mean over the four view samples):
<!-- results/pivot_a_q5/per_tree.csv -->

| scene | true count | k=3 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|
| real_tree_01 | 179 | 79 / 57 / 66 / 66 | 76 / 24 / 45 / 46 | 75 / 31 / 17 / 21 | 68 / 187 / 54 / 39 |
| real_tree_02 | 113 | 69 / 29 / 44 / 44 | 66 / 15 / 18 / 19 | 50 / 138 / 53 / 49 | 40 / 407 / 190 / 159 |
| real_tree_03 | 291 | 88 / 75 / 77 / 77 | 87 / 57 / 67 / 67 | 84 / 7 / 38 / 40 | 81 / 96 / 4 / 5 |
| synth_apple | 283 | 57 / 14 / 25 / 25 | 57 / 83 / 6 / 4 | 57 / 274 / 80 / 51 | 56 / 647 / 210 / 119 |
| synth_lemon | 326 | 72 / 36 / 56 / 59 | 72 / 24 / 46 / 50 | 70 / 74 / 6 / 21 | 70 / 254 / 72 / 36 |
| synth_mango | 1150 | 93 / 89 / 90 / 90 | 90 / 78 / 85 / 85 | 91 / 50 / 71 / 73 | 90 / 5 / 51 / 56 |
| synth_peach | 152 | 52 / 25 / 25 / 25 | 46 / 108 / 33 / 27 | 47 / 257 / 83 / 63 | 45 / 623 / 205 / 127 |
| synth_pear | 250 | 66 / 29 / 53 / 49 | 73 / 20 / 50 / 47 | 71 / 76 / 11 / 21 | 66 / 242 / 46 / 10 |
| synth_plum | 781 | 88 / 74 / 80 / 80 | 89 / 62 / 74 / 75 | 87 / 12 / 52 / 55 | 86 / 71 / 19 / 33 |
<!-- results/pivot_a_q5/per_tree.csv -->

<!-- results/pivot_a_q5/finding.json: by_k.*.signed, by_k.20.v4_vs.co_v6_vggt, by_k.*.v6_vs, pooled_mape, domain_mape; results/pivot_a_q5/cost.csv; results/pivot_a_v4/before_after.csv -->
**What the data say.** The stronger detector and the LOSO threshold help v4 up to 10 photos, and
the k = 20 failure is unchanged. Compared with A2 (v4 with GroundingDINO at 0.3, a different
detection set, so descriptive only), v4 goes from 65.1 / 57.6 / 47.5% to 57.4 / 47.2 / 45.7% at
k = 3, 5, 10, but from 72.9% to 94.5% at k = 20. The mean signed error moves from -57% at k = 3 to
+79% at k = 20, so v4 under-counts with few photos and over-counts with many. Only 3 of 9 scenes
(real tree 03, mango, plum) have k = 20 no worse than k = 10. Real tree 02, apple and peach each
get worse by more than 120 points from k = 10 to k = 20. This is the duplicate growth already found in
A2, E6, Q4 and Q6. At a higher threshold the over-count shrinks, but it does not go away. Sum shows
the same thing in raw form (281% at k = 20). Max never over-counts (signed -67 to -74%) and is flat
in k, so it wins at k = 20.

v6 (reported only; it failed its own registration and cannot be adopted) tracks v4 within 2
points at k = 3, 5, 10, and is clearly better at k = 20: 64.8% vs 94.5%, 6 of 9 scenes,
advantage +29.7 points [+8.7, +53.0]. It would still fail part 1 by the same checks: k = 20
(64.8%) is above k = 10 (43.7%); it beats Sum at k = 5 on only 2 of 9 scenes ([-17.4, +36.4]); and
against Max at k = 20 the CI includes 0 (+2.0, [-43.3, +42.0]). Pooled over k, v6 is 53.1%, v4 61.2%,
Max 71.0%, Tracking 80.5%, Median 81.0% and Sum 120.8%. Synthetic / real: v4 63.7 / 56.1%,
v6 53.3 / 52.6%, Max 70.5 / 72.1%.

<!-- results/pivot_a_q5/cost.csv: pipeline_s_per_tree, associate_s_per_tree, peak_vram_mb_max -->
**Cost** (mean per tree; VGGT reconstructions came from the cache, so these times leave out VGGT
inference and are not comparable to A2's): the v4 pipeline takes 10.8 / 13.9 / 25.5 / 61.1 s at
k = 3, 5, 10, 20, with association 8.2 / 9.4 / 16.3 / 42.9 s. v6 takes 12.0 / 14.5 / 41.2 / 106.0 s,
with association 9.4 / 10.0 / 32.2 / 87.7 s. Peak VRAM is 3.8 / 4.4 / 5.5 / 6.0 GB for both
(VGGT dominates).

<!-- results/pivot_a_q5/loso_thresholds.csv; results/pivot_a_q5/finding.json: by_k.20.v4_vs.max -->
**Limits.** The selected threshold sits at the grid edge, so a higher threshold might lower v4's
error further, and the grid was not extended. The fold cells were tuned on GroundingDINO detections
(registered limit 1). Nine development scenes give wide CIs, and the k = 20 Max comparison spans
about 120 points.

## Pre-registration: Q7 SAM 3 video tracking baseline

Written 2026-12-15 and committed before any Q7 run on a Pivot A unit. Config:
`configs/sam3_video_q7.yaml`. Code: `bench/sam3_video_q7.py` and `bench/baselines/sam3_video.py`,
tests in `tests/test_sam3_video.py`. Already known when this was written: Q2, Q3, Q5 and Q6 as
reported above. In particular, SAM 3 as a per-photo detector had recall 0.406 on the FruitNeRF
synthetic photos at its LOSO threshold. No SAM 3 video count has been seen on any Pivot A
sequence. The only SAM 3 video runs so far were plumbing checks on Fuji-SfM east-side photos (not
a Pivot A scene). Their counts were not looked at. They showed sec/frame, VRAM and the
out-of-memory failures that the fixes below address.
<!-- protocol parameters, not results: configs/sam3_video_q7.yaml; known numbers: results/detector_comparison/synthetic_summary.csv -->

**Question.** Fed the same ordered photos as Q5, how far is a modern video tracker's unique-track
count from the true count? How does it compare with v4 and with the in-repo Tracking baseline
(ByteTrack on CountGD++ boxes)? It is a **baseline row only**, never the CountOnce method, and
no gate depends on it. CountVid is not run (no code or weights in this environment).
<!-- decision rule only; no result yet -->

**Method (frozen, nothing tuned).** SAM 3 video (`facebook/sam3`, transformers `Sam3VideoModel`)
with the checkpoint's own `Sam3VideoConfig` thresholds (detection score 0.5, new-track score 0.7,
detection NMS mask-IoU 0.1, hot-start delay 15 frames, keep-alive 30). One text prompt per scene
(the scene's gt prompt: apple, lemon, mango, peach, pear or plum). The frames are the Q5
sanitized copies of the selected photos, in Q5's order. Each is downscaled to at most 1008 px on
its longer side before entering the session; SAM 3 resizes every frame to 1008 x 1008 anyway.
**Count** = the number of distinct object ids in `Sam3VideoProcessor.postprocess_outputs`,
unioned over all frames of the sequence. SAM 3 brings its own detector, so this baseline does
not share CountGD++'s detections (unlike Q5's Sum, Max, Median and Tracking).
<!-- protocol parameters, not results: configs/sam3_video_q7.yaml model, count -->

**Fixes needed to run it on the 8 GB card (none changes a mask, score or id).** (1) Detection
NMS always runs. Without the optional `kernels` package, transformers silently skips NMS and keeps
every detection above 0.5, which would let duplicates start duplicate tracks. The fix is greedy
mask-IoU NMS at the configured threshold. (2) Mask IoU is computed as a matrix product, not an
(N, M, H*W) broadcast. (3) The tracker encodes object memories 16 objects at a time. The model
runs in bfloat16 (float32 runs out of memory). Per-object tracker state is kept on the CPU. Hole
filling and sprinkle removal (also from `kernels`) stay off. Unit tests check (1)-(3) against the
original maths.
<!-- protocol parameters, not results: bench/baselines/sam3_video.py; tests/test_sam3_video.py -->

**Units and cost limit.** The nine Pivot A scenes x k = 3, 5, 10, 20 on the **`even` view
sample only**: 36 units, a subset of Q5's 144. The random samples are not run. In the plumbing
checks, a dense 20-frame sequence took 6-7 minutes and still ran out of memory at about 230 live
tracks, so 144 units do not fit. Each unit has a wall-clock cap of 510 s, which keeps each
run inside one foreground command. A unit over the cap is `timeout`, and a CUDA out-of-memory
error is `oom`. Both are **final failures**, reported as "did not finish on the RTX 5070 Laptop
(8 GB)". They are never imputed and never rerun with other settings. Any other exception is a
bug, which is fixed and rerun.
<!-- protocol parameters, not results: configs/sam3_video_q7.yaml samples, unit_cap_s, failures -->

**Analysis (descriptive; no adoption rule, because nothing is adopted).** Per k: the number of
units ok / oom / timeout, and the MAPE of SAM 3 video over the scenes where it finished. Next to
it are the Q5 rows (v4, v6, Tracking, Sum, Max, Median) on **the same units** (`even` sample,
each scene at its Q5 threshold), plus their nine-scene `even` MAPE for reference. Also: the mean
signed error of SAM 3 video, and paired per-scene advantages of v4, Tracking and Max over SAM 3
video on the shared scenes, with a 95% percentile scene-bootstrap CI (10,000 resamples, seed 0),
the number of scenes where each is better and a Wilcoxon p-value. Cost: sec/frame, peak VRAM and
the largest number of live tracks. The row goes into the Pivot A tables here and on `/research`
labelled as a baseline.
<!-- decision rule only; no result yet -->

**Limits written in advance.** (1) One view sample per (scene, k), so each scene's APE comes from
one sequence rather than four, and the Q5 comparison uses the same single sequence. (2) The
photos are sparse views (3-20 of 25 around a tree), not video, so a frame-to-frame tracker is
outside its design regime; that is the point of the baseline, not a flaw in the run. (3) Frozen
defaults: a tuned score threshold might count better, but tuning would need a LOSO grid over the
same expensive runs. (4) Scenes that fail are dropped from the matched comparison, which biases
it toward the easier (sparser) scenes; the failure counts are reported next to every MAPE.
<!-- decision rule only; no result yet -->

## Q7 SAM 3 video tracking baseline: results (a baseline row; v4 better at k = 3 and 5, no clear difference at k = 10 and 20)

<!-- results/sam3_video/finding.json: status_counts, by_k.*.mape_matched, by_k.*.v4_vs_sam3_video, by_k.*.tracking_vs_sam3_video; results/sam3_video/summary.csv; results/sam3_video/per_unit.csv -->
**Outcome.** Rule: "Pre-registration: Q7 SAM 3 video tracking baseline" above (`544b3b6`).
Descriptive only; nothing is adopted and no gate depends on it. 34 of 36 units finished. The
other two (apple and lemon at k = 20) ran out of GPU memory and are reported as failures; there
were no timeouts. SAM 3 video under-counts with few photos (mean signed error -79.5% at k = 3)
and its count grows with k (-15.8% at k = 20). v4 has lower error at k = 3 (8 of 9 scenes,
advantage +21.9 points [+11.2, +35.3]) and at k = 5 (9 of 9, +23.9 [+15.2, +32.7]). At k = 10
(4 of 9, +5.8 [-22.5, +33.6]) and at k = 20 on the seven scenes that finished (4 of 7, -10.7
[-73.8, +39.0]), the CIs include 0. CountVid was not run: there is no code or weights in this
environment.

MAPE on the `even` view sample, with every Q5 method on the same units (each scene at its Q5
threshold, 0.4). At k = 20 only the seven scenes where SAM 3 finished are included. The last two
columns are the per-scene advantage of v4 and of Tracking over SAM 3 video, in points (positive
means SAM 3 video is worse), with the number of scenes where each is better and the
scene-bootstrap CI.

| k | SAM 3 video done | SAM 3 video | v4 | v6 (not adopted) | Tracking | Sum | Max | Median | v4 vs SAM 3 video | Tracking vs SAM 3 video |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 9 of 9 | 79.5% | 57.6% | 57.4% | 52.7% | 47.3% | 74.3% | 80.5% | +21.9, 8 of 9 [+11.2, +35.3] | +26.8, 8 of 9 [+11.9, +42.2] |
| 5 | 9 of 9 | 71.4% | 47.5% | 47.7% | 49.0% | 53.8% | 72.5% | 81.3% | +23.9, 9 of 9 [+15.2, +32.7] | +22.4, 9 of 9 [+9.4, +37.7] |
| 10 | 9 of 9 | 50.7% | 44.9% | 43.1% | 72.5% | 101.1% | 70.3% | 81.0% | +5.8, 4 of 9 [-22.5, +33.6] | -21.9, 6 of 9 [-66.9, +17.7] |
| 20 | 7 of 9 (2 oom) | 69.6% | 80.2% | 59.4% | 129.9% | 230.3% | 68.7% | 83.6% | -10.7, 4 of 7 [-73.8, +39.0] | -60.3, 2 of 7 [-157.8, +21.5] |
<!-- results/sam3_video/summary.csv; results/sam3_video/finding.json: by_k.*.v4_vs_sam3_video, by_k.*.tracking_vs_sam3_video -->

For reference, on all nine `even` units at k = 20 the Q5 rows are v4 92.1%, v6 61.0%, Tracking
150.0%, Sum 280.1%, Max 67.2% and Median 81.0%. Against Max, SAM 3 video is level at k = 3, 5
and 20 (CIs include 0). It is better at k = 10 (Max worse by 19.7 points, 2 of 9 scenes,
[-35.8, -4.1]).
<!-- results/sam3_video/finding.json: by_k.20.mape_all9_even, by_k.*.max_vs_sam3_video -->

Per scene, the SAM 3 video count (APE in %) at k = 3 / 5 / 10 / 20:
<!-- results/sam3_video/per_unit.csv -->

| scene | true count | k=3 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|
| real_tree_01 | 179 | 31 (83) | 60 (66) | 129 (28) | 257 (44) |
| real_tree_02 | 113 | 40 (65) | 57 (50) | 130 (15) | 267 (136) |
| real_tree_03 | 291 | 47 (84) | 75 (74) | 175 (40) | 315 (8) |
| synth_apple | 283 | 104 (63) | 149 (47) | 259 (8) | oom |
| synth_lemon | 326 | 90 (72) | 103 (68) | 117 (64) | oom |
| synth_mango | 1150 | 0 (100) | 0 (100) | 0 (100) | 0 (100) |
| synth_peach | 152 | 31 (80) | 49 (68) | 100 (34) | 106 (30) |
| synth_pear | 250 | 77 (69) | 78 (69) | 84 (66) | 78 (69) |
| synth_plum | 781 | 0 (100) | 0 (100) | 1 (100) | 2 (100) |
<!-- results/sam3_video/per_unit.csv -->

<!-- results/sam3_video/runs.csv: n_ids_ever, n_hotstart_removed, max_live_tracks; results/sam3_video/per_unit.csv -->
**What the data say.** At its default detection score of 0.5, SAM 3 finds few fruit per photo:
none on the mango and plum renders at any k, which puts those two scenes at about 100% error
throughout. On the real trees, the count rises steadily with k, from 31 to 257 on tree 01 and
from 40 to 267 on tree 02. There the hot-start heuristic removed no id, and the number of live
tracks equals the count. So every track ever started is counted, and fruit seen again from a new
viewpoint mostly start new tracks. Sparse views around a tree break frame-to-frame identity.
This is the same duplicate growth as Sum and ByteTrack Tracking, damped by SAM 3's
higher-precision detections. Only on peach and pear at k = 20 did the hot-start heuristic remove
ids (54 and 48). A modern video tracker on these photos does not beat v4 at small k, and at
large k it is no better than Max.

<!-- results/sam3_video/cost.csv; results/sam3_video/model.json -->
**Cost** (RTX 5070 Laptop, bfloat16): 10.6 / 19.3 / 67.1 / 196.6 s per finished sequence at
k = 3, 5, 10, 20 (3.5 / 3.9 / 6.7 / 9.8 s per frame), with up to 104 / 149 / 259 / 315 live
tracks. Peak allocated memory reached 5.3 / 6.5 / 10.4 / 8.8 GB. Three finished units went past
the card's 8 GB, and the WSL driver spilled them into shared system memory, which slows a run
but does not change its output. Apple and lemon at k = 20 hit a CUDA driver out-of-memory.
Deviations: docs/DEVIATIONS.md "Q7".

## Pre-registration: Q9 v7 singleton pruning

Written 2026-12-15 and committed before any v7 run. Config: `configs/pivot_a_v7.yaml`. Code:
`bench/pivot_a_v7.py`, tests `tests/test_pivot_a_v7.py`. The pruning itself is
`countonce/merge/visibility.py`, merged from `feat/gate-ga-pruning` (`6f28a73`) and unchanged
except that each audit entry now records its box, the decision is a separate function
(`decide`), and `max_support_frac` is exposed as `prune_max_support_frac` (default 0.35, so
nothing shipped changes). Already known when this was written: Q3 to Q7 as reported above. In
particular, Q5's v4 over-counts at k = 20 (mean signed error +79%) and under-counts at k = 3
(-57%). The only earlier pruning result is the CPU ablation on z-buffer-rendered toy scenes in
the `6f28a73` commit message. No pruning audit, pruned count or v7 count has been seen on any
Pivot A unit.
<!-- protocol parameters, not results: configs/pivot_a_v7.yaml; known numbers: results/pivot_a_q5/finding.json by_k.*.signed -->

**Question.** Does dropping the one-view instances that other cameras should have seen, but
did not, fix v4's duplicate growth at k = 20 without losing real fruit at small k? The
version that answers this is called **v7**.

**v7 (one change to v4).** v7 is Q5's v4 run wrapped by `SingletonPruningAssociator`. It uses
the same CountGD++ detections at each scene's Q5 threshold (0.4), the same VGGT reconstruction
and the same v4 fold cell. After v4 has clustered, every instance seen in one view is lifted by
its median box depth and projected into every other camera. Each other view is labelled out of
frame, no depth, occluded, clear with a detection nearby (`clear_hit`), or clear and empty
(`clear_empty`). The instance is pruned when at least `min_clear_views` views are clear and
empty, and at most `max(0, int(max_support_frac x clear views))` clear views hold a detection.
v7 can only remove one-view instances, so it never raises v4's count. The geometry tolerances
stay at their committed defaults and are not tuned: occlusion 1.0 object size, detection radius
1.0 box size, frustum margin 0.5.
<!-- protocol parameters, not results: configs/pivot_a_v7.yaml audit_run; countonce/merge/visibility.py -->

**Tuned by leave-one-scene-out: the two decision quantities.** Grid: `off` (no pruning, which is
v4) plus `min_clear_views` in {1, 2, 3, 4, 6} x `max_support_frac` in {0.35, 0.65, 0.95}, so
16 cells. For held-out scene h, the cell is the one with the lowest mean APE over the other
eight scenes. Each scene's APE is averaged over k = 3, 5, 10, 20 and the four view samples.
Ties go to the cell that prunes fewer singletons over those eight scenes, then to `off`, then to
higher `min_clear_views`, then to lower `max_support_frac`. Scene h's own runs never take part
in its choice. The detector threshold is Q5's and is not re-tuned.
<!-- protocol parameters, not results: configs/pivot_a_v7.yaml grid, select -->

**How it runs.** There is one pipeline run per Q5 unit: nine scenes x k = 3, 5, 10, 20 x
random0-2 + even, 144 runs. Each runs at the committed default cell (3, 0.35) and writes a
pruning audit for every one-view instance. The decision depends only on the counts of
clear-empty and clear-hit views and on the two tuned quantities. So the v7 count at any cell is
v4's count minus the audit entries that cell prunes. This is exact, not an approximation. Three
checks must hold on all 144 units: (1) re-deciding the audit at (3, 0.35) gives exactly the
run's own pruned set; (2) v4's count before pruning equals Q5's v4 row; (3) the detection count
equals Q5's Sum row. In addition, the pipeline is rerun at each scene's selected cell on the
`even` sample, and its count must equal the replayed count on 36 of 36 units. A scene that
selects `off` is checked against Q5's v4 row. If a check fails, that is a bug: it is fixed and
the run is repeated, and it is recorded in docs/DEVIATIONS.md.
<!-- protocol parameters, not results: configs/pivot_a_v7.yaml audit_run, confirm -->

**False drops of real objects.** FruitNeRF synthetic photos have a true fruit mask. A pruned
detection is `on_fruit` when its box centre lies on a true fruit component in its photo (Q3's
rule, `bench.detector_limited._on` with r = 3), and `off_fruit` otherwise. `off_fruit` is a
detector false positive removed. `on_fruit` is a sighting of a real fruit dropped. That is an
upper bound on real fruit lost, because the same fruit may still be counted by another instance.
The real trees have no per-photo truth, so only their number of pruned detections is reported.
Both are reported per k at each scene's selected cell, over all four view samples.
<!-- protocol parameters, not results: configs/pivot_a_v7.yaml false_drops -->

**Metric and statistics (as Q5).** For each scene, the APE averaged over its four view samples.
MAPE is the nine-scene mean per k, next to Q5's v4, v6, Sum, Max, Median and Tracking on the
same 144 units. The advantage of v7 over each method is the per-scene MAPE difference, with a
95% percentile scene-bootstrap CI (10,000 resamples, seed 0), the number of scenes where v7 is
better and a Wilcoxon p-value. Also reported: mean signed error, the selected cells, the
per-tree table, the number of singletons judged, the association time and the false drops.
<!-- protocol parameters, not results: configs/pivot_a_v7.yaml bootstrap -->

**Adoption rule (v7 as an opt-in variant; v4 stays the shipped default either way).** v7 is
adopted only if all three hold. (a) Its nine-scene MAPE is below v4's at k = 10 and at k = 20,
and at k = 20 the CI of its advantage over v4 lies above 0. (b) At k = 3 and at k = 5 its MAPE
is at most 2 points above v4's. (c) On the synthetic scenes at k = 20, `on_fruit` drops are at
most half of all pruned detections. If v7 is adopted, its config (v4's plus each scene's LOSO
cell) is committed in `configs/` as `v7`.
<!-- decision rule only; no result yet -->

**Gate status, written in advance.** v7's two quantities are tuned on the nine Pivot A scenes
(held out one at a time), and the pruning was designed after seeing the Pivot A k = 20 failure.
So v7 is **never recorded as passing Gate G-A part 1**, whatever its numbers. The part 1 checks
are computed for v7 and reported as descriptive only. A G-A claim for v7 would need data that
played no part in designing it (for example its own pre-registered SparseCount-Synth test run).
In docs/GATES.md it is entered as `v7`, separate from the v4 decision in Q5.
<!-- decision rule only; no result yet -->

**Limits written in advance.** (1) Nine development scenes give wide CIs. (2) The geometry
tolerances are fixed a priori, not tuned. A better setting may exist, but finding it would mean
144 runs per setting. (3) The false-drop measure is an upper bound on synthetic scenes and is
missing on the real trees. (4) The pruning uses VGGT depth, so a bad depth map can make a real
fruit look like it sits in clear, empty view. (5) The v4 fold cells and the threshold were
tuned without pruning, and they are not re-tuned with it.
<!-- decision rule only; no result yet -->

## Q9 v7 singleton pruning: results (not adopted; never a gate pass)

<!-- results/pivot_a_v7/finding.json: adoption, decision, by_k.*.mape, by_k.*.v7_vs, false_drops; results/pivot_a_v7/before_after.csv -->
**Decision: v7 is not adopted.** Rule: "Pre-registration: Q9 v7 singleton pruning" above
(`71c7e98`). (a) fails: v7 is better than v4 at k = 20 (79.8% vs 94.5%, advantage +14.7 points,
CI [+2.9, +26.2], 6 of 9 scenes) but worse at k = 10 (47.5% vs 45.7%). (b) holds, narrowly: v7 is
1.4 points above v4 at k = 3 and 1.9 points above at k = 5, inside the 2-point allowance. (c)
fails: on the synthetic scenes at k = 20, 1,882 of the 1,980 pruned detections (95.1%) lie on a
true fruit, far above the 50% limit. v4 stays the evaluated engine, and no `v7` config is
committed. As registered, v7 is never recorded as passing Gate G-A part 1.

<!-- results/pivot_a_v7/finding.json: checks; results/pivot_a_v7/confirm.csv; results/pivot_a_v7/runs.csv; results/pivot_a_v7/confirm_runs.csv -->
**Checks (all pass).** 144 of 144 audit runs ok, all from the clean pre-registration commit.
Re-deciding each audit at (3, 0.35) gives exactly the run's own pruned set on 144 of 144 units.
v4's count before pruning equals Q5's v4 row on 144 of 144, and the detection count equals Q5's
Sum row on 144 of 144. The pipeline rerun at each scene's selected cell on the `even` sample gives
the replayed count on 36 of 36 units. So the replay is exact and v7 differs from v4 only by the
pruning. Deviations: docs/DEVIATIONS.md "Q9". Figure: `results/pivot_a_v7/pivot_a_v7_error_vs_k.png`.

<!-- results/pivot_a_v7/cells.json; results/pivot_a_v7/loso_cells.csv -->
**Selected cells.** Every held-out scene selected `max_support_frac` 0.95, the top of the grid:
`min_clear_views` 2 for six scenes and 3 for three (real tree 02, apple, peach). No scene selected
`off`. In every fold, 0.65 at the same `min_clear_views` was within 0.1 points of 0.95 in training
MAPE, so the grid edge barely matters. Per the registration the grid was not extended. The held-out scene's own
MAPE (pooled over k) was lower at its selected cell than at `off` in 5 of 9 scenes.

MAPE over the nine scenes on the same 144 units (each scene at its Q5 threshold, 0.4), next to
every Q5 method. The last two columns are v7's advantage over v4 and over v6 in points (positive
means v7 is better), with the number of scenes where v7 is better and the scene-bootstrap CI.
<!-- results/pivot_a_v7/before_after.csv; results/pivot_a_v7/finding.json: by_k.*.v7_vs -->

| k | v7 | v4 | v6 (not adopted) | Sum | Max | Median | Tracking | v7 vs v4 | v7 vs v6 |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 58.7% | 57.4% | 57.3% | 47.5% | 73.9% | 80.1% | 53.1% | -1.4, 0 of 9 [-3.1, -0.1] | -1.4, 2 of 9 [-4.1, +0.1] |
| 5 | 49.1% | 47.2% | 46.5% | 52.3% | 73.0% | 81.8% | 50.5% | -1.9, 2 of 9 [-5.0, +1.5] | -2.6, 1 of 9 [-5.7, -0.0] |
| 10 | 47.5% | 45.7% | 43.7% | 102.2% | 70.3% | 81.2% | 69.0% | -1.7, 3 of 9 [-9.7, +7.3] | -3.8, 2 of 9 [-7.2, -0.4] |
| 20 | 79.8% | 94.5% | 64.8% | 281.2% | 66.8% | 81.0% | 149.6% | +14.7, 6 of 9 [+2.9, +26.2] | -15.0, 1 of 9 [-29.4, -4.0] |
<!-- results/pivot_a_v7/before_after.csv; results/pivot_a_v7/finding.json: by_k.*.v7_vs, by_k.*.signed -->

Mean signed error, v7 then v4: -58.7 / -57.4% at k = 3, -42.7 / -38.5% at k = 5, -8.9 / +2.2%
at k = 10 and +58.1 / +79.0% at k = 20. Pruning lowers the count at every k, including where v4
already under-counts. v6 is better than v7 at every k.

<!-- results/pivot_a_v7/finding.json: false_drops; results/pivot_a_v7/false_drops.csv -->
**False drops of real objects** (each scene at its selected cell, all four view samples; 24
synthetic and 12 real-tree units per k):

| k | synthetic pruned | on a true fruit | off fruit | on-fruit share | real-tree pruned |
|---|---|---|---|---|---|
| 3 | 180 | 177 | 3 | 98.3% | 0 |
| 5 | 592 | 575 | 17 | 97.1% | 15 |
| 10 | 1340 | 1300 | 40 | 97.0% | 75 |
| 20 | 1980 | 1882 | 98 | 95.1% | 319 |
<!-- results/pivot_a_v7/finding.json: false_drops; results/pivot_a_v7/false_drops.csv -->

Per scene, APE in % of v7 / v4 (mean over the four view samples) and the number of pruned
detections at k = 3 / 5 / 10 / 20:
<!-- results/pivot_a_v7/per_tree.csv -->

| scene | true count | cell | k=3 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|---|
| real_tree_01 | 179 | mcv2_f0.95 | 66.2 / 66.2, 0 | 46.4 / 45.4, 7 | 23.3 / 17.2, 44 | 35.3 / 54.0, 134 |
| real_tree_02 | 113 | mcv3_f0.95 | 44.0 / 44.0, 0 | 19.2 / 18.1, 5 | 50.9 / 52.9, 9 | 171.7 / 189.6, 81 |
| real_tree_03 | 291 | mcv2_f0.95 | 77.2 / 77.2, 0 | 67.6 / 67.3, 3 | 39.4 / 37.5, 22 | 5.2 / 3.7, 104 |
| synth_apple | 283 | mcv3_f0.95 | 24.9 / 24.9, 0 | 4.3 / 5.7, 15 | 64.6 / 80.2, 177 | 181.4 / 210.4, 328 |
| synth_lemon | 326 | mcv2_f0.95 | 58.5 / 55.9, 34 | 52.0 / 46.0, 78 | 22.3 / 6.4, 207 | 47.0 / 71.8, 323 |
| synth_mango | 1150 | mcv2_f0.95 | 91.5 / 90.5, 47 | 89.2 / 85.1, 189 | 78.1 / 71.5, 305 | 59.7 / 51.2, 391 |
| synth_peach | 152 | mcv3_f0.95 | 24.8 / 24.8, 0 | 23.7 / 32.6, 54 | 57.9 / 82.7, 151 | 161.0 / 204.8, 266 |
| synth_pear | 250 | mcv2_f0.95 | 61.1 / 53.2, 79 | 60.2 / 50.0, 102 | 28.2 / 11.2, 170 | 24.0 / 46.5, 225 |
| synth_plum | 781 | mcv2_f0.95 | 80.3 / 79.7, 20 | 79.1 / 74.1, 154 | 62.4 / 51.8, 330 | 32.9 / 18.6, 447 |
<!-- results/pivot_a_v7/per_tree.csv -->

<!-- results/pivot_a_v7/finding.json: false_drops, by_k.*.signed; results/pivot_a_v7/per_tree.csv -->
**What the data say.** The on-fruit share is an upper bound on real fruit lost: a pruned
singleton on a true fruit may be a duplicate sighting of a fruit that another instance still
counts. At k = 20, where v4 over-counts by +79%, many of the drops are probably such duplicates,
and v7 does help there. But the count data show that pruning also removes real fruit. Where v4
already under-counts, v7 makes it worse: pear at k = 3 (53.2% to 61.1%), lemon and pear at
k = 10 (6.4% to 22.3% and 11.2% to 28.2%), and mango and plum at every k. Pruning is blind to
whether the count is high or low. Our reading (an interpretation, not a measured cause): at the
0.4 threshold CountGD++ misses many fruit in each photo, so "clear view, no detection nearby"
often means the detector missed the fruit, not that it is absent. The test then reads detector
misses as evidence against real fruit. The selected cells (prune whenever two or three clear views
are empty, whatever the support) make this worse. Real tree 02 at k = 20 keeps a large error
(171.7%) after pruning, so its over-count is not mainly one-view instances.

<!-- results/pivot_a_v7/finding.json: gate_ga_part1_descriptive_only -->
**Gate G-A part 1 checks, descriptive only** (v7 was tuned on these scenes, so this is never a
gate result). (i) would fail: 79.8% at k = 20 is above 47.5% at k = 10. (ii) would fail two of six
checks: Sum at k = 5 (2 of 9 scenes, CI [-21.7, +35.0]) and Max at k = 20 (6 of 9, -13.0 points,
CI [-68.7, +35.7]). Max at k = 5 and 10 and Sum at k = 10 and 20 would pass.

<!-- results/pivot_a_v7/cost.csv -->
**Cost.** The association step takes 10.5 / 10.3 / 20.4 / 46.8 s per tree at k = 3, 5, 10, 20,
against 8.2 / 9.4 / 16.3 / 42.9 s for v4 in Q5. The pruning judges 75.7 / 83.6 / 94.0 / 102.9
one-view instances per tree. Whole-pipeline time with VGGT is 13.3 / 15.0 / 29.6 / 65.8 s.

## Failure analysis

M6 harness, k=10, 16 test windows, v1/v2 tuned on 6 training windows; mean per window
<!-- results/failure_sources_fuji.json summary; per-scene rows results/failure_sources_fuji_rows.csv -->.
Oracle geometry could not be built on Fuji, so the geometry share is not separated.

| condition | method | MAE | signed bias | missed | duplicates | false positives |
|---|---|---|---|---|---|---|
| full | v1 | 79.6 | +70.1 | 51.7 | 0.8 | 121.1 |
| full | v2 | 80.4 | +71.3 | 51.7 | 0.6 | 122.3 |
| oracle detections + estimated geometry | v1 | 24.1 | +24.1 | 10.2 | 34.4 | 0.0 |
| oracle detections + estimated geometry | v2 | 26.9 | +26.9 | 10.2 | 37.1 | 0.0 |

With the real detector, false positives (about 121 per window, an upper bound because some are real apples
outside the GT) and about 52 misses dominate, so the detector is the largest error source. With oracle
detections, duplicates left by association under estimated geometry (about 34-37 per window) dominate. This
also gates R9 (SAM2 mask lifting): R5's own k=10 breakdown, not this one, decides, and it does not exist yet
(TODO: fill from results). The mismatch between MAE here (79.6) and the table above (40.1 for v2 at k=10) is
because predictions here are not ROI-filtered.

COLMAP backbone: 14 of 16 windows fail at k=3 and k=5 (`no_model`); at k=20 COLMAP's MAE is 68.3 higher than
VGGT's, CI [36.2, 96.6] <!-- docs/RESULTS_FUJI_ANALYSIS.md, "COLMAP backbone on the test trees"; results/bench.csv -->.
These rows share the alignment problem and are unreliable.

### SparseCount-Synth validation split (G7)

`scripts/run_failure_sources.py sparsecount`: 77 val scenes at k = 3, 5 and 6 even views (231 scene-k cells), detector frozen on val (threshold 0.05), v2 default settings, v4 with the frozen E4 settings. The test split is untouched. The "estimated geometry" arm is a perturbed oracle (1 deg rotation, 3% translation, 4% depth scale), not VGGT, because the VGGT reconstruction lives on a different pixel grid than the oracle fixture. Mean per cell:
<!-- results/failure_sources_sparsecount.json: summary, attribution; per-cell rows results/failure_sources_sparsecount_rows.csv -->

| condition | method | MAE | signed bias | missed | duplicates | false positives | wrong merges |
|---|---|---|---|---|---|---|---|
| full | v2 | 45.0 | +29.4 | 9.4 | 31.5 | 10.2 | 2.8 |
| full | v4 | 33.1 | +16.2 | 9.4 | 23.2 | 6.1 | 3.8 |
| oracle detections + estimated geometry | v2 | 16.8 | +16.5 | 1.7 | 19.9 | 0.0 | 1.7 |
| oracle detections + estimated geometry | v4 | 11.3 | +8.2 | 1.7 | 13.7 | 0.0 | 3.8 |
| real detections + oracle geometry | v2 | 27.7 | +10.0 | 9.4 | 16.2 | 6.4 | 3.1 |
| real detections + oracle geometry | v4 | 25.8 | +8.1 | 9.4 | 15.8 | 5.3 | 3.7 |
| oracle detections + oracle geometry | v2 | 2.5 | +1.5 | 1.7 | 4.5 | 0.0 | 1.3 |
| oracle detections + oracle geometry | v4 | 3.3 | -1.6 | 1.7 | 1.8 | 0.0 | 1.6 |
<!-- results/failure_sources_sparsecount.json: summary -->

For v4, oracle detections remove 21.9 of 33.1 MAE (66%) and oracle geometry removes 7.3 (22%); for v2, 28.2 and 17.3 of 45.0. The detector is the larger error source, which agrees with the E4 matched 70-scene test comparison (true cameras lower v4 from 140.1% to 125.6%, still above Max). Geometry is the second source and mostly shows up as duplicates: with oracle detections, estimated geometry leaves 13.7 duplicates per cell for v4 against 1.8 with oracle geometry. Limits: the geometry arm is a fixed perturbation, not VGGT's real error, so the 22% is a rough guide to how much perfect geometry would help, not a measurement of VGGT; renders are 96 px primitives.
<!-- results/failure_sources_sparsecount.json: attribution, summary; bench/sparsecount/submissions/synth_only_pooled.csv -->

### Labelled failure gallery (A7)

Ten real k=10 windows, labelled `bad_geometry` (2), `missed` (3), `duplicate` (3) and `false_positive` (2),
in `docs/FAILURE_GALLERY.md` <!-- results/failure_gallery.csv, from results/failure_sources_fuji_rows.csv -->.
Records are text only (window id, input hash, counts): no Fuji image is shown, per PLAN §0.1 rule 4. R5 is
`[!]`, so the source is the pre-R1 M6 breakdown above, not R5's own; the export script reruns on R5's rows
file once it exists. Labels are each window's dominant error term, not a hand audit of boxes.

## Limitations

- All real-data numbers are pre-alignment-fix; the headline result is pending R1/R5.
- Eight trees: CIs resample trees, not windows, and are wide. Paired Wilcoxon p-values are mostly above 0.05
  <!-- docs/RESULTS_FUJI.md paired table -->.
- Fuji has no per-pixel depth or own camera poses, so oracle-geometry ablations are impossible there.
- v3 was trained on synthetic data only with no Fuji fine-tune; synthetic gains do not transfer yet
  <!-- results/bench.csv vs results/v3_capped_synth_eval.csv -->.
- No own captures and no DG-Net run. The only tracking baseline is the in-repo `tracking` method (Pivot A); CountVid was not run, so H-a of PLAN §2.4 is untested.
- FruitNeRF evaluation is the 9-scene Pivot A sweep only (small sample, one detector); there is no full-benchmark FruitNeRF number.
- Fuji images are not redistributed; web demos use synthetic or CC BY content only.

## Related work

Full notes with read-coverage tags and page citations are in `docs/RELATED_WORK.md`. FruitNeRF, FruitNeRF++,
Liu et al., CountVid, DG-Net and OneScene-Bench were read in full; page numbers are PDF pages of the arXiv versions.

<!-- docs/RELATED_WORK.md (read in full, page-cited; not a results CSV) -->

- **FruitNeRF** (Meyer et al., arXiv 2408.06190): takes posed monocular images, makes fruit masks with
  Grounded-SAM, trains a semantic NeRF, exports a fruit point cloud and counts it with cascaded DBSCAN and
  template-matched clustering (pp. 1-4). It reports F1 about 0.88 on six synthetic trees with SAM masks (p. 8)
  and, with ground-truth masks on one synthetic apple tree, unreliable counts below about 20 images (p. 6).
  Training took about 12 min (small) or 2.5 h (big) on an A5000 (p. 5). CountOnce instead uses feed-forward
  reconstruction and a per-image detector with no per-scene training; its dataset (CC BY 4.0, Zenodo 10869455)
  is our zero-shot target (R7).
- **FruitNeRF++** (Meyer et al., arXiv 2505.19863): adds a contrastive neural instance field so counting needs no
  fruit-shape template (pp. 1, 3-5). It reports mean F1 0.832 with Grounded-SAM masks on the synthetic set (p. 6)
  and 0.765 on Fuji-SfM, with about 8 h training there (p. 7). Same contrast with CountOnce: per-scene
  optimisation versus sparse-view feed-forward association. Whether either method is more accurate at small k is
  untested here; neither paper evaluates below 5 views.
- **Tracking-based fruit counting** (Liu et al., arXiv 1804.00307): FCN segmentation, Kalman-corrected KLT
  tracking with the Hungarian algorithm, then an SfM 3D correction that merges double-counted tracks (pp. 3-7).
  On oranges the tracking count was 4049 against 3456 by hand, and 3449 after the 3D correction (p. 6).
- **2025-2026 components** (MapAnything arXiv 2509.13414, CountGD++ arXiv 2512.23351, VGGT-Omega arXiv
  2605.15195; abstracts and model cards only, `docs/RELATED_WORK.md` §2b). MapAnything (Apache-2.0 checkpoint) and
  CountGD++ (MIT) are wired as a backbone and a detector and CPU-tested with fakes; neither has run on real data, so
  no number is claimed. Their pre-registered tests (metric size and count parity on FruitNeRF; val-only detector
  recall on SparseCount-Synth) and the closed-loop v6 association are in `docs/ABLATIONS_V6.md`. VGGT-Omega is a
  candidate backbone only; the VGGT-Ω authors reported (Aug 2026) possible benchmark contamination in an ancestor checkpoint of the released 1B model, so treat its paper results with care.
- **Video counting** (CountVid, DG-Net): see `docs/RELATED_WORK.md` §2. Not run; no comparison is claimed.
- **Epipolar/geometric grouping** (C-DOG and similar): see `docs/RELATED_WORK.md` §3. Not run.
