# CountOnce write-up (skeleton)

Status: skeleton, 2026-12-09. Every number below sits next to an HTML comment naming the CSV or JSON it was
copied from. A cell reads `TODO: fill from results` only where the producing task is `[!]` in
`TASKS_OVERNIGHT.md` (R1, R2, R3 full sweep, R4, R5, R7, R9). Nothing here is estimated or rounded from memory.
Related: [[HANDOFF]] [[DECISIONS]].

> **Read this first.** All Fuji-SfM numbers currently on disk use protocol `fuji_core_v2`, produced before the
> window-alignment fix (`docs/RESULTS_FUJI_ANALYSIS.md`, "Known problem"). They are kept below as a labelled
> *pre-R1 reference* and are **not** the result of this report. The result tables (R1, R5, R7) are empty until
> the joint rerun (R1) and the frozen-config test run (R5) are done.

## Abstract

CountOnce counts unique objects (here, apples on a tree) from a small set of unordered photos by detecting
objects per image, lifting detections to 3D with a feed-forward reconstruction (VGGT), and merging detections
of the same object across views. The hypothesis under test (PLAN §2.4) is that geometry-aware association
improves unique-object counting from sparse views over per-image baselines (Sum, Max, Median), over simple 3D
clustering (v1), and over video tracking.

Status of the evidence: TODO: fill from results (R1, R5, R7 are blocked, see `docs/GATES.md`). The only
real-data evidence so far is the pre-R1 Fuji-SfM run, which is mixed: gate G3 is recommended *not met*, and
the per-image Max baseline has the lowest MAE at k=10
<!-- results/benchmark_summary.csv: fuji_sfm,max,10,mae = 31.06; countonce_v2,10,mae = 40.12 (protocol fuji_core_v2, superseded) -->.
No claim of superiority over video tracking is made: CountVid and DG-Net were not run.

## Problem

Given k unordered photos of one scene and a text prompt ("apple"), output one integer: the number of distinct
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

![MAE and 95% CI versus k](../results/figures/error_vs_views.png)

Generated by `bench/figures.py::fig_error_vs_views` from `results/benchmark_summary.csv`; the website copy is
`web/content/benchmark/error_vs_views.json`. The figure currently plots the pre-R1 `fuji_core_v2` rows
(table above), so it must be regenerated after R1 and R5. Shape in the current data: MAE is lowest at k=10
for v2, v1, sync, Max and Median, and highest at k=20 for every method
<!-- results/benchmark_summary.csv, rows in the table above -->.

## Ablations

### R3: detector tiling (per-frame precision/recall, training split)

Per-frame detection on 60 training frames, 1187 GT apples
<!-- results/detector_sweep_fuji_train.csv: tp+fn = 35+1152 = 1187 -->.
Rows are a partial sweep (gdino-tiny and gdino-base, tiling off/640/960, thresholds 0.1/0.2/0.3);
R3 itself is `[!]`, so no tiling setting is frozen.
<!-- all cells: results/detector_sweep_fuji_train.csv -->

| detector | tiling | thr | precision | recall | F1 | s/frame |
|---|---|---|---|---|---|---|
| gdino-tiny | off | 0.1 | 0.0069 | 0.0295 | 0.0112 | 0.87 |
| gdino-tiny | off | 0.2 | 0.0066 | 0.0059 | 0.0062 | 0.87 |
| gdino-tiny | 640 | 0.1 | 0.0084 | 0.0868 | 0.0153 | 6.61 |
| gdino-tiny | 960 | 0.1 | 0.0090 | 0.0623 | 0.0157 | 4.04 |
| gdino-base | off | 0.2 | 0.0099 | 0.0371 | 0.0157 | 0.48 |
| gdino-base | 640 | 0.3 | 0.0117 | 0.0505 | 0.0190 | 45.83 |
| gdino-base | 960 | 0.3 | 0.0125 | 0.0354 | 0.0185 | 6.77 |

Reading: tiling raises recall (gdino-tiny at 0.1: 0.0295 to 0.0868 with 640 px tiles) but at 4-8x the time per
frame, and precision stays below 0.013 in every row, so the detector produces on the order of 100 false
positives per true positive at these thresholds <!-- results/detector_sweep_fuji_train.csv fp/tp columns -->.
Precision/recall here are against labelled apples within the frame and use the matching rule in
`bench/detector_pr.py`; the frozen-config choice is TODO: fill from results.

### R4: ghost filter (`hallucination: drop`)

TODO: fill from results (R4 is `[!]`; `results/ghost_sweep_fuji_train.csv` does not exist).

### Association variants

From the pre-R1 table: sync is within 1.6 apples of v2 at every k, and v3 (synthetic-only training) is worse
than v2 at k=10 (paired diff 25.5 [9.8, 40.2]) <!-- docs/RESULTS_FUJI.md paired table; results/bench.csv -->.
Synthetic component results are in `docs/RESULTS_V3_SYNTH.md`
<!-- results/synth_component_summary.csv, results/v3_capped_synth_eval.csv -->.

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
- Detector precision on Fuji is under 2% per frame at every swept setting
  <!-- results/detector_sweep_fuji_train.csv -->; the downstream count is therefore dominated by detection, not
  association.
- Fuji has no per-pixel depth or own camera poses, so oracle-geometry ablations are impossible there.
- v3 was trained on synthetic data only with no Fuji fine-tune; synthetic gains do not transfer yet
  <!-- results/bench.csv vs results/v3_capped_synth_eval.csv -->.
- No own captures, no video-tracking baseline (CountVid) and no DG-Net run; H-a of PLAN §2.4 is untested.
- No FruitNeRF evaluation (data not downloaded).
- Fuji images are not redistributed; web demos use synthetic or CC BY content only.

## Related work

Full notes with read-coverage tags are in `docs/RELATED_WORK.md`. Tags there: statements about CountVid,
DG-Net and OneScene-Bench come from full-text reads; the two FruitNeRF entries below were **not** read in
this repository, so they carry only abstract-level claims written from memory and must be verified against the
papers before submission (TODO: verify citations).

- **FruitNeRF** (Meyer et al., 2024): counts fruit by fitting a neural radiance field with a semantic field
  from segmentation masks, then clustering the exported 3D points. It needs per-scene optimization of a NeRF
  from a dense capture with known poses. CountOnce instead uses a feed-forward reconstruction and a
  per-image detector, with no per-scene training, and its dataset (CC BY 4.0, Zenodo 10869455) is our
  zero-shot target (R7).
- **FruitNeRF++** (2025): extends the idea to multiple fruit types with an instance-aware (contrastive)
  radiance field. Same contrast with CountOnce: per-scene optimization versus sparse-view feed-forward
  association. Whether either method is more accurate at small k is untested here.
- **Video counting** (CountVid, DG-Net): see `docs/RELATED_WORK.md` §2. Not run; no comparison is claimed.
- **Epipolar/geometric grouping** (C-DOG and similar): see `docs/RELATED_WORK.md` §3. Not run.
