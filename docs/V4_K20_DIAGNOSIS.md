# Why v4 over-counts at k=20 (E6, G-A part 1)

**Dominant duplicate source: fragmentation of triangulated multi-view tracks, not the single-view depth-lift fallback.** On apple at k=20, 630.5 of 698.3 duplicate instances (90%) are extra *multi-view tracks* of a fruit that already has an instance; only 67.8 (10%) are single-view fallback instances. 75% of all union attempts are refused at k=20 (4408 of 5884), and in 55% of the fruits whose boxes ended up in two or more instances (108.8 of 197.8) a refused union joins them.

Scope and limits (read first):
- CPU only, from committed runs: `results/pivot_a_v4/v4_runs.csv` (144 runs, 9 scenes x k {3,5,10,20} x 4 samples) and each run's `result.json`. Nothing was rerun, no model was loaded. Code: `bench/v4_k20_decompose.py`.
- Truth exists for **apple only** (SC2 rebuild from true poses + binary masks, `results/k20_diagnosis/gt_fruits_apple.npz`, 25 of 300 images have masks). Detections are labelled with the A2 centre rule (DEVIATIONS A2), an approximation. Apple is a single scene, so the dominant-source claim is one tree; the mechanism table over all 9 scenes needs no truth and is consistent with it.
- Numbers are means over the 4 samples (even, random0-2) per k. The apple mean MAPE here (36.9, 13.2, 29.2, 142.1% at k=3, 5, 10, 20) is the committed sweep over those 4 samples; the LOSO-grid figures quoted in the xfail reason (0.302 / 1.443) are a different sample set.

## 1. Per-k error decomposition, apple (gt 283)
`results/v4_k20_diagnosis/decomposition_apple.csv` (per run + mean rows).

| k | pred | missed | duplicates | of which single-view fallback | of which multi-view track | false-positive instances | wrong merges |
|---|---|---|---|---|---|---|---|
| 3 | 178.5 | 141.0 | 37.0 | 22.2 | 14.8 | 42.8 | 34.8 |
| 5 | 245.8 | 112.2 | 109.0 | 41.5 | 67.5 | 48.5 | 78.8 |
| 10 | 365.5 | 88.0 | 267.2 | 62.8 | 204.5 | 50.2 | 150.5 |
| 20 | 685.2 | 46.8 | 698.2 | 67.8 | 630.5 | 77.0 | 330.2 |

Definitions: *missed* = true fruit with its mask set in at least one chosen view but in no instance; *duplicates* = instances beyond the largest one per detected true fruit; *false-positive instances* = instances holding no labelled detection; *wrong merges* = detections of a different true fruit than the majority in the same instance. Identity: `pred = detected_true + duplicates + fp_instances - wrong_merges` (CSV column `merge_saving` is the wrong-merge term).

Reading: misses shrink with k (141 to 47) and wrong merges grow (35 to 330), but the swing from an under-count at k=5 (-13%) to +142% at k=20 is the duplicate column, 109 to 698. Fallback duplicates are nearly flat from k=10 (63) to k=20 (68) while track duplicates triple.

## 2. Mechanism per k
`results/v4_k20_diagnosis/mechanism_all_scenes.csv` (per scene and an `ALL` row; apple columns also in the decomposition CSV).

| k | fallback share of instances (apple / all 9) | fallback share of detections (apple / all) | union attempts refused by reprojection (apple / all) | cannot-link refusals (apple) | chains broken (apple) | of which reproj-refused | never paired |
|---|---|---|---|---|---|---|---|
| 3 | 58.2% / 76.1% | 40.7% / 64.0% | 19.5% / 14.9% | 5.8 | 32.8 | 1.2 | 31.5 |
| 5 | 43.3% / 68.1% | 26.7% / 52.2% | 46.4% / 35.2% | 35.0 | 75.0 | 4.8 | 70.2 |
| 10 | 29.8% / 50.8% | 15.9% / 32.5% | 60.4% / 50.4% | 147.0 | 129.2 | 26.5 | 102.8 |
| 20 | 16.0% / 37.4% | 7.4% / 20.2% | 75.0% / 63.2% | 688.2 | 197.8 | 108.8 | 89.0 |

"Fallback" = instances with one box (`single_view_depth_lift`); their count is about constant in k (apple 103 to 110) so their share falls. "Union attempts refused" = pair edges rejected by the track reprojection check (`reproj_reject` evidence) over all pair edges the solver proposed. "Chain broken" = a true fruit whose labelled boxes end in two or more instances; "reproj-refused" if a refused union joins two of those instances, else "never paired".

## 3. What drives the k=20 duplicates
1. Not depth lift. The fallback is the whole story at k=3 (58% of instances) but its absolute count does not grow, while duplicates grow 19-fold.
2. Track fragmentation. Duplicate multi-view tracks go 14.8, 67.5, 204.5, 630.5 with k. The refused-union share rises 19% to 75%. The v4 check takes the **maximum** reprojection error over every box of the merged track (`_triangulate` in `countonce/merge/triangulate.py`), so as a chain accumulates boxes one pose-noisy or mislabelled box vetoes the whole union. At k=20 a fruit is seen by up to 20 boxes, so the veto probability rises, and the failed chain leaves two or more partial tracks that the later track-merge step also tests with the same max rule.
3. A second, smaller source: 89 of 198 broken chains at k=20 are never paired (no refused edge connects them); these are candidates the epipolar/Hungarian stage never linked and are not addressed by the registered fix.
4. Caveat on causality: the refusal counts are an association, not an ablation. The registered v5 rerun is the test of whether the max-rule veto is causal.

## 4. Pre-registered v5 candidate
`configs/pivot_a_v5.yaml` (committed before any v5 run). Flag: `Config.v4_trim_frac` / `V4Config.trim_frac` (default 0.0 = v4 bit for bit, covered by `tests/test_triangulate_v4.py`). For a track of n >= 4 boxes whose max error exceeds `v4_reproj_thr`, drop the worst floor(n x 0.25) boxes by reprojection error, refit, and apply the threshold to the kept boxes only. The fraction is fixed from this diagnosis, not tuned; the LOSO grid and fold selection are v4's exactly (9 cells, cell chosen on the other 8 scenes, no test-split tuning).

Decision rule written in the config: P1 apple k=20 MAPE <= k=10 MAPE + 0.10; P2 9-scene mean MAPE at k=20 at least 10 points below v4's 72.9%; P3 k=3/5/10 means no more than 3 points above v4 (65.1, 57.6, 47.5). All three, else a negative result and v5 is not adopted. The rerun and G-A part 1 are not claimed here; the rerun is queued in `docs/GATES.md`.

Reproduce: `.venv/bin/python -m bench.v4_k20_decompose` (about 15 s, CPU).
