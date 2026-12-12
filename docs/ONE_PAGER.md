# CountOnce: one-page summary

*Research prototype. Numbers are copied from [REPORT.md](REPORT.md#pivot-a-controlled-fruitnerf-sweep-f1); full status in [STATUS.md](STATUS.md).*

## Problem
Counting objects (here, fruit on a tree) from several photos is error-prone. Counting each photo
and summing double-counts anything seen twice. Taking the largest single-photo count misses
occluded or out-of-frame fruit. Neither knows which detections are the same physical object.

## Method
1. An open-vocabulary detector (GroundingDINO) finds the prompted object in each photo.
2. A feed-forward 3D model (VGGT) estimates cameras and depth, so each detection gets a 3D position.
3. Detections from different photos are merged when they land at the same 3D place. Two detections
   in one photo are never merged (one object cannot appear twice in an image).
4. The count is the number of merged groups. A confidence score reports how much it depends on settings.

## Finding
On 9 FruitNeRF scenes (6 synthetic, 3 real), 3D merging (CountOnce v2) beats the Max-per-photo baseline
with 3, 5 and 10 views (MAPE 56.3, 54.4, 62.1% vs 77.1, 78.5, 74.8%) but loses with 20 views
(174.3% vs 72.4%), so it is **not** better than Max overall (86.8% vs 75.7% pooled).
Tracking is the best of the five methods on the 3 real trees pooled (55.3% vs Max 68.9% and v2 90.4%),
but not at k = 3 or 5 (Sum and v2 are better there) and not on the synthetic trees, where Max is better.
This is on sparse sampled photos, the same for every method; tracking on continuous video was not run.

**v4 rerun (triangulated association, leave-one-scene-out):** MAPE 65.1, 57.6, 47.5, 72.9% at k = 3, 5, 10, 20, against 56.3, 54.4, 62.1, 174.3% for v2 and 77.1, 78.5, 74.8, 72.4% for Max. v4 beats Max at k = 3, 5, 10 but not at k = 20, improves on v2 at k = 10 and 20 but not at k = 3, and does not beat Sum at k = 3 or 5. The apple tree is still over-counted at k = 20 (MAPE 142%). The "engine works" gate is not met.
<!-- results/pivot_a_v4/finding.json, before_after.csv, per_tree.csv -->

Why v2 fails at 20 views: a diagnosis on the apple tree (one scene, proxy "true depth") points to monocular depth,
not cameras or association. Perfect cameras leave the count at 1404 vs 1430; better depth cuts the median lift error
from 4.1 to 0.5 fruit diameters and the count by 37%. Five of the 9 scenes are limited by the detector (Max recall
under 20%), so they say little about counting. v4 removes depth from association wherever two views can decide, which cuts but does not remove the over-count.
Full paper (14 sections): [paper/paper.md](paper/paper.md) (every number cites its CSV).
<!-- results/k20_diagnosis/summary.csv (a_vggt, b_truepose, c_proxydepth at k=20); results/detector_limited/recall_rule.csv -->

Main figure: [`docs/assets/pivot_a_where_3d_beats_max.png`](assets/pivot_a_where_3d_beats_max.png)
(also at the top of the [README](../README.md)).

## Beyond the fruit sweep
- **SparseCount-Synth:** 504 synthetic scenes, 7 domains, exact IDs (357 train / 77 val / 70 test). Synthetic, 96 px: a component test, not real-photo evidence.
- **VLM baseline (one free-tier model, 6 photos):** MAPE 42.1%, signed -31.6% (undercounts) on 73 scenes; 56.2% on the 3 real trees against 32.7% for v4 at 10 photos. Not a frontier comparison.
- **Next-best-view (simulation, oracle association):** guided beats random by 0.7 points at k = 5 (1.5% vs 2.2%), but the paired CI [-1.4, +0.03] reaches 0, so the benefit is not demonstrated.
- **Ranges:** the sensitivity range contains the hand count on 1 of 9 real trees at k = 3 and 5 of 9 at k = 10. Conformal intervals reach 89% at the 80% level only by being thousands of objects wide; none is a guarantee at n = 9.
- **Collections:** the sampled-spot total keeps its nominal 90% interval in simulation for 20 of 400 trees (0.894) but under-covers for skewed counts at 5 or fewer spots (0.829, 0.742).
<!-- results/a12_vlm/REPORT.md; bench/sparsecount/submissions/scores.csv; results/nbv/summary.csv, paired.csv; results/calibration/coverage.csv; docs/COLLECTION_COVERAGE.md; configs/sparsecount/manifest.csv -->

## Honest limits
- Tiny sample: 9 scenes. The scene-level 95% CI of the 10-view advantage includes 0. Descriptive only.
- Mango and plum scenes are undercounted by about 100% by every method (the detector finds under 6% of fruit).
- On the real FruitNeRF demo trees, one run each gave 156/196/189 against hand counts 179/113/291.
- Fuji orchard: the pre-fix numbers are superseded. After the alignment fix the rerun stopped because 6 of 12 training windows fail the a-priori camera-rotation gate, so no Fuji result exists (`docs/GATES.md`, A14).
- The "geometry beats simple baselines" gate was not met. No own photos have been captured or hand-counted.
- Accuracy on a held-out real photo set has not been measured. No CountOnce score on SparseCount-Synth is committed.

## Live demo
**Not hosted yet.** URL: `TODO: fill after first Vercel deploy` (steps in [MORNING_SUMMARY.md](MORNING_SUMMARY.md)).
Local: `cd web && npm ci && npm run dev`, then open <http://localhost:3000/demo/tiny>.

## Ask for the meeting
Decide whether to (a) capture and hand-count own photos for a real evaluation, or (b) resolve the Fuji
rotation gate (drop k = 5 or fix the orientation convention) first. Data credit: FruitNeRF dataset, CC BY 4.0 (Meyer, Gilson, Schmid, Stamminger).
