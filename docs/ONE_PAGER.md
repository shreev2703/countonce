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
Full draft: [paper/paper.md](paper/paper.md) (every number cites its CSV).
<!-- results/k20_diagnosis/summary.csv (a_vggt, b_truepose, c_proxydepth at k=20); results/detector_limited/recall_rule.csv -->

Main figure: [`docs/assets/pivot_a_where_3d_beats_max.png`](assets/pivot_a_where_3d_beats_max.png)
(also at the top of the [README](../README.md)).

## Honest limits
- Tiny sample: 9 scenes. The scene-level 95% CI of the 10-view advantage includes 0. Descriptive only.
- Mango and plum scenes are undercounted by about 100% by every method (the detector finds under 6% of fruit).
- On the real FruitNeRF demo trees, one run each gave 156/196/189 against hand counts 179/113/291.
- The Fuji-SfM orchard numbers were measured before a window-alignment fix and are **not final**;
  the rerun (R1 to R5) has not been done. The west-overview alignment gate currently fails.
- The "geometry beats simple baselines" gate was not met. No own photos have been captured or hand-counted.
- Accuracy on a held-out real photo set has not been measured.

## Live demo
**Not hosted yet.** URL: `TODO: fill after first Vercel deploy` (steps in [MORNING_SUMMARY.md](MORNING_SUMMARY.md)).
Local: `cd web && npm ci && npm run dev`, then open <http://localhost:3000/demo/tiny>.

## Ask for the meeting
Decide whether to (a) capture and hand-count own photos for a real evaluation, or (b) finish the
Fuji rerun first. Data credit: FruitNeRF dataset, CC BY 4.0 (Meyer, Gilson, Schmid, Stamminger).
