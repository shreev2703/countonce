# Résumé bullets and project summary

Plain wording, committed numbers only; each one cites its source in a comment. Pick 3 or 4. Related:
[INTERVIEW_PREP](INTERVIEW_PREP.md), [TALK_OUTLINE](TALK_OUTLINE.md).

## Bullets

- Built CountOnce, an open-source Python/PyTorch pipeline that counts objects across a few photos.
  It detects the object in each photo, reconstructs the scene with VGGT, and merges detections of
  the same object in 3D. Ships as a CLI, a REST API with an MCP tool, and a Next.js 3D workbench
  that shows the evidence for every merge.
- Found why counting error grew with more photos. In a controlled ablation on a synthetic apple tree
  (283 fruit, 20 photos), true camera poses changed the count by under 2% (1430 to 1404), while
  better depth raised true matches inside the merge gate from 19% to 89%. So monocular depth, not
  pose, was the error source.
  <!-- results/k20_diagnosis/summary.csv: a_vggt, b_truepose, c_proxydepth at k=20 -->
- Replaced depth-based merging with epipolar matching, union-find tracks and DLT triangulation,
  tuned with leave-one-scene-out. On 9 FruitNeRF trees, MAPE fell from 174.3% to 72.9% at 20 photos
  and from 62.1% to 47.5% at 10 photos. The project's own success gate was still not met, and that
  is reported as such.
  <!-- results/pivot_a_v4/before_after.csv; docs/GATES.md "G-A part 1: NOT met" -->
- Built a 504-scene synthetic benchmark across 7 domains, with exact instance masks, depth, frozen
  train/val/test splits and per-domain bootstrap CIs. It showed the method losing to a per-photo
  baseline (140.1% vs 97.3% MAPE). A pre-registered follow-up fix failed its criterion and was not
  adopted.
  <!-- configs/sparsecount/manifest.csv; bench/sparsecount/submissions/synth_only_pooled.csv; results/pivot_a_v5/per_tree.csv -->

## Two-sentence summary (for applications)

CountOnce is a research prototype that counts objects from a handful of photos by reconstructing the
scene in 3D, so an object seen in several photos is counted once. I diagnosed why its error grew
with more photos (bad monocular depth, not camera pose), replaced depth-based merging with
triangulation, and cut the 20-photo error from 174% to 73% MAPE on 9 benchmark trees, while
reporting that it still does not beat simple baselines everywhere.
<!-- results/k20_diagnosis/summary.csv; results/pivot_a_v4/before_after.csv -->

## Words to avoid

None of these appear above: "novel", "state-of-the-art", "robust", "cutting-edge", "leveraged",
"spearheaded", "revolutionary", "production-grade". The system is a research prototype with a
failed gate, and the bullets say so.
