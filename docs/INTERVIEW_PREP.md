# Interview prep: the 12 hardest questions about CountOnce

Short answers with the file to open if the interviewer wants to go deeper. Numbers come from
committed files, cited in comments. If an answer and [REPORT](REPORT.md) or [GATES](GATES.md)
disagree, those files win. Related: [TALK_OUTLINE](TALK_OUTLINE.md),
[RESUME_BULLETS](RESUME_BULLETS.md).

## 1. Why VGGT, and not COLMAP or classical SfM?

Few photos, little texture, repeated objects: classical SfM often fails to register at all. In the
Fuji runs, COLMAP failed on 28 of 32 windows at 3 and 5 photos (pre-fix alignment, so indicative).
VGGT predicts cameras, depth and point maps in one forward pass from the photos alone, needs no
calibration, and fits the 8 GB laptop GPU: peak VRAM 3.8 to 6.0 GB for 3 to 20 photos at 518 px.
Its cameras turned out good enough (about 2.4° rotation error on the apple tree at 20 photos); its
depth did not (question 2). Code: `countonce/recon/vggt.py` (`VGGTMethod`). Cost: the default
VGGT-1B weights are non-commercial (CC BY-NC 4.0), recorded in `docs/MODEL_CARD.md`.
<!-- docs/STATUS.md (COLMAP row); results/pivot_a_v4/cost.csv (peak_vram_mb_max); results/k20_diagnosis/summary.csv (a_vggt k=20 cam_rot_err_deg_median) -->

## 2. Why does depth fail, and how do you know it is depth and not pose?

I ran a three-way ablation on the synthetic apple tree at 20 photos (`bench/k20_diagnosis.py`,
`docs/K20_DIAGNOSIS.md`):

- (a) VGGT cameras and depth: v2 counts 1430.
- (b) True cameras with VGGT depth: 1404, almost unchanged.
- (c') True cameras with proxy fruit-surface depth: 878. True matches inside the merge gate rise
  from 19% to 89%, and median lift error drops from 4.12 to 0.53 fruit diameters.

Monocular depth on foliage is off by several fruit diameters. A box lifted that far from its
object never merges, so every extra photo adds unmerged duplicates and the over-count grows with k.
Caveats: one scene, and (c') is a proxy built from rebuilt fruit centres, not real true depth.
<!-- results/k20_diagnosis/summary.csv -->

## 3. How does the triangulation (v4) work?

`countonce/merge/triangulate.py`, `V4Associator.associate`:

1. For each photo pair (`_pair_edges`, `_match_pair`), gate candidate box matches by the
   **epipolar distance** of the box centres, using the fundamental matrix from VGGT's cameras
   (`_Cams.fundamental`) and normalised by box size. The cost adds a DINOv2 crop dissimilarity
   (`countonce/merge/appearance.py`, `DinoV2Extractor`) and a third-view support term
   (`_support`). Each pair is solved with Hungarian assignment (`scipy.optimize.linear_sum_assignment`).
2. Pairwise matches are joined into tracks with **union-find** (`_UF`, `_join`), cheapest first. A
   union is refused if it would put two boxes from one photo in a track, or if the track fails
   **DLT triangulation** (`_triangulate`: positive depth, reprojection error under a threshold
   relative to box size).
3. Tracks whose 3D points lie within `merge_radius` object sizes are merged (`_merge_tracks`).
   Single boxes a track explains by reprojection join it (`_absorb`).
4. Boxes still alone fall back to depth lifting and carry the flag `single_view_depth_lift`.

Every threshold is relative to object size (box pixels × depth / focal), so the count does not
depend on VGGT's arbitrary scale, and the output does not depend on photo order.

## 4. What is Gate G-A, and why did it fail?

G-A ("the engine works") needs, on Pivot A with leave-one-scene-out tuning: v4 error at 20 photos
no worse than at 10, **and** v4 beating Sum and Max at 5 or more photos on most scenes, with
scene-bootstrap CIs. Then it has to hold on the SparseCount-Synth test split
(`docs/MASTER_PROMPT.md` §3). It failed. v4 is 72.9% MAPE at 20 photos against 47.5% at 10, and at
3 photos Sum is significantly better. On the synthetic test split v4 (140.1%) loses to Max
(97.3%). The decision and evidence are in `docs/GATES.md` ("G-A part 1: NOT met").
<!-- results/pivot_a_v4/finding.json; bench/sparsecount/submissions/synth_only_pooled.csv -->

## 5. Why not just track objects through a video?

Tracking needs ordered, dense frames; CountOnce targets a handful of photos with large viewpoint
gaps, where IoU and Kalman association break. It is still the first baseline a reviewer asks for,
so it was run on the same detections (`bench/baselines/tracking.py`, ByteTrack via
`bench/baselines_track.py`). On the 3 real trees, tracking was the best of the five original
methods pooled (55.3% vs v2's 90.4%), but not at 3 or 5 photos and not on the synthetic trees.
Tracking on continuous video was not run.
<!-- results/pivot_a/finding.json: finding -->

## 6. The baselines are trivial. Why do they sometimes win?

Sum over-counts (every overlap again) and Max under-counts (no photo sees everything), so they
bracket the truth. When the detector misses many objects, Sum's double counts and the misses
cancel by accident. On demo tree 1, Sum gives 178 for a hand count of 179, while CountOnce gives
156. The workbench says this out loud rather than hiding it. Code: `bench/baselines/__init__.py`.
<!-- web/public/demo/fruitnerf-tree-01/comparison.json -->

## 7. Nine scenes is tiny. How did you avoid overfitting?

- **Leave-one-scene-out**: each scene is scored with v4 settings tuned on the other eight
  (`bench/v4_loso.py`, `bench/sc3_loso.py`; folds in `results/v4/loso_folds.csv`).
- **Pre-registration**: the v5 fix had pass/fail criteria (P1-P3) written before the run. It failed
  P1 and was not adopted.
- **Test splits are read once**, with thresholds frozen on validation
  (`configs/sparsecount/detector_frozen.yaml`).
- Everything is labelled descriptive: the scene-level CIs are wide. Honest limit: the v4 *design*
  was chosen after seeing these scenes, which LOSO does not undo.

## 8. How do you know the detector is the bottleneck?

It is the larger share of today's error, but not the only bottleneck, and the oracle check (Q4)
measured that directly. It re-ran v4 and v6 with ground-truth boxes from the instance masks on the
same VGGT reconstructions: 5,701 runs (5,544 on SparseCount-Synth val, 157 on the FruitNeRF
synthetic apple), pre-registered with a decision rule before any run. True boxes remove 81% of
v4's error at 5 photos (162.7% to 30.9%). But with perfect boxes v4's error still *rises* with
more photos (22.1%, 30.9%, 69.0%, 99.9% at 3, 5, 10, 20) and is worse than Max on the same boxes
at 5, 10 and 20 photos (+21.4, +61.0, +92.8 points, CIs exclude 0). By the registered rule the
outcome is "merging still needs work": a better detector (CountGD++, Q3) helped v4 at 3 to 10 photos in Q5, but
the 20-photo collapse is association. v6 with true boxes is much better than v4 at 20 photos
(-67.0 [-80.4, -54.5] points) and still above Max. Details: `docs/GATES.md` ("Q4 oracle check").
<!-- results/oracle/finding.json (outcome, n_runs, v4.synth_mape, v4.O3_numbers); docs/GATES.md "Q4 oracle check" -->

## 9. Your count comes with a range. Is that a confidence interval?

No. The default range is a **sensitivity range**: counts over a grid of merge strictness and
detector thresholds (`countonce/confidence.py`, `sensitivity_range`), labelled
`confidence_method="sensitivity"`. It shows how fragile the count is, not where the truth lies.
Conformal and Jackknife+ intervals are implemented (`countonce/conformal.py`), but with only nine
real trees they are either miscalibrated or too wide to be useful. The coverage file behind that
statement is not committed yet, so I would not quote its numbers.

## 10. Why build a synthetic benchmark, and what does it get wrong?

Real multi-view data with per-object identity is scarce: FruitNeRF has hand counts but no
instance masks, and Fuji-SfM is non-commercial with an alignment issue. SparseCount-Synth gives
exact IDs, masks, depth and cameras across 7 domains, 504 scenes, and splits frozen by seed hash
(`synth/sparsecount.py`, `docs/SPARSECOUNT_DATASHEET.md`). Its weakness is the domain gap:
96 px flat-shaded primitives. A matcher trained on it (v3) reached association F1 0.97 on
validation but did not transfer to real trees, where it tracked v2.
<!-- configs/sparsecount/manifest.csv; results/match_v3_sparsecount/val_summary.csv; results/match_v3_real/v3_vs_v2_v4_by_k.csv -->

## 11. What would you do with more time?

The oracle check (Q4) settled the first question: with perfect boxes v4 still degrades as photos
are added, so the next month goes to association. In order:

1. A learned pair matcher through `assoc: learned` (the `score_pairs()` seam from Q8, in progress
   for v1.1). It has to pass the oracle protocol first, true-box error that no longer rises from
   10 to 20 photos, before it is scored on real trees. Hand-built fixes on top of v4 have not done
   it: v6 failed its registration (Q1), mask lifting changed nothing (Q6) and singleton pruning
   (v7, Q9) dropped real fruit.
2. Register a detector threshold grid above 0.4 as a new experiment. Q5's LOSO picked 0.4, the top
   of its grid, in every fold.
3. Capture 25+ real scenes in 4 domains, including empty ones, for Gate G-C
   (`docs/CAPTURE_GUIDE.md`). Every real number today comes from 3 trees.
4. Calibrated intervals once there are enough real scenes.

## 12. What did coding agents write, and what did you design?

See the next section; keep the answer specific and short. The repository's own record:
`docs/MASTER_PROMPT.md` is a spec written for agents (lanes, hard rules, gates), lanes ran in
separate git worktrees, and `docs/GATES.md` logs which decisions were left to the owner.

## What I'd say about using coding agents

Fill in the exact split yourself. Nobody but you knows it, and an interviewer will probe it. A
framing that matches what the repository shows:

- **I wrote the spec and the rules; agents wrote much of the code against them.**
  `docs/MASTER_PROMPT.md` defines the scope, the hard rules (no number without a committed source,
  leave-one-scene-out, test splits read once, licence limits) and the gates. Agents implemented
  tasks in separate worktrees (`docs/archive/TASKS_LANE_A.md`, `docs/archive/TASKS_LANE_B.md`).
- **The decisions stayed with me.** What to diagnose after the k = 20 collapse, accepting that G-A
  failed rather than tuning until it passed, pre-registering v5 and then dropping it, and licence
  calls such as never publishing Fuji-SfM images. `docs/GATES.md` lists the owner-only items.
- **Guardrails were built for agents.** Every number needs a committed source (tested by
  `scripts/audit_claims.py` and `tests/test_paper_citations.py`); GPU jobs run detached and
  resumable; nothing is pushed without review.
- **What went wrong.** Be ready with one concrete example of work that needed a correction and
  how it was caught. The repository has one on record: the G2 known-camera comparison, corrected in
  `docs/GATES.md` on 2026-12-12. Say who made the mistake and how it was noticed.
- **What I can do without them.** Pick two pieces you can whiteboard cold: the epipolar gate and
  union-find constraint in `countonce/merge/triangulate.py`, and the K20 ablation design. Expect to
  be asked to.
