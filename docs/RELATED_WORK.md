# Related work, organised around the §2.4 hypothesis

Last updated 2026-11-26 (task: remaining related work). Builds on the 2026-11-25 rewrite (task M10).

## 0. How to read this file

| Tag | Meaning |
|---|---|
| **[full]** | Full paper text read, not just the abstract (FruitNeRF, FruitNeRF++, Liu et al., CountVid, DG-Net, OneScene-Bench, and §3 works). Each §3 entry has a **Coverage** line naming any part that was not read verbatim; a statement about such a part is marked as unverified |
| **[abs]** | Only the arXiv abstract was read. Only what the abstract says is repeated; nothing is said about what the work lacks |
| **[grep]** | Abstract plus targeted text searches of the PDF for the specific points stated |
| **[repo]** | Read from the public repository or its GitHub metadata on 2026-11-25 |

Statements of the form "X is not used" appear only for **[full]** papers and describe the paper version listed
in Sources, not later code. Numbers are copied from the papers and were **not reproduced** here. None of the
comparator systems has been run by CountOnce.

## 1. The research question and hypothesis (R0 rewrite, 2026-12-09)

> **When does multi-view counting beat single-view counting, and why?**

"Single-view" means counting each photo on its own (the per-image Sum, Max and Median baselines).
"Multi-view" means reconstructing camera geometry and counting each physical object once across photos.
The question is regime-dependent: multi-view counting should help only where one image cannot see the whole
scene and views overlap, and should not help (or should hurt) where a single view already covers the scene or
where estimated geometry is too noisy to merge detections correctly. CountOnce is a vehicle for measuring
that boundary, not a claim that multi-view always wins.

**Variables that define the regimes** (each is swept, not assumed): number of views k; overlap between views;
object count and density; occlusion; detector quality; pose-estimation error (VGGT vs COLMAP vs oracle poses).

**Testable form (A2):** *On the eight Fuji-SfM test trees at k = 10 photos, with settings frozen on the
training trees, CountOnce's best geometry-aware association (v2, sync or v3) has a lower count MAE than each of
the per-image Sum and Max baselines and than v1, with the 95% tree-level paired bootstrap CI of the MAE
difference excluding 0.* It is falsified if any of those CIs includes 0 or favours the comparator; the pre-R1
run already falsifies the Max comparison (`results/benchmark_summary.csv`, k=10: Max 31.1 < v2 40.1), pending
the R1/R5 rerun. A negative answer at k=10 is still an answer to the research question: it locates where
multi-view does not pay.

This is a hypothesis, not a result, and no novelty claim is made until it has been tested.

### 1.0 Related work, in priority order

| Priority | Family | Works | Why it matters here |
|---|---|---|---|
| **Primary** | Multi-view fruit counting through 3D reconstruction | FruitNeRF, FruitNeRF++ (§2.0) | Closest in problem and setting: count fruit in orchards from posed multi-view images by reconstructing in 3D. The multi-view-vs-single-view comparison is their implicit premise |
| **Second** | Tracking-based counting in video | CountVid, DG-Net / DG-Track (§2.1, §2.2) | The alternative way to count unique objects across frames: associate in image space (plus depth) instead of in 3D |
| Supporting | Geometric matching and cross-view merging | v1, C-DOG, ROM, open-vocabulary multi-view detectors (§3) | Simpler or neighbouring association mechanisms |

| Half | Comparators | Status |
|---|---|---|
| **H-a:** multi-view geometry vs FruitNeRF-style 3D reconstruction counting | FruitNeRF, FruitNeRF++ | **Untested.** Neither has been run |
| **H-b:** multi-view vs single-view, and geometry-aware vs simpler geometric matching | Sum / Max / Median per image; v1 3D clustering; C-DOG-style epipolar grouping | **Partly measured, mixed** (§1.1). C-DOG has not been run |
| **H-c:** multi-view geometry vs video tracking | CountVid (SAM 2.1 tracking), DG-Track | **Untested.** Neither has been run |

For H-b we read "geometry-aware association" as v2, synchronization and v3, and "simpler" as v1 and C-DOG
(see DEVIATIONS).

### 1.1 Evidence so far, from this repository

- **Fuji-SfM (real detector, VGGT geometry):** gate G3 is recommended *not met (mixed)*. v2 beats v1 on count
  MAE only at k=10, and the per-image Max baseline has the lowest MAE at k=10. With oracle detections the
  remaining error is mostly duplicates left by association under estimated geometry. See
  `RESULTS_FUJI_ANALYSIS.md`.
- **Synthetic component test:** v3 is ahead of v1 and v2 (`RESULTS_V3_SYNTH.md`). This is synthetic only, and
  the tuned-baseline re-run (task M5) is not complete, so it does not support H-b on real data.
- **Against video tracking:** no evidence either way.

## 2. The closest works (FruitNeRF, FruitNeRF++, Liu et al., CountVid, DG-Net, OneScene-Bench read in full)

Page numbers below are PDF page numbers of the arXiv versions listed (p. 1 = title page), read 2026-12-11.
Numbers are copied from the papers and were not reproduced here; none of these systems has been run by CountOnce.

### 2.0 FruitNeRF and FruitNeRF++ (primary related work) **[full]**
- Meyer, Gilson, Schmid and Stamminger, *FruitNeRF: A Unified Neural Radiance Field based Fruit Counting
  Framework*, arXiv 2408.06190v2 (26 Sep 2024), 8 pp. The PDF does not state a venue; IROS 2024 per the
  official code repository.
- Meyer, Ardelean, Weyrich and Stamminger, *FruitNeRF++: A Generalized Multi-Fruit Counting Method Utilizing
  Contrastive Learning and Neural Radiance Fields*, arXiv 2505.19863v1 (26 May 2025), 8 pp. No venue stated;
  the code is to be released "upon acceptance" (p. 1).

**Coverage.** Both PDFs read to the end including limitations and conclusion (references skimmed only).
Nothing in either paper compares against a sparse-view or feed-forward-geometry counter.

**FruitNeRF, what it does.**
- Input is "an unordered set of posed images captured by a monocular camera" (p. 1). Poses come from SfM (COLMAP; p. 2, p. 5).
- Fruit masks per image: Grounded-SAM (Grounding DINO + SAM) with no fine-tuning, or a U-Net trained on apples (p. 3).
- A Nerfacto-based semantic NeRF with a separate Fruit Field is trained on RGB plus masks (p. 3, p. 5).
  The field is sampled to a fruit-only point cloud, which is **manually cropped** to the tree (p. 3-4).
- Counting is cascaded clustering: DBSCAN into single/multi/tiny clusters, then agglomerative clustering with a
  fruit template matched by Hausdorff distance for multi-fruit clusters, with N up to 6 for apples (p. 4).
- The claimed advantage over tracking and optical flow is that counting is lifted into 3D, which prevents
  double counting (abstract, p. 1).

**FruitNeRF, what they report.**
- Synthetic: 6 Blender fruit trees, 300 images each (p. 5). Mean F1 0.95 with ground-truth masks and about 0.88
  with SAM masks (p. 6, p. 8). Weak cases are plum and mango, with SAM recall 0.403 and 0.694 (Table I, p. 6).
- Real: 3 Resista apple trees, about 350 images per tree from 3 m, manual on-site ground truth (p. 5). Detection
  rate about 89% on trees 1-2 and about 82% on tree 3, which they attribute to occlusion (p. 7).
- Fuji-SfM (11 trees, 582 images): F1 0.79 (SAM) and 0.78 (U-Net) with FruitNeRF-Big, against 0.88 for the
  original Fuji-SfM paper (p. 7).
- **Few views (the closest point to CountOnce's regime).** With ground-truth masks on the synthetic apple tree
  (283 apples), "FruitNeRF struggles to learn a meaningful representation with a sparse number of images,
  particularly when fewer than 20 images are used", with count peaks at 20-30 images (Fig. 7, p. 6). They found
  60 images necessary at 128 px, 50 at 256 px and 30-40 at 512 and 1024 px (p. 7).
- Cost: about 12 min for FruitNeRF and about 2 h 30 min for FruitNeRF-Big on an RTX A5000 24 GB (p. 5).
- Stated limitations: training time and GPU memory, "not yet suitable for real-time applications or edge
  computing"; cascaded-clustering hyperparameters need per-fruit tuning; the second stage is tied to a nominal
  fruit size (p. 7).

**FruitNeRF++, what it changes.**
- Adds a neural instance field trained with an InfoNCE-style contrastive loss on 2D instance masks from
  Grounded-SAM and Detic (pp. 3-5). Counting becomes k-Means partitioning plus HDBSCAN on a combined
  cosine (embedding) and Euclidean (position) distance, with no fruit templates (p. 5-6). Training is cascaded:
  density and RGB, then semantic, then instance with the others frozen (p. 5).
- Data: the FruitNeRF synthetic trees (300 images each) with added instance masks, and Fuji-SfM (582 images, 12
  trees as stated in the paper, whereas FruitNeRF says 11) (p. 3).
- Reported: with ground-truth masks mean F1 0.925, with Grounded-SAM masks 0.832, with Detic masks 0.776
  (p. 6). On Fuji with Grounded-SAM masks F1 0.765, against 0.881 for Gené-Mola et al., which they attribute to
  noisy poses and manual registration of the two tree sides (p. 7). Mango recall with GT masks is 0.557,
  below the 0.788 FruitNeRF reports (Table II, p. 6).
- Stated limitations: about 8 h training on the Fuji scene (A5000), results "heavily depend on a good coverage of
  the tree", inaccurate poses contaminate neighbouring embeddings, one fruit split by a leaf becomes two
  instances, and clustered fruit (bananas, berries, dates) is future work (p. 7).
- Their future-work note mentions using time-series images and SLAM to reduce computation (p. 7).

**What this means for CountOnce (our reading, not a claim made by the papers).**
- Both are per-scene optimisation methods that count from a 3D point cloud, so they are the reconstruction-based
  comparator for H-a. The papers do not evaluate fewer than 5 views (FruitNeRF's sweep starts at 5, p. 6).
  The only sparse-view statement is FruitNeRF's finding that counts are unreliable below about 20 images on one
  synthetic tree. That is a single tree with ground-truth masks, so it is not a general bound.
- CountOnce uses feed-forward geometry (VGGT) and detection-level association over few photos with no per-scene
  training. Whether it counts better, or only faster, than FruitNeRF-style counting at small k is **untested here**.
- The FruitNeRF scenes CountOnce uses (Pivot A) come from their release (Zenodo 10869455; see `DATASETS.md`
  for the licence check). Their published counts used 300-350 images per tree, so our k <= 20 sweeps are a
  different regime from theirs and are not a reproduction of their numbers.

### 2.0b Liu et al., tracking-based fruit counting **[full]**
Liu, Chen, Aditya, Sivakumar, Dcunha, Qu, Taylor, Das and Kumar, *Robust Fruit Counting: Combining Deep
Learning, Tracking, and Structure from Motion*, arXiv 1804.00307v2 (2 Aug 2018), 8 pp. (Cited by both
FruitNeRF papers as a tracking baseline.) **Coverage:** whole text read to the end; references skimmed.
- Task: count visible fruit in a monocular image sequence (p. 2, §III).
- Pipeline: FCN fruit segmentation (VGG-based, 2 classes; p. 3); frame-to-frame tracking by the Hungarian
  algorithm on a cost from a Kalman-filter-corrected KLT optical-flow prediction, plus box size and overlap
  (pp. 3-5); only tracks older than one third of the overlapping frames are counted, when the track is lost (p. 5).
- 3D correction: SfM (COLMAP, SIFT features near fruit) gives fruit 3D locations and relative sizes. Tracks that
  are close in 3D are merged as double counts, size outliers outside 0.5-4 times the mean relative size are
  dropped, and fruit beyond 1.5 times the mean depth (other rows) are rejected (pp. 5-7).
- Data: oranges by day (10 Hz, hand-carried) and apples at night with flash (6 Hz, vehicle at about 1 m/s)
  (p. 6). Ground truth is a human visual count (p. 6).
- Results (Fig. 7, p. 6): oranges 4049 counted before correction and 3449 after, against 3456 (error mean
  17.2% to -0.2%); apples 8622 before and 8215 after, against 7949 (error mean 8.5% to 3.3%).
  The authors state the correction matters most for oranges, where occlusion and depth variation are larger (p. 7).
- Why it matters here: it is a tracking-then-3D-merge design on dense, ordered video. Plain tracking over-counts
  by 17% on the less controlled orange set, and the paper's fix is a geometric merge in 3D, which is the same
  idea CountOnce applies to unordered sparse photos (our reading). The pipeline relies on consecutive frames
  (the track-age rule), so it is not defined for a handful of wide-baseline photos (our inference, untested).

### 2.1 CountVid **[full]**
Amini-Naieni and Zisserman, *Open-World Object Counting in Videos*, AAAI 2026, pp. 2300–2308,
doi:10.1609/aaai.v40i4.37214, arXiv 2506.15368v2.

**Task and input.** A video plus text and/or exemplar boxes; output is per-frame counts and the number of unique
instances in the video.

**Method.** Frames are subsampled (3 fps; 6-7 fps for the crystal videos). (1) CountGD-Box, their extension of
CountGD that also outputs boxes, detects on each frame and SAM 2.1 turns boxes into masks. (2) A temporal filter
tracks each detection forwards and backwards over a window (w=3) and drops detections that do not persist.
(3) SAM 2.1 propagates masks through the video; per-frame masks that overlap no existing masklet start a new
object. The count is the number of masklets. The authors state the framework is agnostic to the choice of counter
and tracker, and also report GeCo, SAM 2 and ByteTrack variants.

**Association signal.** Mask propagation and mask overlap (IoU > 0.5) in image space. The method as described
uses no camera poses, depth or 3D reconstruction.

**Data.** VideoCount: 370 videos (TAO-Count, MOT20-Count, Science-Count) with 1-1203 objects per video.

**Points that affect our comparison.**
- Frame rate is not monotonic. In their Table 9 (text only), Penguins MAE is 0.7 at 1 fps against 4.0 at 3 and
  6 fps, while Crystals is slightly worse at 1 fps than at 3 fps. So **it cannot be assumed that CountVid gets
  worse with fewer frames**; the sparse-view sweep has to measure it. This is a small study (3 penguin and
  7 crystal videos) on continuous footage, not on sparse wide-baseline photos.
- The authors name false negatives from the counter and tracker re-identification as error sources, with more of
  both under heavy occlusion and similar-looking instances. SAM 2 treats objects independently, so masks can
  overlap.
- Their temporal filter needs an object to persist across consecutive frames. With very few views it may remove
  true objects (our inference, not tested in the paper). Run CountVid both with and without it.
- On FSCD-147 (their Table 3, text prompt) Grounding DINO's counting MAE is far higher than CountGD-Box's
  (54.16 vs 15.01). CountOnce's current default detector is Grounding DINO, so an end-to-end comparison mixes
  detector quality with association quality.
- Reported cost: 17 GB of GPU memory per stage on a 24 GB RTX 3090 for a 30 s video of 39 penguins. Our laptop
  GPU has less, so batch sizes must be reduced; whether it fits has **not been measured**: CountVid has not been run here.
- Code is MIT **[repo]**.

### 2.2 DG-Net (DG-Det + DG-Track) **[full]**
Xu et al., *Depth-Guided Video Object Counting in Crowded Scenes*, ACM Multimedia 2026, arXiv 2608.06236v1.
The paper names the detector DG-Det and the tracking stage DG-Track; the repository is `streamer-AP/DG-Net`
and its README calls the framework Depth-VIC.

**Task and input.** A synchronized RGB-D video, a text query, a visual exemplar and a video-level region of
interest (ROI); output is the number of individuals inside the ROI.

**Method.** DG-Det is initialised from CountGD-Box with the backbone frozen, and adds a depth encoder, multi-scale
RGB-D cross-attention with a depth-affinity bias, and an occlusion head. DG-Track matches tracks to detections by
Hungarian assignment on a cost made of 2D box-centre distance, appearance cosine distance, centre-depth
difference and an IoU gate (their Eq. 8), then keeps tracks by an occlusion-adaptive temporal vote.

**Association signal.** Per-detection depth is part of the cost, together with image-plane position and
appearance. The cost as written has no camera pose or world-coordinate term.

**Sensor depth is not the only mode.** Rows marked † in their Table 2 use *estimated* depth. Test MAE, text +
exemplar, as reported: CountVid 20.98, DG-Net with estimated depth 13.63, DG-Net with sensor depth (RealSense
D455) 7.97. Text only: 23.69, 13.75, 12.68. Their robustness study shows added depth noise raising error, and
their failure analysis says both sensor and predicted depth break down on glass and reflective scenes. On
FSCD-147 with Depth Anything V2 pseudo-depth they report no substantial gain.

**Data.** RGBD-VideoCount: 195 clips, 6 categories, 2,032 annotated frames, 77,638 boxes (CC BY 4.0 per the
Hugging Face card, see DATASETS). DG-Det is trained on this dataset **[repo]**; the paper does not say that the
RGB baselines were fine-tuned on it, so part of the gap to CountVid may be training data.

**Consequences for us.**
- "CountOnce needs no depth sensor" does **not** by itself separate it from DG-Net. The same-input comparison is
  CountOnce (RGB) against DG-Net with estimated depth; DG-Net with sensor depth is an upper reference with an
  extra sensor.
- Their ROI is an input. CountOnce must apply the same ROI, or the comparison is not like for like.
- Code and checkpoints are released, MIT **[repo]**.

### 2.3 OneScene-Bench **[full]**
Suhas et al., *OneScene-Bench: Do Vision-Language Models Integrate Evidence Across Views?*, accepted at a
NeurIPS 2026 **workshop** (arXiv comment: LM4RWD; PDF header: VLM4RWD), arXiv 2610.38926v1.

**What it is.** A benchmark for vision-language models, built from DL3DV-10K scenes and manually verified:
1,300 two-view questions, of which 700 are unique-object counting (200 complete overlap, 300 subset overlap,
200 complementary views), 300 cross-view consistency and 300 spatial reasoning. A multi-view extension (2-6
views) covers only the complete-overlap counting questions.

**Reported results.** 12 VLMs. Counting accuracy is 45.5-81.5% on complete overlap, 26.7-76.7% on subset overlap
and 4.5-50.0% on complementary views. Joint predictions agree more often with the maximum of the per-view counts
than with their sum. Free-form answers are scored by a GPT-4o judge.

**What it does and does not tell us.**
- It evaluates VLMs. It runs no video tracker or geometric associator, so it is **not evidence for H-a or H-b**.
- In complete and subset overlap, the per-view Max already gives the answer. Only the **complementary-view**
  split tests association, so report the three splits separately and always show our Max baseline beside them.
- Core questions have two views, so it says nothing about how error changes with view count under partial overlap.
- Our integer outputs would be scored by exact match; their scores come from an LLM judge. State this when the
  numbers are put side by side.

**Availability [repo].** `swathisuhas/OneScene-Bench` has parquet files with `image1`, `image2`, `object_name`,
`answer`. In the three files inspected (complete, complementary, consistency; first row), the image fields held a
relative path and no bytes, and the repository file tree has no image files. GitHub reports no licence; the README
defers to the DL3DV-10K terms. Until the images are obtained, this evaluation cannot run.

## 2b. 2025-2026 components wired or positioned against (checked 2026-12-12) **[abstract + code/model card]**

Coverage: abstracts, repository READMEs and Hugging Face model cards only; none of these papers was read in full,
so any statement below beyond the API, licence and headline task is unverified. None has been run here; the
planned runs are pre-registered in `docs/ABLATIONS_V6.md`.

| work | what it is | role in CountOnce | licence (as stated by the authors) |
|---|---|---|---|
| **FruitNeRF++**, arXiv 2505.19863 (§2.0) | per-scene NeRF + contrastive instance field, hundreds of images | primary related work; H-a comparator, untested | see §2.0 |
| **MapAnything**, arXiv 2509.13414 | feed-forward metric multi-view reconstruction: cam2world poses, intrinsics, metric depth and a metric scaling factor | backbone `mapanything` (`countonce/recon/mapanything.py`), CPU-tested with a fake model | code Apache-2.0; `facebook/map-anything-apache` Apache-2.0; `facebook/map-anything` CC-BY-NC-4.0 (not used) |
| **CountGD++**, CVPR 2026, arXiv 2512.23351 | open-world counting with positive and negative text and visual exemplars; returns boxes and scores | detector `countgdpp` (`countonce/detect/countgdpp.py`), CPU-tested with a fake `count` | `nikigoli/CountGDPlusPlus` MIT, not gated |
| **VGGT-Omega (VGGT-Ω)**, CVPR 2026 (oral), arXiv 2605.15195 | successor to VGGT | candidate backbone; not wired. Caution: the VGGT-Ω authors reported (Aug 2026) possible benchmark contamination in an ancestor checkpoint of the released 1B model, so treat its paper results with care (source link not yet recorded in this repo, `TODO: verify`). | NOASSERTION on GitHub; unverified, do not ship |

Why these four. On the 70 SparseCount-Synth test scenes even true cameras and depth leave v4 at 125.6%, above Max
(97.3%) and Median (79.5%) (`bench/sparsecount/submissions/synth_only_pooled.csv`), so the detector bounds accuracy
there, which is CountGD++'s job. The k = 20 diagnosis says feed-forward pose error defeats
fixed gates on real trees, which MapAnything (metric scale) and v6 (closed-loop pose refinement) address from two
sides. FruitNeRF++ remains the dense-capture reference the sparse-view claim is made against.

## 3. Open-vocabulary and multi-view 3D detection, and the matcher and grouping precedents **[full]**

These are the works a reviewer is most likely to raise: their output boxes can be counted, and some of them
merge boxes across views. Section, table and equation numbers refer to the arXiv HTML version (v1 unless
stated). Numbers are copied, not reproduced. None of these works reports a unique-object counting metric
(every one evaluates boxes by mAP/AP/AR, or matches and groups by F1), so none is evidence for or against H-a
or H-b.

Summary of inputs and outputs:

| Work | Poses needed? | Depth needed? | Ordered video? | Output | Per-instance identity / count | Data |
|---|---|---|---|---|---|---|
| See and Detect | Yes, posed RGB at inference (§4.2) | Training only, for pseudo-boxes (§3.2) | No (graph over unordered boxes) | Class-agnostic 3D boxes + open-vocab labels | No identities; no count metric | ScanNet, ARKitScenes |
| SMOV3D | Yes (§3, §5) | Predicted by MoGe (§3.1) | No ("collection" of views) | 3D boxes per prompt | No identities; no count metric | ScanNet, Replica, OpenSUN3D |
| OpenM3D | Yes at inference (§4); RGB-D + mesh at training | Training only | Chronological frame selection in preprocessing (App. B.1) | Axis-aligned 3D boxes + labels | No identities; no count metric | ScanNet200, ARKitScenes |
| VGGT-Det | **No** (Abstract, §3.1) | No | Not stated | 256 query boxes + class (Eq. 5, §4.1) | No identities; no count metric | ScanNet, ARKitScenes |
| ROM | No (§III) | No | Pairs of images | Pairwise object matches with dustbin (§III-B) | Pairwise only; no count | Hypersim (synthetic) |
| C-DOG | Yes, calibrated K, R, T (§IV-A) | No | No (all view pairs, Alg. 1) | Groups of 2D points = one 3D point each (§IV-A) | Groups, count implicit in group number; no count metric | Synthetic only (§IV-G, §V-A) |

### 3.1 See and Detect **[full]**
Xu et al., *See and Detect: Image-Driven Open-Vocabulary Multi-View 3D Object Detection*, arXiv 2611.17897v1
(13 Nov 2026); no venue stated in the text. **Coverage:** HTML read to the end including references; no
limitations section appears.

- **Input.** Inference uses "only the feed-forward multi-view 3D detector with RGB images and camera
  parameters" (§4.2). Pseudo-boxes for training come from Cubify Anything run per view on RGB plus a depth map
  (§3.2), with SAM and Qwen3-VL used offline (§4.2). The text does not say whether the depth is ground truth or
  estimated.
- **Output.** Class-agnostic 3D boxes labelled by cosine similarity to CLIP text embeddings (§4.2). No instance
  IDs and no counting metric.
- **Cross-view step (§3.2, Eq. 1).** Training-time only: one graph node per single-view 3D box, an edge when 3D
  IoU > θ = 0.4, connected components are candidate objects, components seen in one view are dropped, and the
  rest are fused. Table 4 (ScanNet200) shows dropping singletons raises pseudo-box precision at 0.25 IoU from
  34.1 to 50.5 at some recall cost. This is association by 3D IoU over unordered posed views, the same kind of
  signal as our v1.
- **Data.** ScanNet (1,201 train / 312 test scenes) and ARKitScenes; mAP25/mAP50 (§4.1, Tables 1-3). 100 views at
  test, 40 in training (§4.2).
- **Closest overlap with H-b.** Posed multi-view geometric association with view-count support. It is a
  training-label generator, not a counting method.
- **Not in the paper.** Any counting or duplicate-rate metric; any sparse-view sweep (the only view-related
  ablation is the minimum-view filter, Table 4); any comparison with video tracking or with a simple matcher on
  association quality. Code: none stated.

### 3.2 Sparse Multiview Open-Vocabulary 3D Detection (SMOV3D) **[full]**
Moliner, Larsson and Åström, arXiv 2509.15924v1 (19 Sep 2025); no venue stated. **Coverage:** HTML read verbatim
through the start of §6 (abstract, §1-§5, Tables 1-5); the end of §6 and the references came back only as a
tool-written summary and are not relied on. A direct PDF fetch failed, so this is not a page-checked read.

- **Input.** Posed RGB images with intrinsics (§3) and a text prompt. Depth is predicted by MoGe (§3.1). Up to 32
  random views per ScanNet scene, chosen so each differs by more than 0.5 m or 15° from earlier ones (§4.1).
  The method "relies on accurate camera poses"; noisy poses are "a factor we have not explored" (§5).
- **Output.** "A collection of 3D bounding boxes"; several boxes per prompt for several instances (§3). No IDs.
  Metric is mAP25 only (§4.1).
- **Cross-view step.** Per-view OWLv2 + SAM2 + depth lifting + DBSCAN (§3.1); photometric and CLIP-feature
  consistency refine depth (§3.2, Eqs. 1-8); finally axis-aligned boxes are "greedily merged based on" IoU
  (§3.3). Table 5 ablates only the depth-refinement losses.
- **Sparse views.** Replica with 4, 8 and 16 views (§4.4): 15.6, 26.7 and 50.5 s on an RTX 4090. The text says 4
  views already beat the point-cloud baseline OpenIns3D.
- **Closest overlap.** Training-free open-vocabulary detection from a few posed, unordered photos, then merging
  by 3D IoU. An open-vocabulary detector of this kind could be run on our views to give a box count. We have not
  tried, and no code link appears in the text read.
- **Not in the paper.** Unique-object counting; identity association; an association ablation; video-tracking
  baselines. §5 itself says objects "classified differently across views" can give overlapping detections and
  that fusion logic is future work.

### 3.3 OpenM3D **[full]**
Hsu et al., *OpenM3D: Open Vocabulary Multi-view Indoor 3D Object Detection without Human Annotations*, arXiv
2508.20063v1 (27 Aug 2025). The earlier version of this file said ICCV 2025; the arXiv text read here states no
venue, so that is **unverified**. **Coverage:** HTML read verbatim to about 80k of 90.5k characters; the tail
(about the last 10 %) was a tool summary. The PDF was not fetched.

- **Input.** Training needs posed RGB-D and a ground-truth mesh for segmentation refinement (§3, §5.2, App. B.1);
  frames are chosen by chronological interval and sharpness (App. B.1). Inference needs "only RGB images and
  their corresponding camera poses" (§4, Conclusion), 20 uniformly sampled views per scene (§5.1).
- **Output.** Axis-aligned 3D boxes with labels from a voxel feature volume (App. B.1). No identities and no
  counting metric; evaluation is AP/AR and pseudo-box precision/recall (Tables 1-3, 5, 6).
- **Cross-view step.** None at detection time is described. Cross-view association exists only when building
  pseudo-labels: 2D segments become graph nodes, edges by overlap > θ, K-means over node embeddings (K = 100),
  majority voting (§3, Eqs. 2-3, Alg. 1, §5.2). Table 1 compares pseudo-box precision with SAM3D, a
  multi-view method, on ScanNet200 (32.07 vs 11.62 at IoU 0.25) as **box quality, not counting**.
- **Sparse views.** Not studied; 20 views at test.
- **Closest overlap.** Geometry-aware grouping of segments across views, used for training targets only.
- **Not in the paper.** Test-time deduplication, counting, duplicate-rate evaluation, sparse or unordered view
  studies. Code and licence: not stated.

### 3.4 VGGT-Det **[full]**
Cao et al., *VGGT-Det: Mining VGGT Internal Priors for Sensor-Geometry-Free Multi-View Indoor 3D Object
Detection*, arXiv 2603.00912v1 (1 Mar 2026). The abstract links a `VGGT-Det-CVPR2026` repository, which suggests
CVPR 2026, but the text read states no venue. **Coverage:** HTML verbatim to about 80k of 92k characters; Sec.
6-9 (supplementary and discussion) were a tool summary. Repository and licence not opened.

- **Input.** Multi-view images only: "no sensor-provided geometric inputs (multi-view poses or depth)"
  (Abstract, §3.1). VGGT's own predicted points guide query placement (§3.2, §3.3). 40 frames by default; mAP
  rises to 46.9 at 80 frames and saturates around there (§4.1, §4.2, Table 2b). Whether frames must be ordered
  is not stated.
- **Output.** 256 object queries each with a class and a 7-parameter box (§3.2, Eq. 5, §4.1). No IDs, no count
  metric. mAP@0.25 on ScanNet (46.9, Table 1) and ARKitScenes (28.0, Table 3).
- **How VGGT is used.** The VGGT encoder is frozen (§4.1); per-view tokens are concatenated (Eq. 1) and queries
  cross-attend to them (Eq. 4), with attention-guided query generation (§3.3) and layer-wise aggregation of
  VGGT layers 4, 11, 17 and 23 (§3.4, §4.1). Cross-view merging is implicit joint attention; no explicit
  matching or deduplication step is described.
- **Closest overlap.** The same foundation model (VGGT) and the same no-poses setting as CountOnce, applied to
  closed-set detection with a trained decoder (18 ScanNet and 17 ARKitScenes classes).
- **Not in the paper.** Open vocabulary, counting, identity association, sparse-view sweeps below 20 frames
  (as far as the verbatim text shows), video-tracking baselines.

### 3.5 ROM: Learning-based Relational Object Matching Across Views **[full]**
Elich, Armeni, Oswald, Pollefeys and Stückler, arXiv 2305.02398v1, ICRA 2023 (stated on the arXiv page). Earlier
versions of this file called it "ROM"; the paper's title is above and ROM is the name of its features.
**Coverage:** HTML verbatim through §IV-A, Tables I-V, Eqs. 1-4; §IV-B (limitations), §V and the references were
a tool summary and are not relied on.

- **Input.** Two RGB images plus per-image 2D detections (§III); no poses, depth or intrinsics at test time.
  Ground-truth 3D positions and distances supervise training only (§III-C, Eqs. 3-4).
- **Output.** Pairwise matches with a dustbin for unmatched objects, from Sinkhorn assignment (§III-B, Eq. 1;
  10 iterations, §IV). Strictly pairwise; no global identities across more than two views, no counting.
- **Architecture.** ResNet34 crop features plus box MLP, attentional GNN with 2 self/cross rounds (§III-A,
  §III-B, Table I), a relative-distance term (Eq. 4), optional SuperGlue keypoint fusion with α = 100 (§III-D).
  No epipolar constraint or triangulation in the sections read.
- **Data.** Hypersim, synthetic indoor, 302/43/40 rooms (§IV). Difficulty bins by distance and angle; on "very
  hard" pairs F1 is 0.332 vs SuperGlue's 0.169 (Table II, ground-truth boxes). Metrics are precision, recall,
  F1.
- **Closest overlap.** Learned object-level cross-view association with a dustbin: the architecture family of
  CountOnce-Match, so that architecture is not ours. Its geometry is implicit, through auxiliary losses.
- **Not in the paper.** Sets of more than two views; unique-object counting; explicit multi-view geometry; real
  data. Code: no official repository link found in the sections read (a repository was noted earlier from its
  GitHub page, not rechecked here).

### 3.6 C-DOG **[full]**
Sun, Lin, Chen, Jiang and Hu, *C-DOG: Multi-View Multi-instance Feature Association Using Connected δ-Overlap
Graphs*, arXiv 2507.14095v2 (1 Aug 2025), CC BY 4.0 paper; no venue found. **Coverage:** HTML read verbatim to
§IV-C, then PDF pages 5-10 read directly (§IV-B to §V-C and Table I). The conclusion, Tables II-V and the
baseline implementation details were not read verbatim.

- **Input.** Calibrated cameras, "intrinsic and extrinsic camera poses are known", and 2D point detections with
  no descriptors (§IV-A, Alg. 1). Not every 3D point needs to be seen in every view (§IV-A), although the
  synthetic benchmark does observe each point in all views (§IV-G). No pose-noise study is described in the
  parts read.
- **Algorithm.** Per view pair and point, take the nearest point by epipolar distance, keep it if below
  τ = α√2σ (Eqs. 6, 14-16, Alg. 1); prune edges whose neighbourhood-overlap score θ is at most δ, with
  δ in [0.5, 0.55] found by grid search on the authors' benchmark (Eq. 17, Alg. 2, §IV-D); remove outliers by
  triangulation back-projection error with an IQR filter (Eqs. 18-19, Alg. 3, §IV-E); discard groups after a
  "sudden increase" in sorted error (§IV-F).
- **Output.** Association groups, each one 3D point, at least 2 members, at most one per view (§IV-A). The count
  is the number of groups and is not scored separately; metrics are group and point F1/IoU, 3D error and
  back-projection error (§V-A).
- **Data.** Synthetic only: random 3D points, 1-130 per scene, projected into 10 calibrated views with Gaussian
  pixel noise of 0-5 px; no missing detections or false positives (§IV-G, §V-A). Baselines include greedy,
  CAO, ST-cut, bundle adjustment, CCA, spectral, permutation synchronization and factorized graph matching
  (§V-C).
- **Sparse views.** Table I (σ = 3): G-F1 is 0.836 at 2 views, 0.861 at 3, 0.743 at 4, 0.775 at 5, then 0.855,
  0.875, 0.890, 0.880, 0.881 at 6-10. Not monotonic; the authors attribute the dip to noisier observations
  (§V-B).
- **Closest overlap.** The simpler geometric matching in H-b: epipolar grouping of per-view points with known
  poses. CountOnce lifts detections with estimated poses, so its input is noisier than C-DOG's.
- **Not in the paper.** Real images or real detections, estimated poses, counting as a task, appearance or
  video baselines. Code is linked from the paper header (`Yunghong/C-DOG`); its code licence was not checked
  (an earlier note found none on the repository).

### 3.7 What this changes for H-b
- No work above tests duplicate suppression as a counting error, so no reviewer can point to a paper that has
  already shown, or refuted, the §2.4 hypothesis. The honest statement is narrower: **several works associate
  across views by geometry (See and Detect, SMOV3D, OpenM3D, C-DOG), and one does so without poses (VGGT-Det),
  but each is evaluated by detection or grouping quality, not unique-object count.**
- The nearest *runnable* comparators are C-DOG (needs poses and points; we have both from VGGT, with noise) and,
  if code exists, SMOV3D (posed images plus a text prompt, boxes counted). See and Detect, OpenM3D and
  VGGT-Det need trained detectors on ScanNet-style indoor scenes and are not usable on orchard photos without
  retraining; they are not added to §4.

## 3b. Other related work, peripheral and not read in full

| Work | Evidence | What it states |
|---|---|---|
| MVDG, arXiv 2610.01098 | [abs] | VGGT-based multi-view disambiguation of visually similar surfaces for reconstruction |
| CrossView, arXiv 2608.15539 (no venue listed) | [abs] | Multi-camera video question-answering benchmark for VLMs |
| MultiView-Bench, arXiv 2607.08970 | [abs] | Diagnostic benchmark of multi-view spatial integration in VLMs |
| MixCount, arXiv 2605.18063 | [abs] | Synthetic dataset and benchmark for mixed-object open-vocabulary counting |

These benchmark VLMs or reconstruction rather than associating detections across views, so they are peripheral.

## 4. Experiments that test the hypothesis (none run yet; E0 is the primary one)

Rules for all rows: same images, same prompt, same ROI where there is one; count MAE and signed bias with paired
bootstrap CIs on a frozen test split; settings chosen on validation only; failed runs kept as rows.

| ID | Tests | Comparison | Hypothesis not supported if |
|---|---|---|---|
| E0 | Primary: multi-view vs single-view, and vs FruitNeRF-style 3D counting | Per-image Sum/Max/Median vs CountOnce vs FruitNeRF / FruitNeRF++ (if code runs) on the same orchard images, swept over k, overlap, density and pose source; report the regime where each wins | Single-view Max or Sum matches multi-view in every regime tested, or FruitNeRF-style counting is equal or better at matched view budgets |
| E1 | H-c, association only | Identical detections into CountOnce association vs SAM 2.1 propagation and ByteTrack, over 3-40 views and increasing viewpoint gap | The tracker's error is equal or lower in the sparse regime |
| E2 | H-c, end to end | CountOnce vs CountVid (with and without the temporal filter) on video versions of own captures at matched frame budgets; a VideoCount static-scene subset if one can be identified | Same |
| E3 | H-c, depth-aided tracking | CountOnce (RGB) vs DG-Net with estimated depth on RGBD-VideoCount; DG-Net with sensor depth shown as a reference | Same |
| E4 | H-b | v1 vs v2 vs sync vs v3 vs C-DOG on identical detections and cameras, on Fuji-SfM, own captures and synthetic data with pose noise | No geometry-aware method beats v1 and C-DOG on real data |
| E5 | Cross-view dedup in general | CountOnce on OneScene-Bench counting, by split, beside Max and a frontier VLM on identical images | No gain over Max on complementary views |

No row is added for See and Detect, OpenM3D or VGGT-Det (§3.7). E4 is unchanged: C-DOG stays the geometric
comparator, and an SMOV3D row is added only if its code is found and runs on our views.

For each experiment, also report where the comparator wins. Likely places, not yet measured: dense continuous
video and moving objects (our pipeline assumes a static scene), and clean sensor depth in crowded RGB-D scenes.
E3 and E2 need a static-scene check per video, because RGBD-VideoCount and VideoCount were not built around
that assumption (VideoCount has moving objects by design).

## 5. What can be said today

- Reconstruction-based fruit counting from multi-view images exists (FruitNeRF, FruitNeRF++, read in full, §2.0).
  CountOnce is not the first to count fruit through 3D.
- Counting unique instances across video frames exists (CountVid; DG-Net), including from estimated depth
  (DG-Net †). CountOnce is not the first to de-duplicate counts.
- CountOnce differs in design from CountVid and DG-Net by associating detections through camera geometry
  estimated from a few photos with VGGT. Whether that **counts better** is the untested part.
- The matcher architecture follows ROM (§3.5); use of VGGT for multi-view tasks has precedent (VGGT-Det §3.1/§4.1, MVDG).
- Cross-view merging of boxes by 3D geometry exists in open-vocabulary multi-view detectors (See and Detect §3.2 Eq. 1; SMOV3D §3.3; OpenM3D §3 for training labels). None of them reports a unique-object count or a duplicate rate (§3).
- No "first to" or "only" wording anywhere until E1-E4 have results. The detection papers have now been read (§3), and they do not remove that condition.

## Sources

- FruitNeRF: https://arxiv.org/abs/2408.06190 , FruitNeRF++: https://arxiv.org/abs/2505.19863 , Liu et al.: https://arxiv.org/abs/1804.00307 (PDFs read in full)
- CountVid: https://arxiv.org/abs/2506.15368 , https://github.com/niki-amini-naieni/CountVid
- DG-Net: https://arxiv.org/abs/2608.06236 , https://github.com/streamer-AP/DG-Net , https://huggingface.co/aerospace123/DG-Net , https://huggingface.co/datasets/aerospace123/RGBD-VideoCount
- OneScene-Bench: https://arxiv.org/abs/2610.38926 , https://github.com/swathisuhas/OneScene-Bench
- ROM: https://arxiv.org/abs/2305.02398 , https://arxiv.org/html/2305.02398v1 , https://github.com/EmbodiedVision/rom
- C-DOG: https://arxiv.org/abs/2507.14095 , https://github.com/Yunghong/C-DOG
- VGGT-Det: https://arxiv.org/abs/2603.00912 , https://arxiv.org/html/2603.00912 , https://github.com/yangcaoai/VGGT-Det-CVPR2026
- See and Detect: https://arxiv.org/abs/2611.17897 , OpenM3D: https://arxiv.org/abs/2508.20063 , SMOV3D: https://arxiv.org/abs/2509.15924 (HTML versions read)
- Abstract-only: https://arxiv.org/abs/2610.01098 , https://arxiv.org/abs/2608.15539 , https://arxiv.org/abs/2607.08970 , https://arxiv.org/abs/2605.18063
- See also `MODEL_SURVEY.md`, `DATASETS.md`, `PLAN.md` §2.3-2.4.
