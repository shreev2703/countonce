# CountOnce

[![CI](https://github.com/shreev2703/countonce/actions/workflows/ci.yml/badge.svg)](https://github.com/shreev2703/countonce/actions/workflows/ci.yml)

**Count the objects in a scene from a handful of ordinary photos, without counting any object twice.**

Counting apples on a tree, chairs in a hall or cars in a lot from one photo misses everything that
is hidden. Adding photos fixes that, but then every object seen in two photos gets counted twice.
CountOnce detects the named object in every photo, reconstructs the cameras from the photos alone,
and merges detections that are the same physical object in 3D, so each object is counted once. It
keeps the evidence for every merge and every refusal.

**Status: research prototype, not yet accurate on real photos.** Candidate improvements are
pre-registered with a decision rule before any run, and several were rejected by their own rule.
This README reports those results as they came out.

![The 3D workbench on FruitNeRF real apple tree 1: 156 apples counted from 12 photos, hand count 179](docs/assets/tree1_workbench.png)

*The 3D workbench on a real tree (FruitNeRF tree 1, 12 photos): 171 detections merged into 156
apples against a hand count of 179. On the same photos the per-photo Sum gives 178, which is
closer. Photos: Meyer, Gilson, Schmid, Stamminger, FruitNeRF, CC BY 4.0.*
<!-- web/public/demo/fruitnerf-tree-01/comparison.json, web/public/demo/fruitnerf-tree-01/result.json -->

## Headline results

Nine FruitNeRF scenes (6 synthetic trees, 3 real trees), 3 to 20 photos per scene, four view
samples per cell. Metric: mean absolute percentage error of the count (MAPE, lower is better).
Hyperparameters are tuned leave-one-scene-out (LOSO). Baselines reduce the same detections.

**Final stack** (Q5: CountGD++ detector with a LOSO threshold, VGGT cameras, v4 triangulated
association). Pre-registered in commit `797ac24` before any run.

| Method (9-scene MAPE) | k=3 | k=5 | k=10 | k=20 |
|---|---|---|---|---|
| CountOnce v4 + CountGD++ (LOSO threshold) | 57.4% | **47.2%** | **45.7%** | 94.5% |
| Sum of per-photo counts | **47.5%** | 52.3% | 102.2% | 281.2% |
| Max per-photo count | 73.9% | 73.0% | 70.3% | **66.8%** |
| Tracking (ByteTrack on the same detections) | 53.1% | 50.5% | 69.0% | 149.6% |
<!-- results/pivot_a_q5/finding.json (by_k.*.mape: co_v4_vggt, sum, max, tracking), results/pivot_a_q5/before_after.csv -->

The LOSO threshold came out at 0.4 for all nine scenes, the top of the registered grid
{0.1, 0.2, 0.3, 0.4}. v6 on the same detections (reported, not adoptable): 57.3 / 46.5 / 43.7 /
64.8%.

| Decision | Outcome |
|---|---|
| Gate G-A part 1 ("the engine works": k=20 no worse than k=10, and beats Sum and Max) | **Not met.** k=20 (94.5%) is above k=10 (45.7%). v4 does not beat Sum at k=5 (2 of 9 scenes, CI [-17.2, +34.4] points) or Max at k=20 (5 of 9, CI [-91.8, +29.0]). |
| SAM 3 video tracking baseline (Q7) | **Baseline row only.** Unique SAM 3 video tracks: 79.5 / 71.4 / 50.7 / 69.6% (k=20 on 7 of 9 scenes; 2 ran out of GPU memory). v4 beats it at k=3 (+21.9 [+11.2, +35.3] points) and k=5 (+23.9 [+15.2, +32.7]); the CIs include 0 at k=10 and k=20. |
| v7 singleton pruning (Q9) | **Not adopted.** 58.7 / 49.1 / 47.5 / 79.8%. Better than v4 only at k=20 (+14.7 [+2.9, +26.2] points), worse at k=3, 5 and 10, and 95.1% of the detections it prunes at k=20 on synthetic trees lie on a real fruit. |
<!-- results/pivot_a_q5/finding.json (gate_ga_part1); results/sam3_video/finding.json (by_k, status_counts); results/pivot_a_v7/finding.json (by_k, false_drops, adoption); docs/GATES.md "Q5", "Q7", "Q9" -->

**Committed reference** (Pivot A v4, GroundingDINO detector, same nine scenes and protocol):

| Method (9-scene MAPE) | k=3 | k=5 | k=10 | k=20 |
|---|---|---|---|---|
| CountOnce v4 (triangulated) | 65.1% | 57.6% | **47.5%** | 72.9% |
| CountOnce v2 (depth-lifted) | 56.3% | 54.4% | 62.1% | 174.3% |
| Sum of per-photo counts | **54.8%** | **53.5%** | 67.6% | 192.7% |
| Max per-photo count | 77.1% | 78.5% | 74.8% | **72.4%** |
<!-- results/pivot_a_v4/per_tree.csv (mean over the nine scenes of mape_*), results/pivot_a_v4/before_after.csv -->

v4 removed v2's collapse at 20 photos (174.3% to 72.9%), but it is still worse at 20 photos than at
10 and does not beat Sum at 3 or 5 photos, so Gate G-A is **not met**. The sample is small (9
scenes), so these numbers are descriptive. Full tables, CIs and caveats are in
[docs/REPORT.md](docs/REPORT.md), and every gate decision is in [docs/GATES.md](docs/GATES.md).

## How it works

```mermaid
flowchart LR
    P["Photos<br/>(3 to 20, any phone)"] --> I["Ingest<br/>sanitize, near-duplicate filter"]
    I --> D["Detect<br/>text prompt: GroundingDINO (default)<br/>or CountGD++ (Q3 winner)"]
    I --> R["Reconstruct<br/>VGGT: cameras + depth"]
    D --> A
    R --> A
    subgraph A["Associate (v4)"]
        direction TB
        A1["Per photo pair: epipolar gate<br/>+ DINOv2 + third-view support<br/>-> Hungarian"] --> A2["Union-find into tracks<br/>never 2 boxes from 1 photo"]
        A2 --> A3["DLT triangulation +<br/>reprojection check"]
    end
    A --> C["Count + evidence<br/>result.json: merges, refusals,<br/>per-object uncertainty"]
    C --> W["3D workbench (Next.js)<br/>REST API, MCP tool"]
    L["assoc: learned<br/>score_pairs() (Q8 stub)"] -.->|"replaces only the pair cost"| A1
```

1. **Detect** the named object in every photo from a text prompt.
2. **Reconstruct** cameras and per-pixel depth from the photos alone with VGGT (feed-forward, no
   COLMAP needed).
3. **Associate.** For each pair of photos, match boxes whose centres agree with the epipolar
   geometry, weighted by DINOv2 appearance and support from a third view, with one Hungarian solve
   per pair. Matches are joined into tracks with union-find, which refuses any union that would put
   two boxes from one photo in one object or that does not triangulate.
4. **Count** the 3D objects. Boxes seen in only one photo fall back to depth lifting and are
   flagged. Every threshold is relative to object size, so the count does not change with scene
   scale, and the output does not depend on photo or detection order.

The CLI default and the demo scenes still use v2, which lifts each box with VGGT depth. v4 has not
replaced it because Gate G-A is not met. Longer walk-through: [docs/EXPLAINER.md](docs/EXPLAINER.md).

## Key engineering trade-offs

Each Qn is one item in the study queue. Each has a pre-registration commit before any run and a
scored entry in [docs/GATES.md](docs/GATES.md).

- **Triangulation over depth.** On the synthetic apple tree at 20 photos, giving v2 the true
  cameras barely moves its count (1430 to 1404, for 283 fruit). Better depth raises the share of
  true matches inside the merge gate from 19% to 89%. The cameras were good and the depth was bad,
  so v4 decides matches with two-view geometry and uses depth only as a flagged fallback.
  ([docs/K20_DIAGNOSIS.md](docs/K20_DIAGNOSIS.md))
  <!-- results/k20_diagnosis/summary.csv: a_vggt, b_truepose, c_proxydepth at k=20 -->
- **Q3: CountGD++ won the detector bake-off, with a caveat.** It was compared with GroundingDINO
  and SAM 3 on identical cached frames. CountGD++ won all three registered criteria: SparseCount-Synth
  F1 0.554 vs 0.324 (+0.210 [0.165, 0.257]), and real-tree v4 MAPE 139.8% vs 273.6% at the shared
  threshold. SAM 3 failed (F1 0.103) at 8x the cost (12.2 s with masks vs 1.5 s per 24 MP photo). The registered
  threshold (0.1) over-counts after merging, so Q5 tuned the threshold with LOSO instead of
  shipping 0.1 (it came out at 0.4 in every fold).
  <!-- results/detector_comparison/finding.json; docs/GATES.md "Q3 detector comparison" -->
- **Q4: true boxes cut 81% of the error, and merging still degrades with more photos.** Given
  ground-truth boxes, v4's error at 5 photos on SparseCount-Synth val drops from 162.7% to 30.9%,
  so the detector is the larger error source today. But with perfect boxes v4's error still
  *rises* with more photos (22.1%, 30.9%, 69.0%, 99.9% at 3, 5, 10, 20 photos) and loses to Max
  on the same boxes at every k from 5 up. More photos give more chances to split one object into
  two tracks, so the 20-photo problem is association, not detection.
  <!-- results/oracle/finding.json (v4.synth_mape, v4.O3_numbers); docs/GATES.md "Q4 oracle check" -->

  ![Q4 oracle check: v4 error with true boxes rises with the number of photos while Max stays flat](results/oracle/oracle_error_vs_k.png)
- **Q1 and Q6: rejected by their own rules.** v6 (closed-loop association) helps with true boxes
  but failed its registration on real detections: apple error goes from 21.6% at 10 photos to
  94.3% at 20, and the nine-scene error at 20 photos is 60.5% against a bound of 50.0%. It also
  costs 4.3x the runtime (540 s vs 125.5 s per tree). Q6 lifted SAM 3 mask centroids
  instead of box centres and came out slightly worse (107.7% vs 107.2% at 10 photos, 247.4% vs
  246.2% at 20). The median centroid sits 6% of a box from the centre, well inside v4's gates.
  Neither ships.
  <!-- results/pivot_a_v6_full/finding.json; results/mask_lift/finding.json; docs/GATES.md "Q1", "Q6" -->
- **Q8: a learned matcher enters through one narrow seam.** `assoc: learned` reuses v4 end to end
  and replaces only the pair cost with `score_pairs()` probabilities. Candidate gating, union-find,
  the one-box-per-photo rule and the triangulation checks stay v4's, so a bad model can lower
  accuracy but cannot break the invariants. The scorer is a documented stub; no model is trained.
  ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md))

## Start here: five-file code tour

| File | What to read it for |
|---|---|
| [countonce/pipeline.py](countonce/pipeline.py#L536) | `run()`: ingest, detect, reconstruct, lift, associate, count, and how a `Config` picks each stage |
| [countonce/merge/triangulate.py](countonce/merge/triangulate.py#L255) | `V4Associator.associate`: epipolar gating, per-pair Hungarian, union-find with cannot-link, DLT triangulation |
| [countonce/detect/countgdpp.py](countonce/detect/countgdpp.py#L111) | `CountGDPPDetector`: the Q3 winner behind the `Detector` protocol (text prompt, negatives, exemplars, tiling) |
| [countonce/merge/learned/score.py](countonce/merge/learned/score.py#L74) | `score_pairs()`: the Q8 contract a learned matcher must meet (batching, shape, purity) |
| [bench/oracle.py](bench/oracle.py) | A pre-registered experiment end to end: frozen protocol ([configs/oracle.yaml](configs/oracle.yaml)), resumable GPU runs, paired bootstrap CIs, decision rule |

## Quickstart (CPU, no model weights)

```bash
git clone https://github.com/shreev2703/countonce && cd countonce
python3 -m venv .venv && source .venv/bin/activate      # Python 3.11+
pip install -e ".[dev]"
countonce run examples/tiny_scene --prompt "red sphere" --detector color_blob --backbone fixture --assoc v4 --config examples/tiny_scene/all_views.yaml --out results/tiny
```

This prints `red sphere: 5` for the bundled synthetic scene (5 red spheres, 5 views). `--assoc v2`
gives the same count. The colour detector and fixture cameras are stand-ins, so this checks the
merging logic, not accuracy. Verified 2026-12-15 in a fresh clone with a fresh Python 3.11 venv.

- **Tests:** `pip install -e ".[dev,test,data]" && pytest -m "not slow and not gpu"`
- **3D workbench:** `cd web && npm ci && npm run dev` (precomputed scenes in `web/public/demo/`)
- **Real models (GPU):** `pip install -e ".[dev,worker]"`. Setup, the CLI, the Python API and
  benchmarks are in [docs/USAGE.md](docs/USAGE.md).

## Limitations

Details are in [docs/USAGE.md](docs/USAGE.md#limitations-in-detail).

- **Static scenes only.** Objects that move between photos break the geometry. The static-scene
  check refuses a job when too many objects look like they moved, but small motions under camera
  noise only produce a warning.
- **Not accurate on real photos yet.** Errors on real trees are large, per-photo baselines
  sometimes win (see the workbench caption above), and Gate G-A is not met.
- **Both detection and merging limit accuracy.** True boxes remove 81% of v4's error at 5 photos,
  but v4 with true boxes still gets worse as photos are added (Q4).
- **Small evaluation set.** Every real-photo number comes from 3 FruitNeRF trees, plus 6 synthetic
  trees and 77 SparseCount-Synth scenes. There are no own captures yet, and the Fuji-SfM numbers
  are pre-fix (appendix below).
- **The sensitivity range is not a confidence interval.** It shows how much the count moves when
  settings change, and its coverage is not calibrated.
- **No hosted demo yet.** Run the workbench locally.
- **Licences.** The default VGGT-1B weights are CC BY-NC 4.0 (non-commercial only). SAM 3 is under
  Meta's SAM License. See [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Where to go next

| Read | For |
|---|---|
| [docs/REPORT.md](docs/REPORT.md) | All results; every number tied to a committed file |
| [docs/GATES.md](docs/GATES.md) | Every gate decision with its evidence, including the ones that failed |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Extension points, including the learned-matcher contract |
| [docs/STATUS.md](docs/STATUS.md) | What has and has not been run, per component |
| [docs/USAGE.md](docs/USAGE.md) | Setup, CLI, API, benchmarks, deployment, credits |
| [docs/MASTER_PROMPT.md](docs/MASTER_PROMPT.md) | The project spec, hard rules (honesty, tuning hygiene, licences) and gates |
| [docs/TALK_OUTLINE.md](docs/TALK_OUTLINE.md), [docs/INTERVIEW_PREP.md](docs/INTERVIEW_PREP.md) | The project in 5 minutes, and the hard questions |

<details>
<summary>Appendix: pre-fix results on real trees (Fuji-SfM, superseded; do not cite)</summary>

Mean absolute count error in apples, with 95% bootstrap CIs over 8 test trees, by number of views
`k`. These rows were measured **before the window-alignment bug was fixed**
([note](docs/RESULTS_FUJI.md)). They are kept only so the gap stays visible. Fuji-SfM images are
not shown (CC BY-NC-SA 4.0).
<!-- web/content/benchmark/benchmark_summary.csv (metric mae, fuji_core_v2) -->

| Method | k=3 | k=5 | k=10 | k=20 |
|---|---|---|---|---|
| CountOnce v1 | 61.6 [21.7, 110.1] | 67.2 [27.2, 114.8] | 52.6 [39.4, 69.9] | 100.0 [66.1, 130.1] |
| CountOnce v2 | 62.8 [22.4, 111.8] | 65.7 [25.1, 113.5] | 40.1 [28.0, 53.0] | 101.8 [68.2, 135.1] |
| Sum of per-photo counts | 61.0 [21.1, 108.9] | 68.2 [28.1, 115.6] | 68.2 [51.9, 88.9] | 157.4 [120.2, 203.1] |
| Max per-photo count | 66.2 [23.7, 118.8] | 60.1 [17.7, 110.4] | 31.1 [14.1, 50.2] | 153.8 [109.8, 187.3] |
| Median per-photo count | 72.6 [26.8, 127.4] | 57.9 [14.4, 111.5] | 43.8 [21.4, 67.3] | 185.0 [139.1, 219.5] |

</details>

## Cite

```bibtex
@software{babusreegeetha_countonce,
  author  = {Babu Sreegeetha, Shreevatson},
  title   = {CountOnce: counting objects in 3D from a few photos, without counting any object twice},
  version = {0.1.0},
  url     = {https://github.com/shreev2703/countonce},
  license = {GPL-3.0-only}
}
```

Or use [CITATION.cff](CITATION.cff).

## License

Copyright (C) 2026 Shreevatson Babu Sreegeetha. The CountOnce code is licensed under the GNU General
Public License, version 3 only (GPL-3.0-only); see [LICENSE](LICENSE). Model weights and datasets
keep their own licences (see [docs/MODEL_CARD.md](docs/MODEL_CARD.md) and
[docs/DATASETS.md](docs/DATASETS.md)).
