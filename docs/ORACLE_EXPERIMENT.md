# Oracle-detection check for v4 (pre-registered, not run)

**Question.** If CountOnce v4 gets the *true* boxes, does it count well? If it does, the 3D method
works and the detector is the bottleneck. If it does not, association still needs work.

**Status (2026-12-14).** Superseded before any run by the Q4 registration in `docs/REPORT.md`
("Pre-registration: Q4 oracle check, v4 and v6 with true boxes"), which adds v6 and k = 10, 20 on
Synth (20-view re-render). It runs through `bench/oracle.py` and `configs/oracle.yaml`; the
`oracle` detector is `countonce/detect/oracle.py`. The plan below is kept as first written.

**Original status.** Not run. The decision rule is in `docs/REPORT.md` ("Pre-registration: oracle-detection
check") and was written before any run. This file has the config, the code it needs and the exact
commands. Queue it only after `gpuq` has finished. Related: [REPORT](REPORT.md),
[K20_DIAGNOSIS](K20_DIAGNOSIS.md), [GATES](GATES.md).

## Why this experiment, and why now

Two committed results point at the detector, but neither isolates it with VGGT geometry:

- On SparseCount-Synth **validation**, oracle detections remove 21.9 of v4's 33.1 MAE (66%). That
  arm's "estimated geometry" is a fixed perturbation of the true cameras, not VGGT.
  <!-- results/failure_sources_sparsecount.json: attribution (v4) -->
- On the 70 Synth **test** scenes, true cameras and depth only lower v4 from 140.1% to 125.6% MAPE,
  still above Max (97.3%).
  <!-- bench/sparsecount/submissions/synth_only_pooled.csv -->

What is missing is v4 **with VGGT geometry and true boxes**: the configuration a better detector
would produce.

## What can be run where (read first)

| Data | True boxes available? | Use in this check |
|---|---|---|
| SparseCount-Synth | **Yes, exact**: per-view instance masks (`ids`), boxes as in `bench/sparsecount_synth.py::_gt_boxes` | **Primary.** Validation split only (77 scenes, k = 3, 5, 6). The test split was already read once (E4) and is not reused |
| FruitNeRF synthetic **apple** (Pivot A) | **Approximate**: rebuilt fruit centres from true poses and binary masks (`bench/k20_truth.py`), validated against the known count of 283 | **Secondary.** One scene, k = 3, 5, 10, 20, the Pivot A view samples |
| FruitNeRF synthetic pear, plum, lemon, peach, mango | No: the rebuild is not validated (pear recovers 72 of 250 fruit) | Not run |
| FruitNeRF real trees 1-3 | No: hand counts only, no per-fruit boxes | Not run |
<!-- docs/K20_DIAGNOSIS.md "Setup and limits"; docs/GATES.md SC1; docs/SPARSECOUNT_DATASHEET.md -->

So "Pivot A with oracle boxes" covers only the synthetic apple tree. The other eight Pivot A scenes
have no trustworthy per-fruit truth. This is a limit of the data, not of the protocol.

## Prerequisites (engine lane; not in the repo at `e6b593c`)

No `oracle` detector exists: `countonce/config.py` `DetectorName` has `countgd, gdino, groundingdino,
countgdpp, color_blob, owlv2`. Three small pieces are needed before the command below can run. They
belong to the engine lane (`countonce/`, `bench/`, `scripts/`), so they are specified here, not
written.

1. **`countonce/detect/oracle.py`**: `OracleDetector(boxes_file: str, score: float = 1.0)`. It reads
   `{image_sha256: [[x0, y0, x1, y1], ...]}` from a JSON file next to the scene's images and
   returns one `Detection` per box with the given score. Add `"oracle"` to `DetectorName` and a
   branch in `countonce/pipeline.py::_build_base_detector`. Unit test: two frames with known boxes
   round-trip exactly; an image missing from the file raises an error (never an empty list, which
   would silently count zero).
2. **`scripts/build_oracle_boxes.py --config configs/oracle_v4.yaml`** (CPU) writes
   `oracle_boxes.json` per scene:
   - Synth: for each view, every target id with at least 4 visible pixels gives one box (min/max of
     its pixels, ×4 for the upscaled detector input). This is the same rule as `_gt_boxes`.
     Distractors and occluders are never boxed.
   - FruitNeRF apple: each rebuilt fruit centre is projected with the **true** camera. Keep it if
     the binary semantics mask is set at the projected centre. The box is the projected sphere
     (fruit diameter from `bench/k20_truth.py`).
   - It also writes `results/oracle_v4/oracle_boxes_audit.csv` with boxes per view and the
     visible-target count, so box quality can be checked before any count is read.
3. **`bench/oracle_v4.py {run,report}`**: per scene, builds a `bench.sweep.BenchConfig` like
   `bench/sparsecount_synth.py::_cfg`, with the methods listed under `arms` below. It reuses the
   E4 detection cache for the real arm and the reconstruction cache for VGGT, so both arms see the
   **same** VGGT reconstruction. `report` writes `summary.csv` and `finding.json` and applies the
   decision rule. Resumable (`*.partial`, then an atomic rename), as the other sweeps.

Check whether the prerequisites have landed (today this prints `missing`):

```bash
.venv/bin/python -c "import typing, countonce.config as c; print('ok' if 'oracle' in typing.get_args(c.DetectorName) else 'missing')"
```

## Config (copy to `configs/oracle_v4.yaml`)

```yaml
# Oracle-detection check for v4. PRE-REGISTERED: decision rule in docs/REPORT.md
# ("Pre-registration: oracle-detection check"). Do not edit after the first run row is written.
protocol: oracle_v4
frozen_before_run: true
question: >-
  With true boxes and VGGT geometry, does v4 beat the per-photo baselines given the same true
  boxes, and does its error stop rising with more photos?
geometry:
  backbone: vggt                  # the same reconstruction for every arm (shared recon cache)
assoc_v4:                         # fixed; nothing is tuned in this check
  assoc: v4
  appearance_model: dinov2_vits14
  v4_reproj_thr: 0.5
  v4_merge_radius: 0.5
  static_check: warn              # parity with the v4 and v5 sweeps
arms:
  - {name: co_v4_vggt_realdet,   kind: countonce, detector: gdino}    # frozen E4 threshold
  - {name: co_v4_vggt_oracledet, kind: countonce, detector: oracle}
  - {name: max_oracledet,        kind: baseline,  baseline: max,    detector: oracle}
  - {name: sum_oracledet,        kind: baseline,  baseline: sum,    detector: oracle}
  - {name: median_oracledet,     kind: baseline,  baseline: median, detector: oracle}
oracle_detector:
  detector_options: {boxes_file: oracle_boxes.json, score: 1.0}
  score_threshold: 0.0
sparsecount_synth:                # primary
  split: val                      # 77 scenes; the test split is not reused
  views: [3, 5, 6]                # Synth renders have 6 views
  random_samples: 3
  even_sample: true
  seed: 0
  real_detector: configs/sparsecount/detector_frozen.yaml   # prompts, score_threshold, dedup_threshold
  v4_settings: configs/sparsecount/detector_frozen.yaml     # v4_settings (from FruitNeRF folds, never tuned on Synth)
  oracle_boxes: {source: ids, min_px: 4, scale: 4, targets_only: true}
pivot_a_apple:                    # secondary, one scene
  scene: fruitnerf_synth_apple
  views: [3, 5, 10, 20]
  random_samples: 3
  even_sample: true
  seed: 0
  prompt: fruit
  v4_settings: configs/pivot_a_v4.yaml                      # folds.fruitnerf_synth_apple (LOSO cell)
  real_arm_rows: results/pivot_a_v4/sweep.csv               # reuse committed rows; do not rerun
  oracle_boxes: {source: bench.k20_truth, visibility: semantics_mask_at_centre, box: projected_sphere}
outputs:
  dir: results/oracle_v4
  files: [runs.csv, summary.csv, finding.json, oracle_boxes_audit.csv]
```

## Commands (after `gpuq` has finished)

```bash
cd ~/countonce
tmux has-session -t gpuq 2>/dev/null && echo "gpuq still running: wait" || echo "gpuq done"
.venv/bin/python -m countonce.gpu_lock status          # must report the GPU as free
awk '/^```yaml$/{f=1;next} /^```$/{if(f)exit} f' docs/ORACLE_EXPERIMENT.md > configs/oracle_v4.yaml   # the config block above
.venv/bin/python scripts/build_oracle_boxes.py --config configs/oracle_v4.yaml          # CPU; check oracle_boxes_audit.csv first
tmux new-session -d -s oraclerun ".venv/bin/python -m bench.oracle_v4 run --config configs/oracle_v4.yaml >> logs/oracle_v4.log 2>&1"
.venv/bin/python -m bench.oracle_v4 report --config configs/oracle_v4.yaml              # CPU; writes finding.json with the P-rule outcome
```

**Run size.** Synth: 77 scenes × 3 k × 4 view samples × 2 v4 arms = 1848 v4 runs, plus CPU-only
baseline rows. Apple: 16 oracle v4 runs. The real-detection apple rows are reused. The time per
run is not measured on 96 px renders, so check the first rows in `logs/oracle_v4.log` before
leaving the job alone.

## How to read the outcome

The rule is fixed in `docs/REPORT.md`. In short:

- **"3D method works; the detector is the bottleneck"** if, with true boxes, v4 beats Max and Sum
  given the *same* true boxes, its error stops rising with more photos, and true boxes remove most
  of v4's error. Next step: the detector (CountGD++ on validation, `docs/ABLATIONS_V6.md`).
- **"Association still needs work"** if, with true boxes, v4 still loses to a per-photo baseline,
  or its error still rises from k = 10 to k = 20 on the apple tree. Next step: association and
  geometry (v6 closed loop, `docs/ABLATIONS_V6.md`).
- **Mixed**: report it as it is, with no third candidate inside this registration.

Write the result into `docs/GATES.md` (owner) and `docs/REPORT.md`. This check does not change Gate
G-A by itself: G-A is defined on real detections.
