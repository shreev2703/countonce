# Capture-day runbook (H1 → G-C)

The one page to follow on the day you shoot your own scenes. How to shoot and hand-count is in
[CAPTURE_GUIDE](CAPTURE_GUIDE.md); this page is the order of operations and the commands, from
an empty `data/scenes/` to a scored G-C table. Related: [GATES](GATES.md), [INTERVIEWS](INTERVIEWS.md),
[TOP1_PROGRESS](archive/TOP1_PROGRESS.md).

**Why this day matters.** Every real-data number so far comes from 9 FruitNeRF trees that v4 was also
tuned on (leave-one-scene-out only). Your captures are the first real scenes the engine has never seen,
across domains. They decide G-C and are the only fix for the 9-scene confidence intervals.

## The day before (15 min, no GPU)
1. Copy the scene list and fill it in: 25-30 scenes, at least 4 of the 7 domains, at least 3 zero-target scenes,
   one `physical_scene` id per real place.
   ```
   cp configs/capture_scenes.template.yaml configs/capture_scenes.yaml
   ```
2. Write your error target in `docs/INTERVIEWS.md` **now**, before any result exists (for example "within 10% on
   most scenes"). The gate reads it back; setting it after seeing numbers voids the test.
3. Phone: JPEG not HEIC, no portrait mode, no zoom, flash off, exposure lock (CAPTURE_GUIDE, "How to shoot").
4. Check the machine: `make doctor` passes, and `python -m countonce.gpu_lock status` shows who holds the GPU.

## On site, per scene (5-10 min each)
1. Say the prompt out loud and write it on the scene list **before** the first photo.
2. Walk a slow arc: 20 stills, 30-50% overlap, a little height variation, every object in 2+ photos.
3. Nothing moves. If something moves, reshoot the scene from the start.
4. Zero-target scenes: shoot the look-alike or the empty place with the same care.
5. Do **not** open the CountOnce app or look at any count until hand counts are written down.

## Same evening: ingest and count by hand (no model output yet)
1. Hand-count from the photos twice, independently (CAPTURE_GUIDE, "Hand-count procedure").
2. Ingest each scene (strips EXIF/GPS, renames files, writes `gt.json`):
   ```
   python scripts/ingest_captures.py --scene-list configs/capture_scenes.yaml --src <phone folder> --scene-id <id> --counts A B
   ```
3. Freeze the splits **once**, before any model touches the scenes (60% test, by physical place, per domain):
   ```
   python scripts/capture_splits.py freeze
   python scripts/capture_splits.py gate          # readiness only: scene, domain and zero-target counts
   git add configs/capture_splits.json configs/capture_scenes.yaml && git commit -m "data(capture): freeze own-capture splits"
   ```
   Images stay out of git (`data/` is ignored); the committed manifest is the proof the split predates results.

## Next morning: run the frozen methods (GPU, under the lock)
The methods are pre-registered in `bench/own_capture.py` (Sum, Max, Median, tracking, CountOnce v4 at its frozen
LOSO cell; GroundingDINO at the frozen threshold). Nothing is tuned on your scenes.
```
python -m countonce.gpu_lock run --wait --label own_capture -- .venv/bin/python -m bench.own_capture run
.venv/bin/python -m bench.own_capture predict
python scripts/capture_splits.py gate --predictions results/own_capture/predictions.csv --error-target <pct>
```
`gate` prints, per method on the test split: MAPE, share within 10%, false counts on zero-target scenes and range
coverage, plus whether MAPE meets your target. That table is the G-C measurement.

If a later candidate (v6, CountGD++) has passed its own pre-registered gate by then (docs/ABLATIONS_V6.md), it is
added to `bench/own_capture.py` in a commit **before** it is run on the test split, and run once.

## Write it down the same day
- `docs/GATES.md`: append a G-C entry with the gate output verbatim, the commit of `configs/capture_splits.json`,
  and the git commit the run used (from `results/own_capture/runs.csv`).
- `docs/REPORT.md`: one section, every number next to a `<!-- results/own_capture/... -->` comment; run
  `python scripts/audit_claims.py`.
- Negative results are reported the same way as positive ones. If v4 does not beat Max on your scenes, that
  is the finding.

## Do not
- Do not look at model counts before hand counts are written.
- Do not add, drop or re-split a scene after `freeze` (`capture_splits.py verify` will fail, and so will
  `bench.own_capture run`).
- Do not tune any threshold on the test split. Train and val scenes may be used for a **new** pre-registered
  candidate, which is then run on test once.
- Do not shoot people's faces or licence plates; retake or crop before ingest.
