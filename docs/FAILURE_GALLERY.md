# Labelled failure gallery

Real failure records from the k=10 Fuji-SfM failure breakdown of the M6 harness (8 test trees, east and west side, 16 windows). Source: `results/failure_sources_fuji_rows.csv`; export: `scripts/export_failure_gallery.py`; machine-readable copy: `results/failure_gallery.csv`.

**Provenance caveat.** The task spec asks for the R5 k=10 breakdown. R5 is `[!]` (see `docs/GATES.md`), so this gallery uses the pre-R1 M6 breakdown (protocol `fuji_core_v2`, v1/v2 tuned on 6 training windows). Regenerate with the same script once R5 writes its own rows file. Predictions are not ROI-filtered, so counts differ from the benchmark table.

**No images.** Fuji-SfM is CC BY-NC-SA, so no Fuji photo, crop or derived GT is shown (PLAN section 0.1 rule 4). Each record is text only: window id, input hash, counts. The hash identifies the exact detections/poses fed to association, so a case can be reproduced locally from the licensed download.

Labels: `missed` (largest error term is unmatched GT), `duplicate` (extra clusters for one apple), `false_positive` (detections matching no GT apple), `bad_geometry` (wrong merges or detections that failed to lift to 3D; takes priority). The label is the dominant error term of the window, not a hand audit of individual boxes.

| Case | Label | Window | Condition | Method | Pred | GT | Missed | Dup. | FP | Wrong merges | Lift failed | Input hash |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FG01 | bad_geometry | Tree01/east/k10 | oracle detections + estimated geometry | v1 | 74 | 62 | 11 | 24 | 0 | 1 | 0 | `43fdad838ae1fe7b` |
| FG02 | bad_geometry | Tree03/west/k10 | oracle detections + estimated geometry | v1 | 301 | 201 | 28 | 129 | 0 | 1 | 0 | `b79a538954cefe5e` |
| FG03 | missed | Tree03/west/k10 | real detector + estimated geometry | v2 | 128 | 201 | 199 | 0 | 126 | 0 | 0 | `edd73b5647a3657c` |
| FG04 | missed | Tree07/west/k10 | real detector + estimated geometry | v2 | 149 | 148 | 145 | 2 | 144 | 0 | 1 | `8c5b424baa8ff943` |
| FG05 | missed | Tree04/east/k10 | oracle detections + estimated geometry | v2 | 4 | 4 | 2 | 2 | 0 | 0 | 0 | `cbed4a8244712421` |
| FG06 | duplicate | Tree06/west/k10 | oracle detections + estimated geometry | v2 | 236 | 136 | 23 | 123 | 0 | 0 | 0 | `6908776967706d2a` |
| FG07 | duplicate | Tree07/west/k10 | oracle detections + estimated geometry | v2 | 207 | 148 | 30 | 89 | 0 | 0 | 0 | `c90fa930dba50214` |
| FG08 | duplicate | Tree08/west/k10 | oracle detections + estimated geometry | v2 | 100 | 53 | 6 | 53 | 0 | 0 | 0 | `103db00f39f1d9c1` |
| FG09 | false_positive | Tree04/west/k10 | real detector + estimated geometry | v1 | 178 | 19 | 19 | 0 | 178 | 0 | 1 | `e6cc767f9b9e6426` |
| FG10 | false_positive | Tree05/west/k10 | real detector + estimated geometry | v2 | 170 | 46 | 44 | 1 | 167 | 0 | 1 | `a9977981ebcf0401` |

<!-- results/failure_sources_fuji_rows.csv, results/failure_gallery.csv -->

## Records

- **FG01 `bad_geometry`**, Tree01/east/k10: Predicted 74 apples against 62 ground-truth apples in the window. 1 wrong merge(s) and 0 detection(s) that could not be lifted to 3D.
- **FG02 `bad_geometry`**, Tree03/west/k10: Predicted 301 apples against 201 ground-truth apples in the window. 1 wrong merge(s) and 0 detection(s) that could not be lifted to 3D.
- **FG03 `missed`**, Tree03/west/k10: Predicted 128 apples against 201 ground-truth apples in the window. 199 ground-truth apples matched no detection.
- **FG04 `missed`**, Tree07/west/k10: Predicted 149 apples against 148 ground-truth apples in the window. 145 ground-truth apples matched no detection.
- **FG05 `missed`**, Tree04/east/k10: Predicted 4 apples against 4 ground-truth apples in the window. 2 ground-truth apples matched no detection.
- **FG06 `duplicate`**, Tree06/west/k10: Predicted 236 apples against 136 ground-truth apples in the window. 123 extra clusters for apples already counted.
- **FG07 `duplicate`**, Tree07/west/k10: Predicted 207 apples against 148 ground-truth apples in the window. 89 extra clusters for apples already counted.
- **FG08 `duplicate`**, Tree08/west/k10: Predicted 100 apples against 53 ground-truth apples in the window. 53 extra clusters for apples already counted.
- **FG09 `false_positive`**, Tree04/west/k10: Predicted 178 apples against 19 ground-truth apples in the window. 178 detections matched no visible GT apple (an upper bound: some are real apples outside the GT).
- **FG10 `false_positive`**, Tree05/west/k10: Predicted 170 apples against 46 ground-truth apples in the window. 167 detections matched no visible GT apple (an upper bound: some are real apples outside the GT).

<!-- results/failure_gallery.csv -->

Reading: with the real detector the dominant records are false positives and misses; with oracle detections they are duplicates left by association under estimated geometry. Windows with GT 0 (for example `Tree01/west`) have no ground-truth apples inside the ROI, so every detection there counts as a false positive: that is a protocol artifact as much as a detector failure. A window can also have a near-correct total (for example FG04) while most apples are missed and an equal number of false positives fill the gap, so the count alone hides the failure.

Related: `docs/REPORT.md`, `docs/RESULTS_FUJI_ANALYSIS.md`
