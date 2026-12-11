# SC2: why v2 over-counts as k grows (k=20 collapse)

**Primary cause: geometry, specifically the monocular depth used to lift detections to 3D. Not camera pose, not association, not VGGT resolution or chunking.**

Scope: apple tree only (283 fruit). Data: `results/k20_diagnosis/` (`runs.csv` one row per run, `summary.csv` per condition and k, `residual_hist.csv`, `k20_diagnosis.png`). Code: `bench/k20_diagnosis.py`, `bench/k20_truth.py`, `bench/k20_report.py`. Every number below is read from those files (mean over 4 view samples: even, random0-2).

## Setup and limits (read first)
- The Zenodo extract ships true camera poses (`transforms.json`) and binary fruit masks for only 25 of 300 images. It has **no instance masks, no depth and no `fruits.obj`**. So "true IDs" are rebuilt by voting the binary masks through the true poses, and condition (c) true depth is replaced by a proxy: a fruit-sphere depth on fruit pixels using those rebuilt fruit centres. (c') is therefore an optimistic stand-in, not real true depth.
- Only the apple scene is diagnosed. The same rebuild recovers 72 of 250 pear fruit, so identities for the other trees are not trustworthy; they were not run (nothing fabricated).
- Conditions: (a) VGGT cameras + VGGT depth; (b) true cameras + VGGT depth rescaled by a Sim(3) fit; (c') true cameras + proxy depth. Extra arms at k>=10: 10-frame chunks, 336 px input.

## Evidence (k=20, apple)
| Condition | v2 count (visible fruit 266) | merges (true / false) | true matches inside the 0.5 gate | median lift error / fruit diameter |
|---|---|---|---|---|
| (a) VGGT cams + depth | 1430 | 57.8 (24.0 / 22.2) | 10% | 6.35 |
| (b) true cams + VGGT depth | 1404 | 83.8 (47.0 / 21.8) | 19% | 4.12 |
| (c') true cams + proxy depth | 878 | 609.8 (554.8 / 34.0) | 89% | 0.53 |

1. **Pose is not the cause.** Giving v2 perfect cameras (b) leaves the count at 1404 vs 1430. Camera error in (a) is 2.4 deg rotation, 0.35 m centre error (scene ~2.9 m), and removing it changes almost nothing.
2. **Depth is.** Replacing only the depth (c') lifts the in-gate rate of true matches from 19% to 89%, the median lift error from 4.1 to 0.5 fruit diameters, true merges from 47 to 555, and cuts the count by 37%.
3. **Association is not rejecting good evidence.** Residuals of non-matches are almost never inside the gate (0.08% in all three conditions) while true matches sit well inside it in (c') (figure panel A). The gate separates matches from non-matches when the geometry is right.
4. **Resolution and chunking do not help.** VGGT ran at 518 px in one chunk at k<=20 (3 chunks of 10 in the chunk arm). 10-frame chunks: 1445 (vs 1430). 336 px: 1319 but with worse poses (1.19 m centre error at k=10) and fewer true merges (5.8 vs 24.0). Peak VRAM 3.8 GB (k=3) to 6.0 GB (k=20) at 518 px.
5. **Merge radius is not the problem.** Radius 0.0235 m (0.46 fruit diameter) is smaller than the median nearest-neighbour fruit gap (0.21 m), so it merges only intended pairs; widening it would not fix depth error of several diameters.
6. **Why it grows with k.** Each extra view adds detections whose lifted positions are off by several fruit diameters, so they never merge; unmerged detections become new instances (split excess ~1006 at k=20). The over-count ratio vs visible fruit rises 1.5 (k=3), 2.0, 3.0, 5.4 (k=20) in (a), and the same curve shape appears in (c') at a lower level (figure panel B).

## Residual caveat: association is a secondary limit
Even with good depth (c'), the count is 878 (3.3x visible fruit) and only 47% of true match pairs pass v2's visibility (depth test) check; 34 false merges and ~170 instances that match no true fruit remain. So fixing depth is necessary and removes most, not all, of the over-count. SC3 should (i) improve lifted depth first (the clearest lever; e.g. confidence-filtered or fruit-surface-aware depth), then (ii) revisit the visibility test. Any such algorithm change is justified by this diagnosis and should be stated as a limitation: the diagnosis is one scene with proxy depth.

## Per-run logging
`runs.csv` records per run: VGGT input resolution (`input_hw`, `vggt_input_px`), chunking (`n_chunks`, `chunk_size`), reconstruction and true scene scale and the Sim(3) scale, merge radius in recon units and metres, number of merges (true/false), match vs non-match residual percentiles, within-gate rates, and peak VRAM.
