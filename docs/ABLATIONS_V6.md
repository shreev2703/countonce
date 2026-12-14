# Pre-registered ablations: v6 association, CountGD++, MapAnything

Registered 2026-12-12 on branch `overnight/20261211`, **before any of these ran on real data**.
The configs and decision rules below are committed in the same commit as this file; changing any
of them after a run starts makes that run exploratory. Related: [V4_K20_DIAGNOSIS](V4_K20_DIAGNOSIS.md),
[TOP_1_PERCENT_ROADMAP](archive/TOP_1_PERCENT_ROADMAP.md), [GATES](GATES.md), [ARCHITECTURE_AUDIT](ARCHITECTURE_AUDIT.md).

**Nothing here is a result.** Gate G-A part 1 and part 2 are both NOT met, and nothing below changes that until the
runs finish and are scored by these rules.

## Run them

One command, after `tmux v5run` (and the `g7run` that `chain.sh` starts after it) has exited:

```
bash scripts/setup_sota_env.sh                                   # once; builds .venv-sota, no GPU
tmux new-session -d -s gpuq 'bash scripts/queue_gpu_ablations.sh'  # or: make gpu-ablations
tail -f logs/gpu_ablations.log
```

The queue waits for `v5run` and `g7run` with `tmux has-session`, then runs each step under the shared
`fcntl.flock` GPU lock (`python -m countonce.gpu_lock status`). Finished steps are skipped on restart.
Order: SOTA smoke test, **v6 full** (about 20 h), CountGD++ P/R then counts (val), MapAnything (FruitNeRF),
then the three single-switch v6 arms. The detect and recon stages hit the shared cache, so most of each v6 step
is CPU time.

## 1. v6 association on FruitNeRF (LOSO, same protocol as v5)

**Hypothesis.** v4/v5 over-count at k=20 because VGGT's cameras carry about 2.4 deg of common-mode error
(docs/K20_DIAGNOSIS.md), and a fixed 0.5-box reprojection gate turns that into fragmented tracks (90% of k=20
duplicates on apple, 75% of unions refused; docs/V4_K20_DIAGNOSIS.md). v6 (`countonce/merge/v6.py`) estimates
and removes the per-camera error from confident tracks (robust refinement), calibrates the remaining gate to the
measured noise (truncated-Rayleigh MLE, alpha 0.01, cap 1.0 box), accepts tracks by consensus (MSAC + Huber)
instead of the max rule, and flags motion only where it is identifiable.

| config | refine poses | gate | track check | role |
|---|---|---|---|---|
| `configs/ablate_v6_full.yaml` | on | noise | MSAC | **primary candidate** |
| `configs/ablate_v6_refine.yaml` | on | fixed | max rule | mechanism arm |
| `configs/ablate_v6_noisegate.yaml` | off | noise | max rule | mechanism arm (roadmap #1) |
| `configs/ablate_v6_msac.yaml` | off | fixed | MSAC | mechanism arm (roadmap #2) |

Protocol: identical to `configs/pivot_a_v5.yaml` (tested in `tests/test_ablation_configs.py`): 9 FruitNeRF scenes,
views 3/5/10/20, even + 1 random sample, seed 0, the 9-cell `v4_epi_thr x v4_sim_weight` grid, and for each held-out
scene the cell with the lowest mean MAPE over the *other* eight (ties to the earlier cell). `static_check: warn`.
Defaults fixed a priori, not grid axes: alpha 0.01, gate cap 1.0 box sizes, outlier fraction 0.25, 3 refinement
rounds from a 3x coarse gate.

Decision rule, on held-out LOSO MAPE only. "Best" is the better of v4 (`results/pivot_a_v4/before_after.csv`) and
v5 (`results/pivot_a_v5/before_after.csv`, written when the running G6 sweep ends) at each k:
- **P1** apple k=20 MAPE <= apple k=10 MAPE + 0.10.
- **P2** 9-scene mean MAPE at k=20 at least 10 points below best at k=20.
- **P3** 9-scene mean MAPE at k=3, 5 and 10 no more than 3 points above best at the same k.
- Adopt v6 only if `full` passes all three. The single-switch arms are mechanism evidence and are never selected
  from. Mechanism check (reported, not a gate): refused-union share at k=20 on apple below 50%
  (column `refused_share` = reproj_reject + robust_eject edges over all edges, in
  `results/v6_k20_diagnosis_full/mechanism_all_scenes.csv`). G-A part 1 is still judged only by GATES.

Development evidence, synthetic only (not a result; it is why the candidate exists). 30 objects at the real tree's
spacing, 3 seeds, no appearance, every camera rotated by N(0, sigma) degrees about its centre. Mean over-count:

<!-- results/v6_synthetic/summary.csv (python -m bench.v6_synthetic, CPU, deterministic) -->
| k | pose noise | v4 | v6_full | v6_refine | v6_noisegate | v6_msac | false motion flags v4 / v6_full | v6_full s/run |
|---|---|---|---|---|---|---|---|---|
| 5 | 1.0 deg | +46 | +6 | +8 | +44 | +45 | 72 / 5 | 1.6 |
| 5 | 2.4 deg | +51 | +40 | +40 | +51 | +51 | 73 / 7 | 1.8 |
| 10 | 1.0 deg | +93 | +18 | +18 | +81 | +85 | 123 / 19 | 3.1 |
| 10 | 2.4 deg | +114 | +85 | +96 | +108 | +105 | 141 / 27 | 5.8 |
| 20 | 1.0 deg | +133 | +24 | +24 | +101 | +115 | 163 / 26 | 10.6 |
| 20 | 2.4 deg | +205 | +112 | +132 | +189 | +170 | 235 / 0 | 19.4 |

With exact cameras (0 deg) every arm counts all 30 exactly at every k. Reading: **pose refinement carries
almost all of the gain**; the noise gate and MSAC alone remove 0-36 duplicates. At 1 deg v6 cuts v4's over-count
by 80-86%; at 2.4 deg (VGGT's measured level) by 21-45%, and the count **still grows with k**, so on this rig v6
would fail P1 at 2.4 deg. All 30 objects are static, so every motion flag is false: v6 raises far fewer than
v4 but not zero at 1 deg (19-26 at k >= 10), and none at k=20, 2.4 deg because the noise is then not identifiable.
These are the reasons the real-data run is pre-registered with `static_check: warn` and is not expected to pass
by default. v6 association is 3.5-16x slower than v4 (19 s per k=20 run at 2.4 deg).

## 2. CountGD++ on SparseCount-Synth val (detector recall)

**Hypothesis.** On SparseCount-Synth the detector bounds the score. On the same 70 Synth test scenes, true cameras
and depth lower countonce-v4 from 140.1% to 125.6% MAPE, yet it stays above Max (97.3%) and Median (79.5%)
(`bench/sparsecount/submissions/synth_only_pooled.csv`); geometry matters but cannot make v4 competitive alone. GroundingDINO's best val box F1
is 0.3242 (P 0.33, R 0.32; `configs/sparsecount/detector_frozen.yaml`). CountGD++ (arXiv 2512.23351; MIT;
`countonce/detect/countgdpp.py`) adds negative text and visual exemplars. (Hypothesis text corrected the same day,
before any run: it first compared v4 on 79 scenes with known-camera v4 on 70. The decision rule is unchanged.)

- `countgdpp-pr`: pooled box P/R/F1 at IoU 0.5 over every **val** frame, GroundingDINO's grid plus CountGD++'s own
  0.23. Arms `text` and `text_neg` (one distractor per domain, fixed in `bench/ablate_sota.py` before any output).
  Adopt CountGD++ for the next test read only if its best val F1 beats 0.3242 by >= 0.10 absolute with recall not
  lower.
- `countgdpp-count`: known-camera v4 (the detector-limited arm) at k=5 on val vs Sum/Max/Median with the same
  detector, each detector at its own val-best threshold. Reported only.
- The test split is refused by the harness (`_val_only`); it is read once per adopted method by
  `bench.sparsecount_synth`.

## 3. MapAnything on FruitNeRF (metric geometry, Apache-2.0)

**Hypothesis.** MapAnything (arXiv 2509.13414; `facebook/map-anything-apache`, Apache-2.0; `countonce/recon/mapanything.py`)
gives metric cameras and depth at no count cost, which makes "object size" thresholds physical and opens a
commercial licence path that VGGT does not.

- 9 trees, k in {3, 5, 10} (the 8 GB laptop GPU caps k; memory-efficient inference), even sample, v4 at its modal
  LOSO cell, backbone `vggt` vs `mapanything`.
- Success: median triangulated object size within [0.03, 0.15] m on >= 7 of 9 trees **and** MAPE at every k no more
  than 5 points above VGGT's. Not adopted on counts alone.

## What is not pre-registered here
FruitNeRF++ (arXiv 2505.19863) as a comparator and VGGT-Omega (arXiv 2605.15195) as a backbone are positioned in
`docs/RELATED_WORK.md` and REPORT; neither has a run planned in this registration. For VGGT-Omega, the VGGT-Ω authors reported (Aug 2026) possible benchmark contamination in an ancestor checkpoint of the released 1B model, so treat its paper results with care.
