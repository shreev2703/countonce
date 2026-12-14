# Top-1% roadmap: what cracks Gate G-A, and what makes the product land in 5 seconds

Written 2026-12-12 from committed evidence plus the three scout briefs (`docs/intel/`). Nothing here claims CountOnce works: **Gate G-A part 1 and part 2 are both NOT met.** Every number cites its source file. Related: `docs/V4_K20_DIAGNOSIS.md`, `docs/GATES.md`, `docs/REPORT.md`.

## 0. What the evidence says (inputs to the ranking)

| finding | number | source |
|---|---|---|
| v4 gets worse with more photos | MAPE 47.5% at k=10, 72.9% at k=20 (9 FruitNeRF scenes, LOSO) | <!-- results/pivot_a_v4/before_after.csv --> `results/pivot_a_v4/before_after.csv` |
| k=20 duplicates are fragmented tracks | 630.5 of 698.3 duplicates (90%) on apple; 10% single-view fallback | <!-- results/v4_k20_diagnosis/decomposition_apple.csv --> `results/v4_k20_diagnosis/decomposition_apple.csv` |
| the reprojection check is the veto | 75% of union attempts refused at k=20 (19% at k=3) | <!-- results/v4_k20_diagnosis/mechanism_all_scenes.csv --> `results/v4_k20_diagnosis/mechanism_all_scenes.csv` |
| some chains are never even proposed | 89.0 of 197.8 broken chains at k=20 have no refused edge | <!-- results/v4_k20_diagnosis/mechanism_all_scenes.csv --> same file |
| learned matcher does not transfer | v3 assoc F1 0.967 on Synth val, but +1.14 MAPE vs v4 at k=20 on real trees | <!-- results/match_v3_sparsecount/val_summary.csv; results/match_v3_real/v3_vs_v2_v4_by_k.csv --> E7 / F7 |
| on Synth test, geometry is not the bottleneck | v4 131% vs v4 with true cameras 126%; Sum 434% | <!-- bench/sparsecount/submissions/scores.csv --> G2 (this session) |
| on Synth test, v4 loses to per-photo baselines | v4 131% vs Max 95%, Median 81% (79 scenes, k=5) | <!-- bench/sparsecount/submissions/scores.csv --> G2 |
| incremental counting drifts | incremental = batch + stale objects in 36/36 rows; +118/+222/+166 at k=12 | <!-- results/incremental_vs_batch.csv --> G5 (this session) |
| pose noise is measurable per scene | median residual of 3+-view tracks: 0.000 with exact poses, 0.26-0.39 box sizes at 0.5-3 deg | `tests/test_static_scene.py` (synthetic), DEVIATIONS "G6" |

Two conclusions drive the ranking. (1) On real trees the association layer fails *because* a fixed reprojection gate meets per-scene pose noise; the fixes are about **noise-aware, robust geometry**, not a better appearance model. (2) On SparseCount-Synth the **detector** dominates (true cameras barely help), so association work will not move that half of G-A; a detector fix is listed as a precondition, not one of the five.

Literature pointers (from `docs/intel/papers_3d_counting.md`; keyword-extracted, verify before citing): C-DOG multi-view multi-instance association with connected delta-overlap graphs (arXiv 2507.14095); self-supervised partial cycle-consistency for multi-view matching (2501.06000); FruitNeRF++ (2505.19863) as the strongest fruit-counting comparator; VGGT-Det (2603.00912) and SAMV-DUSt3R (2609.11279) for instance-aware feed-forward geometry; Marginalized Bundle Adjustment (2602.18906) for pose refinement from monocular depth. The robust-triangulation literature the scout found for 2024-2026 is thin; the methods below (RANSAC over 2-view hypotheses, IRLS with a Huber loss, L-infinity checks) are classical (Hartley and Zisserman) and need no new paper to justify.

## 1. Top 5 falsifiable scientific upgrades (ranked by expected impact / effort)

Protocol for every item, no exceptions: **v5 (`configs/pivot_a_v5.yaml`) is evaluated first and only by P1-P3.** Each upgrade then gets its own pre-registered config committed *before* its run, the same LOSO grid and fold rule as v4 (cell chosen on the other 8 scenes), the same P1-P3 thresholds re-based on the current best method, and one change at a time. SparseCount-Synth test is read once per adopted method, never for selection. The commands below use the existing `--config/--out` CLI; "flag to add" names the one new config field each needs.

### #1 Noise-calibrated reprojection gate (impact high, effort S)
- **Hypothesis.** The fixed gate `v4_reproj_thr 0.5` sits on top of a per-scene pose-noise floor that synthetic tests put at 0.26-0.39 box sizes. A gate of `max(0.5, kappa * floor)` stops refusing unions that are only pose noise, which is the 75% refusal at k=20.
- **Mechanism already exists:** `countonce.warnings.scene_noise_floor` (added for the G6 fix). Compute it from a first association pass, then re-associate with the scaled gate.
- **Flag to add:** `v4_gate_mode: fixed|noise` and `v4_gate_kappa` (fixed a priori at 2.0; not a grid axis).
- **Falsified if:** P2 fails (k=20 mean MAPE not at least 10 points below the current best) or P3 fails (k=3/5/10 worse by more than 3 points). Mechanism check: refused-union share at k=20 must drop below 50% (`bench.v4_k20_decompose`), else the effect is not via the gate.
- **Ablation:**
  ```
  .venv/bin/python -m bench.v4_loso run --config configs/ablate_noisegate.yaml --out results/ablate_noisegate
  .venv/bin/python -m bench.v4_loso select --config configs/ablate_noisegate.yaml --out results/ablate_noisegate
  .venv/bin/python -m bench.pivot_a_v4 run --config configs/ablate_noisegate.yaml --out results/pivot_a_noisegate
  .venv/bin/python -m bench.pivot_a_v4 merge --config configs/ablate_noisegate.yaml --out results/pivot_a_noisegate
  .venv/bin/python -m bench.pivot_a_v4_report --sweep results/pivot_a_noisegate/sweep.csv --out-dir results/pivot_a_noisegate --fig docs/assets/pivot_a_noisegate.png
  ```

### #2 RANSAC + Huber-IRLS track triangulation (impact high, effort S-M)
- **Hypothesis.** v5's trim (drop the worst 25% of boxes) is a crude robust estimator. Sampling 2-view hypotheses (RANSAC, inlier = residual under the gate), then refining the inliers with IRLS under a Huber loss, keeps more true boxes per chain and rejects mislabelled ones without a fixed fraction.
- **Flag to add:** `v4_tri_robust: none|trim|ransac_huber` (`trim` = v5; `none` = v4 bit for bit), `v4_ransac_iters: 64` fixed.
- **Falsified if:** P1-P3 fail against the better of v4/v5; or the apple duplicate column at k=20 does not fall by at least 30% versus v5 (decomposition CSV).
- **Ablation:** same five commands with `configs/ablate_ransac_huber.yaml` and `results/{ablate,pivot_a}_ransac_huber`. Unit test first: a crafted track with 2 of 8 boxes from another object must recover the 6-box inlier set (`tests/test_triangulate_v4.py`).

### #3 Unsupervised stopping rule for k (impact medium-high, effort S, CPU only)
- **Hypothesis.** Since v4 gets worse past k=10 on most scenes, a per-scene stopping signal visible at count time (refusal rate or noise floor rising with k) can pick k per scene, without ground truth, and beat both fixed k=10 and fixed k=20.
- **Fully testable on committed runs, no GPU:** `results/pivot_a_v4/v4_runs.csv` holds every scene at k in {3, 5, 10, 20}, each with its `result.json` evidence. The rule is fixed before scoring: "use the largest k whose refused-union share is at most 50%".
- **Flag to add:** none in the engine; a new analysis script `bench/k_stopping.py` (reads `result.json` evidence, writes `results/k_stopping/{per_scene,finding}.csv`).
- **Falsified if:** the rule's 9-scene MAPE is not below fixed k=10's 47.5% with a scene-bootstrap CI that excludes 0 for the paired difference.
- **Ablation:** `.venv/bin/python -m bench.k_stopping --runs results/pivot_a_v4/v4_runs.csv --rule refused_share_le_0.5 --out results/k_stopping`
- Honest framing: this does not fix "more photos hurt"; it is the product-side mitigation (the app tells the user to stop) and feeds NBV (A7).

### #4 Cycle-consistent spectral association (impact high, effort M-L)
- **Hypothesis.** Greedy cheapest-first union-find makes irrevocable early merges and never revisits the 89 of 198 chains that were never paired. Solving all pairwise match matrices jointly (spectral relaxation of the cycle-consistency constraint, then rounding with cannot-link, as in permutation synchronisation / C-DOG-style graph association) recovers transitive links the pairwise Hungarian step missed.
- **Flag to add:** `assoc: v6_sync` (new associator reusing v4's pair costs and triangulation check; v4 untouched).
- **Falsified if:** "never paired" broken chains at k=20 on apple do not fall by at least half (decomposition CSV), or P1-P3 fail.
- **Ablation:** same five commands with `configs/ablate_v6_sync.yaml`. Synthetic precondition: on `tests/test_triangulate_v4.py` scenes with 20% dropped pair edges, v6 must restore exact counts where v4 fragments.

### #5 Domain-randomised synth-to-real matcher, v3 retrain (impact medium, effort L)
- **Hypothesis.** v3 failed to transfer because E7 trained on clean inputs (no false positives or drops, 1% depth noise, exact identities). Training with *measured* real nuisances (detector false-positive and miss rates from `results/detector_pr_domains.csv`, pose noise drawn to match the measured noise-floor range, VGGT-like depth error from `docs/K20_DIAGNOSIS.md`) should close the gap.
- **Flag to add:** `synth/sparsecount_episodes.py --randomize measured` (noise model documented in the datasheet before training).
- **Falsified if:** on real FruitNeRF (LOSO, frozen checkpoint, `bench.match_v3_real`) the new checkpoint does not beat v4 at k=20 with a paired CI excluding 0. Synth val gains do not count.
- **Ablation:**
  ```
  .venv/bin/python scripts/e7_match_sparsecount.py train --randomize measured   # seeds 0-2, val only
  .venv/bin/python scripts/e7_match_sparsecount.py eval --randomize measured    # register as v003
  .venv/bin/python -m bench.match_v3_real run --checkpoint models/checkpoints/v003.pt --out results/match_v3dr_real
  .venv/bin/python -m bench.match_v3_real report --out results/match_v3dr_real
  ```
  (`--randomize` on `scripts/e7_match_sparsecount.py` and `--checkpoint/--out` on `bench.match_v3_real` are the flags to add.)

**Precondition, not ranked:** on SparseCount-Synth the detector bounds the score: on the same 70 Synth test scenes true cameras lower v4 from 140.1% to 125.6%, still above Max 97.3% (`bench/sparsecount/submissions/synth_only_pooled.csv`). Until the detector's false positives on the 96 px renders are fixed (re-render at a higher resolution or recalibrate on val), no association upgrade can pass G-A part 2. Do that before re-reading the test split.

**Also open from this session:** the incremental engine counts stale objects (E5). Count only objects supported by the latest reconstruction and re-check against batch on `results/incremental_vs_batch_rec/*.npz` (CPU) before the capture app shows a live count.

## 2. Top 5 "5-second wow" product upgrades

Targets from `docs/intel/design_benchmarks.md` (measured at 1440x900): Linear's hero h1 72 px over 18 px body (ratio 4.0), type-scale steps 1.26-1.64, about 80% of the first viewport empty, 7 nav links. Project pages that win in this space (vgg-t.github.io, viser.studio) put **a moving 3D result in the first viewport** (video element above the fold) and nothing else competes with it. From `docs/intel/oss_benchmarks.md`: 9 of 10 top repos show `pip install`, only 2 of 10 show a CLI one-liner, 7 of 10 link a live demo, 9 of 10 ship BibTeX. A real one-command flow is a differentiator.

1. **"20 photos collapse into 1 count" scrollytelling hero, with "where it breaks".** Scroll 1: 20 real tree_01 photos with their detector boxes (Sum shown ticking up). Scroll 2: boxes fly into 3D and merge (cobalt = counted once). Scroll 3, the honest beat: at k=20 the same fruit splits into several tracks (amber) and the count overshoots; label it "this is the open problem" and link to the diagnosis. All frames from committed `result.json` files; one orchestrated motion moment (MASTER rule 5), reduced-motion fallback = three still frames.
2. **"Why Sum and Max fool you" slider.** One slider for k from 3 to 20 over one tree: four lines (Sum, Max, CountOnce, truth) from `results/pivot_a_v4/sweep.csv`. Sum overshoots, Max undershoots, and CountOnce currently does both depending on k, which the slider shows rather than hides. 5-second read: "counting across photos is not adding or taking the max".
3. **Clickable failure-case explorer.** A grid of real failures from `results/failure_gallery.csv` and the k=20 decomposition: click a duplicate and see the two tracks, the refused union and its reprojection error, in the dark viewer stage. Turns the negative result into the most credible page on the site.
4. **One-command developer flow.** README and `/developers` open with one runnable block: `pipx run countonce count ./photos --prompt "apple"` printing count, range and a result link, then `claude mcp add countonce -- countonce-mcp` for the MCP tool. Needs a published package and a hosted worker (B1/B3 owner items), so ship the copy only when it actually runs; until then show the local command that works today.
5. **SparseCount "submit in one command" panel.** `python -m bench.sparsecount.evaluate my.json` plus the live leaderboard, with CountOnce shown where it really ranks (below Max and Median on Synth test today). Researchers trust a benchmark whose authors publish their own loss.

## 3. Brutal cut list for `web/` (owner: the UI session on `polish/top1-ui`)

Inventory read from `~/countonce-ui/web/src` (read-only). Verify each against the current branch before deleting; nothing here was changed by this session.

| cut | why | replace with |
|---|---|---|
| `/benchmark` "Apples on real trees (Fuji-SfM)" section and `components/benchmark/prefix-notice.tsx` (also imported by `/research`) | Fuji is an appendix (A14 stopped at the rotation gate); the pre-fix numbers are provisional and must not be quoted (GATES, 2026-11-25) | one line linking `docs/RESULTS_FUJI.md` |
| `/benchmark` "Matcher component test (synthetic only)" | in-distribution only; v3 does not transfer to real trees (F7) | a footnote on `/research` |
| `/how-it-works` as a separate page | the nav already maps it to Research, and `/research` has its own pipeline section: two explanations of one pipeline | merge into `/research#pipeline`, redirect |
| `/signin`, `/history`, `/s/[token]`, Google OAuth wiring in public nav | MASTER rule 11 (no accounts beyond API keys); no hosted instance, G-B not measured | hide behind a flag until B3 deploys |
| `/status` in public navigation or footer | there is no hosted worker, so it can show nothing real | keep the route for ops, unlink it |
| any landing or benchmark copy that implies CountOnce beats per-photo baselines | Synth test: v4 131% vs Max 95% / Median 81%; FruitNeRF k=20 worse than k=10 | descriptive copy; the slider (product #2) shows the truth |
| more than 5 top-level nav items, or a second motion moment per page | design benchmark: the best-in-class hero has one focal element; MASTER rule 5 | Demo, Research, Benchmark, Developers, GitHub |

A copy of this cut list and the product section is at `~/countonce-ui/docs/UI_BRIEF.md` for the parallel UI session (written, not committed there).
