# Component status

One row per component. Columns are evidence levels, strictest last. Cells say what has been
done, not what is hoped for. README claims must not go beyond this table; if they disagree, this
file wins and the README is the bug. Related: `docs/GATES.md`,
`docs/DEVIATIONS.md`.

- **Implemented**: code exists and the code path runs.
- **Synthetic-tested**: unit/integration tests on toy or rendered synthetic inputs (CPU).
- **Real-model-tested**: run once or more with real weights (GPU) on at least one real or tiny scene.
- **Held-out real benchmark**: scored on held-out real scenes (Fuji-SfM test trees, `results/bench.csv`).
  **Every "Fuji" cell below is pre-fix** (protocol `fuji_core_v2`, before the window-alignment fix; rerun R1 to R5 not done), so it is an appendix-level result, not a final one.
  Own-capture scenes: none yet.

Legend: yes / no / planned (selecting it raises an error that says so) / n/a.

## Detectors

| Component | Config name | Implemented | Synthetic-tested | Real-model-tested | Held-out real benchmark |
|---|---|---|---|---|---|
| GroundingDINO via HuggingFace (`IDEA-Research/grounding-dino-tiny`) | `gdino` (**default**), `groundingdino` | yes | yes (fake model) | yes (tiny scene, GPU marked test) | yes (Fuji Core, v1, v2, sync and v3 rows) |
| GroundingDINO original package path | `detector_options.backend: groundingdino` | yes | gating only | no | no |
| CountGD | `countgd` | **planned**: forward pass is a stub, weights gated | no | no | no |
| CountGD++ (`nikigoli/CountGDPlusPlus`, MIT) | `countgdpp` | yes (adapter; positive + negative text and visual exemplars) | yes (fake `count`) | no (GPU smoke queued, docs/ABLATIONS_V6.md) | no |
| SAM 3 (`facebook/sam3`, gated, SAM License) | `sam3` | yes (adapter; noun phrase + in-image positive/negative exemplar boxes; returns boxes, masks, scores) | yes (fake model, `tests/test_sam3.py`) | yes (one real frame, RTX 5070 Laptop: `results/sam3_smoke/smoke.json`) | no (Q3 detector comparison) |
| Colour blob (test backend only) | `color_blob` | yes | yes | n/a | n/a |

Selecting `countgd` raises `PlannedComponentError` from `build_detector`; the CLI prints
the message and exits non-zero. It never silently falls back to another detector.

## Reconstruction backbones

| Component | Config name | Implemented | Synthetic-tested | Real-model-tested | Held-out real benchmark |
|---|---|---|---|---|---|
| VGGT-1B | `vggt` | yes | adapter only | yes (tiny scene, GPU marked test) | yes (Fuji Core) |
| COLMAP | `colmap` | yes | adapter only | yes (Fuji, real COLMAP output) | yes (Fuji Core v2; fails to register 28 of 32 windows at k=3/5; pre-fix alignment, rerun needed) |
| Fixture (rendered-scene cameras and depth) | `fixture` | yes (test backend) | yes | n/a | n/a |
| MapAnything (`facebook/map-anything-apache`, Apache-2.0) | `mapanything` | yes (adapter, metric scale) | yes (fake model through the dense-recon path) | no (GPU smoke queued) | no |
| VGGT-Omega, VGG-T3 | `vggt_omega`, `vggt_t3` | **planned** (names accepted, no adapter) | no | no | no |

VGGT-Omega: the authors reported (Aug 2026) possible benchmark contamination in an ancestor checkpoint of the released 1B model, so treat its paper results with care (`docs/MODEL_SURVEY.md`).

## Association

| Component | Config name | Implemented | Synthetic-tested | Real-model-tested | Held-out real benchmark |
|---|---|---|---|---|---|
| v1 3D clustering | `v1` | yes | yes | yes (with the real detector and VGGT) | yes (Fuji Core) |
| v2 reprojection + Hungarian | `v2` (**default**) | yes | yes | yes | yes (Fuji Core) |
| Permutation sync | `sync` | yes | yes | yes (Fuji, real detector and VGGT) | yes (Fuji Core) |
| v3 learned matcher | `v3` | yes | yes (trained on synthetic data only) | yes (Fuji, no Fuji fine-tune) | yes (Fuji Core; higher MAE than v2 at k=10) |
| v4 triangulated (v5 = v4 + `v4_trim_frac`) | `v4` | yes | yes | yes (FruitNeRF LOSO, SparseCount-Synth test) | yes (FruitNeRF 9 scenes LOSO; G-A part 1 not met) |
| v6 closed-loop (pose refinement, noise gate, MSAC) | `v6` | yes | yes (deterministic pose-noise rigs, `tests/test_v6_robust.py`, `results/v6_synthetic/`) | no (LOSO run queued, docs/ABLATIONS_V6.md) | no |

## Baselines, pipeline and tooling

| Component | Implemented | Synthetic-tested | Real-model-tested | Held-out real benchmark |
|---|---|---|---|---|
| sum / max / median baselines | yes | yes | yes | yes (Fuji Core) |
| Ingest, lift, export, `result.json` | yes | yes | yes (tiny scene) | yes (Fuji Core) |
| Sensitivity interval | yes | yes | yes | no (coverage not evaluated) |
| Conformal / jackknife+ intervals | yes | yes | no | no |
| Chunked reconstruction (chain, pose graph) | yes | yes | no | no |
| SAM 2 masks | yes | yes | yes (GPU marked test) | no |
| Benchmark harness, Fuji loader and report | yes | yes | yes | yes (Fuji Core only) |
| API, jobs, worker | yes | yes | no | n/a |
| Web app: demo, landing, benchmark and information pages | yes | yes (Playwright, synthetic demo scene) | no (not deployed) | n/a |
| Web app: signed-in flow | yes | yes (mocked API; local API with a fake worker) | no (no real Google sign-in or GPU worker run) | n/a |
| Count-first metrics and error decomposition | yes | yes | yes (Fuji failure-source run) | yes (Fuji Core) |
| Failure-source harness | yes | yes | yes (Fuji, no oracle geometry) | k=10 only |
| Photo-order invariance (v1, v2, sync, v3) | yes | yes (permutation test) | v1, v2, sync: 12 Fuji validation windows, 10 permutations, count range 0, partition unchanged, with merges present (v2 15/93 at k=5/10, sync 4/81; `results/order_invariance_fuji_merging.csv`). v3 not run on validation. **Test windows** (`results/order_invariance_fuji_test.csv`, 16 windows x 10 permutations, fixed recon): v1, v2, sync and v3 all count range 0, partitions unchanged. **VGGT re-run per permutation** (8 windows x 10 permutations, k=5 and 10): not invariant; counts change in 60/64 window-method pairs, median range 0.5 (v3 k=5) to 16 (v1 k=10), max 28; identical-order control reproduces exactly. The claim holds for association only, not end to end | no |

## Known open problems

The real detector + VGGT path counts the tiny scene correctly (5) only with `score_threshold=0.5`
on the single frame the default near-duplicate filter keeps; at the 0.3 default it counts 7 (blue and
green distractors), and with all five views VGGT geometry is too poor to merge (root cause in
`docs/DEVIATIONS.md`, task M2). The synthetic-fixture path counts 5. Do not read the synthetic rows as
evidence about real-model accuracy.

- Fuji-SfM errors are large and gate G3 ("geometry beats Sum and Max") is recommended **not met**
  (`docs/RESULTS_FUJI_ANALYSIS.md`); the owner's decision is open.
- The v3 synthetic result is a component test (generated geometry, not rendered images). With
  baselines tuned on validation and noisy depth, tuned v1 has a lower count MAE than v3 (1.8 vs
  19.1 on 100 test episodes); v3 wins only against untuned defaults (`docs/RESULTS_V3_SYNTH.md`).
- Gate G-A ("engine works": v4 error at k=20 <= k=10 and beats Sum and Max at k>=5 on most scenes) is **not met**. The A2 rerun (`results/pivot_a_v4/`) shows v4 at k=20 worse than at k=10 (MAPE 72.9% vs 47.5%) and no better than Max at k=20, so no "works" claim is made anywhere (README, ONE_PAGER, paper, `web/`).
- Nothing is hosted, and there are no own captures.

## Gates and blockers (2026-12-12 morning)

- **G-A part 1: not met** (v4 MAPE 47.5% at k=10, 72.9% at k=20). **G-A part 2: moot.** **G-B: not measured** (no hosted instance; owner stranger test pending). **G-C: not measured** (no own captures; ingest and gate script ready). Detail: `docs/MORNING_SUMMARY.md`, `docs/GATES.md`.
- Built and tested only against fake workers or local fixtures: `/v1` count API (B1), MCP server (B2), `/status` ops (B3), capture PWA (B4), collections (B5), corrections (B6), live result page (B7), incremental engine (A5; RTX 5070 latency only), NBV in simulation (A7), calibrated ranges on available data (A8), collection estimator (A9). None is real-model-tested on real photos through Modal.
- Own-capture ingest (A13), VLM baseline (A12, free-tier, SparseCount test and FruitNeRF real) and Fuji appendix (A14: gate passes for the west overview, R1 stops at the per-window rotation gate, R5 not run) are in; Fuji cells remain pre-fix.

## Update 2026-12-12 (G6 and G7 closed: v5 negative, failure sources on Synth val)

- **G-A part 1 NOT met.** v5 (`v4_trim_frac 0.25`, pre-registered) ran: k=20 9-scene MAPE 72.9% to 60.0% (P2 met), k=3/5/10 unchanged within a point (P3 met), but apple still rises from 17.0% at k=10 to 101.0% at k=20 (**P1 failed**), so v5 is a negative result and not adopted. **G-A part 2 NOT met** (matched 70 Synth scenes: v4 140.1%, true cameras 125.6%, Max 97.3%). **G-B, G-C not measured.**
- **Failure sources, SparseCount-Synth val (G7):** oracle detections remove 66% of v4's MAE, perturbed-oracle geometry 22%. The detector is the first lever (CountGD++ ablation queued), geometry second (v6 queued). Detail: REPORT "Pivot A v5" and "Failure analysis", GATES "G6 and G7 outcomes".

## Update 2026-12-12 (Z-MORNING-2, E1-E7)

- **G-A part 1 still NOT met, G-A part 2 moot and unscored, G-B and G-C not measured.** E6 diagnosed v4 at k=20 (apple: 90% of duplicates are fragmented multi-view tracks) and pre-registered a v5 candidate (`v4_trim_frac`, default 0 = v4); no v5 run exists.
- Association: **v3 retrained on SparseCount-Synth** (E7): synthetic-tested only, val F1 0.967 vs v2 0.58 / v4 0.60, in-distribution; checkpoint v002 registered, not promoted, not real-model-tested. The v3 Fuji cells above are the old checkpoint.
- Leaderboard: `baseline-vlm` added (E3); scene sets differ across rows. **E4 (all methods on the 79 Synth test scenes) is running, not finished**, so no CountOnce Synth score is committed. **E5 (incremental vs batch) is blocked on the GPU**: harness and test exist, no result, no claim about the A5 "within 1 of batch" contract.
- CI: mypy clean (E1), web e2e green (E2).

## Update 2026-12-12 (Z-MORNING-4: ERR_MOVING_SCENE fix, G2-G5 done, G6 running, G7 queued)

- **G-A part 1 NOT met** (v5 running, P1-P3 not evaluated). **G-A part 2 NOT met** (scored now: v4 131% vs Max 95% / Median 81% on 79 test scenes, k=5). **G-B, G-C not measured.** **G4: real-data evidence negative on both FruitNeRF and Synth test (v3 432% there, about Sum); decision still needs H1.**
- Static-scene check (A4): synthetic-tested for both directions now (static scenes with 0.5-3 deg pose noise never refused; moved objects with exact poses still refused). Real-model behaviour: the poisoned v5 grid showed the old rule refusing 403/583 static runs; the new rule is exercised by the v5 rerun (warn mode).
- Incremental engine (A5): **held-out real result is negative**: drifts above batch by the stale-object count (`results/incremental_vs_batch.csv`).
- `.venv` healthy (numpy 2, pyarrow, pycolmap; torch 2.11+cu128 kept). Detail: `docs/GATES.md` "Z-MORNING-4", `docs/MORNING_SUMMARY.md`.

## Update 2026-12-12 (Z-MORNING-3, G1-G7)

- **G-A part 1 NOT met; G-A part 2 moot, scoring not finalized; G-B and G-C not measured; G4 partial, undecided.** The v5 candidate is running (G6), no result, so P1-P3 are not evaluated.
- **G1 done** (collection robust, vggt autocast test). **G2, G3, G5, G6, G7 `[!]`**: E4 finalize/score not done (run itself exited 70/70), `.venv` still numpy 1.26.4, E5 not run, v5 run in progress, failure-source split not run (no SparseCount adapter). **G4 `[!]`**: v3 (v002) on 144 real trees done and does not beat v2/v4 there; `baseline-v3` on Synth test not submitted.
- Component evidence is unchanged except: v3 is now **held-out-real-tested on FruitNeRF trees** (negative result vs v4 at k=20). Detail: `docs/MORNING_SUMMARY.md`, `docs/GATES.md`.

## Quarantined (`experimental/`, PLAN §28.5)
Not on the reliable path; run with `pytest experimental`. Not in the installed package and not in
the default test run. Bring each back when its tier starts. No claims are made about these.
- `experimental/llm/` LLM router, `experimental/integrations/` MCP server (`countonce-mcp` script
  removed; `mcp` extra kept), `experimental/paper/` paper draft (`make paper`).
- Stayed in the package because `countonce/cli.py` imports them: `sites.py`, `routing.py` (shadow
  routing), `serving/` (cold start). See `docs/DEVIATIONS.md`.
