# Morning summary (2026-12-12, Z-MORNING-6: web merged, numbers synced, Sections 4-5, G6/G7 closed)

Branch `overnight/20261211`, committed locally, **nothing pushed or deployed**. `tmux v5run` was never touched and
no GPU job was started. Supersedes the "Web (deferred)" section of Z-MORNING-5 below.

## Gates (unchanged)
| Gate | Status | Evidence |
|---|---|---|
| **G-A part 1** | **NOT met** | v5 ran and **failed P1** (apple 17.0% at k=10, 101.0% at k=20; bound 27.0%). P2 met (k=20 mean 72.9% to 60.0%), P3 met. Negative result, v5 not adopted; k=20 is still above k=10 (60.0% vs 46.8%). See "G6 and G7 closed" below. |
| **G-A part 2** | **NOT met** | Same 70 Synth scenes (`bench/sparsecount/submissions/synth_only_pooled.csv`): v4 140.1%, with true cameras 125.6%, Max 97.3%, Median 79.5% (both under-count). |
| **G-B / G-C** | **NOT measured** | no hosted instance; no own captures. |

## G6 and G7 closed (commits `38903c8`, `cee1903`, `9061a37`)
- **v5 verdict, by the pre-registered rule:** P1 **failed** (apple 17.0% at k=10 vs 101.0% at k=20, bound 27.0%); P2 met (9-scene k=20 mean 60.0% <= 62.9%); P3 met (64.7 / 57.8 / 46.8 <= 68.1 / 60.6 / 50.5). Success needed all three: **negative result, v5 not adopted**, no second candidate under this registration. Every v4-associator run used `trim_frac 0.25` (144/144 sweep runs, 648/648 grid rows), and the baselines match the v4 sweep exactly.
- **G-A part 1: NOT met.** Beyond P1: k=20 (60.0%) is still above k=10 (46.8%). v5 does not beat Sum at k=5 (-4.3 points, CI [-13.0, +5.7]) or k=10 (CI includes 0). Against Max at k=20 the CI [-32.3, +48.4] includes 0. Accepting this outcome is yours.
- **G7 (SparseCount-Synth val, 77 scenes x k 3/5/6, test untouched):** for v4, oracle detections remove 21.9 of 33.1 MAE (66%) and perturbed-oracle geometry 7.3 (22%); for v2, 28.2 and 17.3 of 45.0. Detection is the larger error source. Geometry error shows up as duplicates (13.7 per cell with estimated geometry vs 1.8 with oracle, given oracle detections). The geometry arm is a fixed perturbation, not VGGT.
- **Housekeeping:** the v5 config header is restored verbatim above the selected folds; the pre-registration test accepts selected folds; v5 `before_after.csv`/`cost.csv` and the G7 outputs are whitelisted and committed. REPORT ("Pivot A v5", "Failure analysis / SparseCount-Synth validation split"), paper sections 8 and 15, GATES and STATUS are updated. On the web only the `/research` Next line changed; no displayed metric changes because the engine stays on v4. `audit_claims` ok, paper citations and related tests: 39 passed, 1 strict xfail (v4 apple, unchanged); web gate green; research and info-page e2e: 78 passed.
- **Not committed on purpose:** `docs/assets/pivot_a_v5_where_3d_beats_max.png`. The figure generator labels the v5 panel "CountOnce v4 (LOSO)" and its colour bar covers the k=20 column. The same data is in `results/pivot_a_v5/per_tree.csv`.

## Done in this session
| Commit | What |
|---|---|
| `f87b32f` | Merge `polish/top1-ui` (cinema hero film, dark proof workbench). WebP hero frames committed; `web/public/hero/hero.mp4` stays gitignored. Only conflict: `.gitignore` (kept both sides). |
| `b33b35a` | Web numbers synced to the corrected committed scores. `/benchmark` and `/research` have a matched 70-scene table (v4 140.1% to 125.6% with true cameras, v2 224.5% to 129.8%, Max 97.3%, Median 79.5%, detector P 0.33 / R 0.32, G-A part 2 not met), the same text as REPORT E4, the GATES G2 correction and paper section 8. The limits card adds G-A part 2. The `/research` next-best-view section said "not run"; it now reports the A7 simulation result (0.7 points at k=5, CI [-1.36, +0.03], not demonstrated). `web/content/sparsecount/` had been a day stale (no k=5 test rows); `sync-results.mjs` now also copies `synth_only_pooled.csv`. A unit test pins the four quoted numbers. |
| `09aa3bb` | Reduced motion: the calm still stays the default, plus a small "Play hero motion" pill (shown by CSS only under `prefers-reduced-motion`, so no layout shift) that turns on the scroll film for the tab (sessionStorage) and back to "Show still image". |
| `4d4e4b3` | `/` scope bento: the three tall placeholder cards are now one "Measured, simulation only" card (six domains plus matched MAPE bars) and two compact cards (not measured: real photos beyond fruit; requirement: static scenes). The tree still now puts each photo on its frustum, shades the cloud by depth and haloes the merged apples. |
| `ae38469` | Console: the `/figures/k20_diagnosis.png` "preloaded but not used" warning on `/` came from Next prefetching `/research`, whose eager `<img>` became a preload hint. The figure is now lazy. The same thing happened on `/research` with the 12 `/how-it-works` thumbnails, also fixed. |
| `d058980` | **Section 5, item 1:** `scripts/audit_claims.py` (and `tests/test_claims_audit.py`) fails when `web/content/sparsecount/*` differs from `bench/sparsecount/submissions/*`. A Vercel build rooted at `web/` reads only those copies, and that drift is how the site fell behind the report. |
| `22ddf64` | Review fixes: true-camera controls (70 scenes) are kept out of the leaderboard ranking, where they sat just above v4 (79 scenes), the comparison GATES withdrew. NBV wording "lower error", not "beats". |
| `031eb74` | e2e: 8 leaderboard rows, matched numbers, scope bars, motion opt-in round trip, no unused prefetch preloads. |
| `4cd4afa` | Scope bars as a list (axe flagged the nested `<dl>`). |
| `82e677a` | WebGL label-overlap e2e test gets 90 s (it ran out of time on phone, it was not failing). |

Section 5 item 2 was skipped: nothing else lifted the project enough to justify a commit.

## Verification (final state)
- `cd web && npm run lint && npm run typecheck && npm test && npm run build`: lint and typecheck clean, 15 files / 106 unit tests passed, build ok (`check-no-todo` clean).
- Full Playwright suite (desktop + phone projects): **205 passed, 0 failed, 7 skipped** (19.9 min, final commit `82e677a`). The skips are per-project by design (desktop-only or phone-only tests, plus the once-only preload check). The run before that found 7 failures: 6 were an axe `definition-list` violation in the new scope bars (fixed in `4cd4afa`), and 1 was the WebGL label-overlap test overrunning 30 s on the phone profile while every assertion passed (given 90 s in `82e677a`).
- `python scripts/audit_claims.py`: ok. `pytest -m "not slow and not gpu" tests/test_paper_citations.py tests/test_claims_audit.py`: 5 passed.
- Read-only review subagent on the merged state: no wrong numbers. All web SparseCount, NBV and G-A figures match the CSVs, REPORT, GATES and the paper, and the web copies are byte-identical. Its leaderboard-ranking finding and wording nits were fixed in `22ddf64`. Open items are below.

## Left open (your call)
1. ~~v5 config header~~: restored and committed (`38903c8`).
2. About 18 MB of QA PNGs came in with the merge (`docs/design-refs/cinema-2026-12-12/`). Keep them, move them to LFS, or drop them in a follow-up commit. Removing them from history would mean a rewrite, so ask first.
3. A reduced-motion visitor who opted in and reloads sees the still for one frame before the runway grows (the server always renders the still). Accepted for this rare path; a `<head>` inline script would remove it.
4. `web/package.json` has `"engines": {"node": ">=20"}`. Vercel picks the newest matching major (26.x), so deploys do not fail, but the major floats. Pin `"24.x"` or `"26.x"` if you want reproducible builds. Local Node is 20.20, which Vercel no longer offers.
5. `web/AGENTS.md` is generated by `next dev` (Next 16.4) and left untracked, as in `~/countonce-ui`.

## Overnight GPU queue (ready: GPU idle, lock free, `.venv-sota` present, v5run/g7run gone)
```
tmux new-session -d -s gpuq 'bash scripts/queue_gpu_ablations.sh'
tail -f logs/gpu_ablations.log
```
It waits 5 minutes (a leftover from the g7run hand-off), then runs: SOTA smoke, v6 full LOSO (about 20 h), CountGD++ val, MapAnything, single-switch v6 arms. The v6 arms run `select` on a copy of each config, so the pre-registrations stay byte-identical. Given G7, CountGD++ is the better-supported lever.

## Deploy (owner, when ready; nothing is pushed)
```
cd web && npm ci && npm run lint && npm run typecheck && npm test && npm run build
npx vercel@latest link
npx vercel@latest deploy
npx vercel@latest deploy --prod
```
Vercel project root: `web/`. Before deploying after any new scores land, run `npm run sync:results` in `web/`; `python scripts/audit_claims.py` fails if you forget.

---

# Morning summary (2026-12-12, Z-MORNING-5: top-1% pass, CPU only while v5 runs)

Branch `overnight/20261211`, committed locally, **nothing pushed or deployed**. `tmux v5run` was never touched;
no GPU job was started. Live checklist: [TOP1_PROGRESS](archive/TOP1_PROGRESS.md). Supersedes Z-MORNING-4 below where they differ.

## Gates (unchanged by tonight's work)
| Gate | Status | Evidence |
|---|---|---|
| **G-A part 1** | **NOT met** | v4 47.5% at k=10, 72.9% at k=20; v5 rerun still running (P1-P3 not evaluated). |
| **G-A part 2** | **NOT met** | 79 test scenes, k=5: v4 131% vs Max 95% / Median 81%, frozen v3 432%. Same 70 Synth scenes: v4 140%, with true cameras 126%, still above Max 97% (`synth_only_pooled.csv`). |
| **G-B / G-C** | **NOT measured** | no hosted instance; no own captures (runbook ready). |

## What was built tonight (all CPU-tested, nothing run on real data)
- **Audit**: `docs/ARCHITECTURE_AUDIT.md`. Weakest link: open-loop geometry, where feed-forward cameras are
  treated as exact under fixed reprojection gates, plus freeze/prune list (nothing deleted).
- **v6 association** (`countonce/merge/v6.py`, `robust.py`, `assoc: v6`, default off): robust per-camera
  refinement, truncated-Rayleigh noise gate, MSAC track check, identifiable-only motion flags. Synthetic rig
  (`results/v6_synthetic/summary.csv`): removes 80-86% of v4's duplicates at 1 deg pose noise, only 21-45% at
  2.4 deg, where the count still grows with k. A candidate, not a fix.
- **CountGD++** detector (`countgdpp`, MIT) and **MapAnything** backbone (`mapanything`, Apache checkpoint),
  CPU-tested with fakes. The text-only negative call path is unverified until the GPU smoke test.
- **Pre-registered ablations** `docs/ABLATIONS_V6.md` + one queued runner; `bench/own_capture.py` +
  `docs/CAPTURE_DAY_RUNBOOK.md` for G-C.
- **Systems**: `fcntl.flock` GPU lock (`python -m countonce.gpu_lock status`), atomic result/CSV writes, one
  writer per sweep CSV, `make doctor`, filtered `make test`, test-guard 10x faster, gitignored Stop hook
  (`.claude/settings.local.json`: ruff + citation drift).
- **Positioning**: paper §8 synced with the committed Synth scores (it still said none existed), new §15 vs
  FruitNeRF++, MapAnything, CountGD++, VGGT-Omega; REPORT and RELATED_WORK §2b; STATUS rows.
- Tests: full filtered suite 1574 passed, 0 failed; ruff, mypy, audit_claims, paper citations clean.

## Queued GPU work (starts itself after v5run, then g7run, exit)
```
bash scripts/setup_sota_env.sh
tmux new-session -d -s gpuq 'bash scripts/queue_gpu_ablations.sh'
tail -f logs/gpu_ablations.log
```
Order: SOTA smoke, v6 full LOSO (about 20 h), CountGD++ val, MapAnything, then single-switch v6 arms. If the
setup script is not run, the queue skips the SOTA steps and runs the v6 arms only. `.venv` must not be
re-synced with uv while v5 runs (the chain re-imports the working tree).

## Web (deferred, not done tonight)
The UI session in `~/countonce-ui` (`polish/top1-ui`) still has 63 uncommitted `web/` files and was editing at
16:34, so `web/` was left alone per your choice. Before any deploy: pin Node in `web/package.json`
(`"engines": {"node": "22.x || 24.x"}`; Node 20 deployments fail on Vercel since 2026-10-01), then:
```
cd web && npm ci && npm run lint && npm run typecheck && npm test && npm run build
npx vercel@latest link
npx vercel@latest deploy
npx vercel@latest deploy --prod
```

## Owner decisions waiting
1. Prune list in ARCHITECTURE_AUDIT §4 (`jobs.db`, 90 superseded QA PNGs, stale TASKS_LANE files, UI_BRIEF copy).
2. Whether long sweeps should run from a detached worktree at a fixed commit from now on (recommended).
3. Capture day: fill `configs/capture_scenes.yaml` and the error target in `docs/INTERVIEWS.md` first.

---

# Morning summary (2026-12-12, Z-MORNING-4 refresh: moving-scene fix, G2-G7)

Branch `overnight/20261211`, everything committed locally, **nothing pushed or deployed**. `web/` untouched (UI session works in `~/countonce-ui`). This section supersedes the gate table and blocker list below where they differ. Related: `docs/STATUS.md`, `docs/GATES.md` "Z-MORNING-4", `docs/archive/TOP_1_PERCENT_ROADMAP.md`.

## Gates (exact status at Z-MORNING-4)
| Gate | Status | Evidence |
|---|---|---|
| **G-A part 1** | **NOT met** | v4 47.5% at k=10, 72.9% at k=20. Clean v5 rerun **running** in `tmux v5run` (started 15:22, about 18 h at the measured 0.6 rows/min), P1-P3 not evaluated. |
| **G-A part 2** | **NOT met** (scored) | 79/79 test scenes at k=5: countonce-v4 131% [101, 164] vs Max 95%, Median 81%; v4 with true cameras 126%, so the detector dominates on Synth. `bench/sparsecount/submissions/scores.csv`. |
| **G-B / G-C** | **NOT measured** | unchanged: no hosted instance, no own captures. |
| **G4** | **Evidence negative, not decided** | frozen v3: worse than v4 on real trees (F7) and 432% on Synth test, about Sum. Decision needs H1. |

## What changed
- **ERR_MOVING_SCENE false positives fixed.** The old A4 rule counted pose-noise refusals as motion: 403 of 583 static runs refused. Refusal now needs a pose-consistent static majority; v5 runs `static_check: warn` like v4. Poisoned v5 data wiped. DEVIATIONS "G6".
- **G2** E4 scored (above). **G3** `.venv` healthy: filtered pytest 1527 pass, 0 env failures. **G5** E5: incremental = batch + stale objects in 36/36 rows (+118/+222/+166 at k=12); A5's criterion fails on real trees. **G4** v3 row added. **G7** adapter + CPU test committed; the run is chained to start when `v5run` exits.
- Phase 1-2: zero-token scout (`scripts/scout_intel.py`, `docs/intel/`), `docs/archive/TOP_1_PERCENT_ROADMAP.md` (5 falsifiable G-A upgrades, 5 product upgrades, web cut list; copy in `~/countonce-ui/docs/UI_BRIEF.md`).

## Next (no owner needed)
1. When `logs/v5_run.log` ends with `V5_PIPELINE_DONE`: apply P1-P3 only (thresholds in GATES Z-MORNING-4), commit `results/v5/` and `results/pivot_a_v5/` whitelisted files, REPORT "v5 (trim)".
2. When `logs/g7_failure_sources.log` ends with `EXIT 0`: whitelist and commit `results/failure_sources_sparsecount*`, add a REPORT section (perturbed-oracle geometry caveat).
3. Then roadmap #1 (noise-calibrated gate) and #3 (k stopping rule, CPU only), each pre-registered first.

## Owner-only checklist
Unchanged from Z-MORNING-3 below (capture day H1, interviews, Modal and Vercel credentials, G-B test, Fuji A14 decision, accept or override G-A, pre-push audit, keys and files, demo video). New: decide whether the leaderboard should headline k=5 on all 79 test scenes (now) or keep a FruitNeRF-only k=10 view.

---

# Morning summary (2026-12-12, Z-MORNING-3 refresh: G1-G7)

Branch `overnight/20261211`, everything committed locally, **nothing pushed or deployed**. Related: `docs/STATUS.md`, `docs/GATES.md`. The Z-MORNING-2 and earlier summaries follow unchanged; this section supersedes their gate tables and blocker lists where they differ.

## Gates (exact status at Z-MORNING-3)
| Gate | Status | Evidence |
|---|---|---|
| **G-A part 1** | **NOT met** | v4 MAPE 47.5% at k=10, 72.9% at k=20. The v5 candidate (`v4_trim_frac 0.25`) is **running (G6), no result**, so P1-P3 are not evaluated. At last count `results/v5/loso_grid.csv` had 356 rows, 91 ok and 265 error, most errors `ERR_MOVING_SCENE` on synthetic lemon; unreviewed, not interpreted. |
| **G-A part 2** (SparseCount-Synth test) | **Moot, scoring not finalized** | `e4run` has exited (70/70 scenes, log `done [6720, 0, 0]`), but G2 (rename to `runs.csv`, submit, score, REPORT table, DEVIATIONS line for k in {3,5,6}) was **not done**. No committed CountOnce test score. |
| **G-B** | **NOT measured** | No hosted instance, no real Modal run. |
| **G-C** | **NOT measured** | Zero own captures. |
| **G4** (matcher) | **Partial, not decided** | Real-tree half done: v3 (v002, frozen) on 144 FruitNeRF runs, 0 errored; it does **not** beat v2/v4 on real trees (within 0.13 MAPE of v2 at every k; better than v4 only at k=3, -0.096; worse at k=20, +1.14 [0.58, 1.73]). Synth in-distribution advantage (E7) does not transfer. `baseline-v3` on the Synth test split not submitted. Decision needs capture day H1. |

## G1-G7 outcomes
- **G1 [x]** Collection robust: `importorskip(..., exc_type=ImportError)` in the pyarrow test modules; new `tests/test_vggt_autocast.py`. Filtered pytest 1491 pass, 7 fail, 30 skip, all environment-caused. ruff clean.
- **G2 [!]** Not done. `e4run` was alive at 68/70 when tried and had exited by G5; nothing re-queued it. E4 stays `[!]`: finalize, submit, score.
- **G3 [!]** `.venv` not re-synced (`e4run` alive when tried). Still numpy 1.26.4. Command in GATES F1.
- **G4 [!]** Half done (above). `baseline-v3` on test blocked on G2.
- **G5 [!]** E5 not run. GPU idle by then but G2 and G3 undone, and G5 needs G3. No numbers.
- **G6 [!]** v5 run **in progress** in `tmux v5run` (pid 1079526, `bench.v4_loso run`, step 1 of 5 of the E6 pipeline). No P1-P3 evaluation, no REPORT "v5 (trim)" section.
- **G7 [!]** Not run: G6 still running, and no SparseCount `SceneBundle` builder exists in `bench/failure_sources.py` (needs `sparsecount_bundle` plus a 2-scene CPU test first).

## Every `[!]` and why
- **B1, B2, B3**: no Modal credentials / VLM key / `VERCEL_TOKEN`. **A13**: waiting on capture day. **A14 / R1**: Fuji stops at the per-window rotation gate (R5 not run).
- **E4 / G2**: scoring not finalized (see above). **E5 / G5**: not run, blocked on G2 -> G3. **F7 / G4**: `baseline-v3` on test not submitted. **G3**: `.venv` re-sync not done. **G6**: v5 run unfinished. **G7**: waits on G6 and an adapter.
- Bookkeeping: F3, F5, F6 were ticked `[x]` on a status line only; they are really the same work as G2, G5, G6.

## Test state
- ruff check clean. Filtered pytest on the stale `.venv` (numpy 1.26.4): only environment failures (pyarrow in `test_admin`, `test_drift` x2, `test_release`; `test_env_consistency`; `test_mypy_clean`). Validated 0 failures in F1's scratch venv. Fix = G3.

## Order for the next session (no owner needed)
1. Let `tmux v5run` finish (`tmux ls`, `tail logs/v5_run.log`), then apply P1-P3 only (G6 steps in GATES E6).
2. G2: finalize E4 (GPU is free of `e4run`). 3. G3: re-sync `.venv` with the F1 command. 4. G5: run E5. 5. G4: `baseline-v3`. 6. G7: write the adapter, then run on val.
Note: `results/v5/loso_grid.csv` shows as modified in git while `v5run` writes it; commit it only after the run exits.

## Owner-only checklist (25th audit)
1. **Capture day H1** (>= 25 scenes, >= 4 domains, >= 3 zero-target): unblocks G-C, A13, P1-P5, the real part of G4.
2. **Interviews H3, professor meeting H4**: gives the G-C error target.
3. **Modal credentials and spend cap**, then `VERCEL_TOKEN` and deploys; **G-B stranger test**.
4. **Fuji A14 decision** (drop k=5 or fix the GT camera convention; do not loosen the 10 deg gate).
5. **Accept or override G-A part 1** after the v5 result.
6. **Pre-push**: history decision on `.claude/`, secret scan, install gitleaks.
7. Keys and files: VLM/Claude key for B2, privacy model file, FruitNeRF `fruits.obj` extract, gated downloads (VGGT-Omega, CountGD++), keep-or-delete `docs/design-refs/qa-2026-12-12/` and `./jobs.db`, 2-minute demo video.
8. Optional: run the `.venv` re-sync yourself (F1 command) once no job uses `.venv`.

---

# Morning summary (2026-12-12, Z-MORNING-2 refresh: E1-E7)

Branch `overnight/20261211`, everything committed locally, **nothing pushed or deployed**. Related: `docs/STATUS.md`, `docs/GATES.md`. The earlier Z-MORNING summary follows below unchanged; this section supersedes its gate table and blocker list where they differ.

## Gates (exact status, unchanged by E1-E7)
| Gate | Status | Evidence |
|---|---|---|
| **G-A part 1** | **NOT met** | v4 MAPE 47.5% at k=10, 72.9% at k=20. E6 diagnosed it (below) and pre-registered a v5 candidate, but **no v5 run exists**, so nothing changes. |
| **G-A part 2** (SparseCount-Synth test) | **Moot, and unscored** | E4 is still running; no committed CountOnce score covers the 79 test scenes (`n_scored 9 / n_expected_test 79`). |
| **G-B** | **NOT measured** | No hosted instance, no real Modal run. |
| **G-C** | **NOT measured** | Zero own captures. |
| G4 (matcher), synthetic part only | v3 beats v2/v4 on SparseCount-Synth **val**, in-distribution | Real-data part waits on capture day H1; the earlier Fuji recommendation (not met) stands. |

## E1-E7 outcomes
- **E1 [x]** CI mypy green (`mypy` 218 files, `mypy countonce` 122, 0 errors); lane files resynced.
- **E2 [x]** Full Playwright suite: 172 pass, 4 skipped by design, 0 fail. The 4 failures were stale assertions, updated; no tests deleted.
- **E3 [x]** `baseline-vlm` leaderboard row (gemini-3.5-flash-lite, 2026-12-12; 73/73 answered). It ranks above countonce-v4 (MAPE 42.1 vs 47.5) but on a different scene set (mostly Synth vs 9 FruitNeRF), so it is **not** a CountOnce-vs-VLM comparison.
- **E4 [!] in progress, not done.** Detector config frozen and committed before touching test (a `dedup_threshold 0` amendment was committed before any test count was read). The run is still going in `tmux e4run` (resumable; `results/sparsecount_synth/runs.csv.partial`, 1518 run files at 08:10). No committed submission covers the 79 test scenes, so DONE WHEN is not met: no REPORT table, no G-A part 2 note. Do not start a second GPU job while it runs.
- **E5 [!] blocked, not run.** GPU held by E4 and nothing is cached (0/12 prefix reconstructions, 0/25 detections per tree); VGGT has no CPU path. Harness `bench/incremental_vs_batch.py` and `tests/test_incremental_vs_batch.py` are ready. **No numbers; root cause not established**; three unverified hypotheses are in GATES. Run `python -m bench.incremental_vs_batch` once `tmux ls` shows no `e4run`.
- **E6 [x]** (diagnosis only) v4 at k=20 on apple: 90% of duplicates (630.5 of 698.3) come from fragmented multi-view tracks, 10% from the single-view fallback; 75% of union attempts are refused by the reprojection check at k=20 (19% at k=3). Apple only; causal link untested. v5 `trim_frac` flag (default 0 = v4) and decision rule P1-P3 pre-registered before any run. **The v5 rerun is queued (GPU), not done.**
- **E7 [x]** CountOnce-Match v3 retrained on SparseCount-Synth train, 3 seeds, val only (test never read): assoc F1 0.967 vs v2 0.58 / v4 0.60; count error 4.6 vs 41.5 / 22.7; CIs non-overlapping. In-distribution synthetic only. Checkpoint v002 registered, not promoted. Trained on CPU.

## New `[!]` since Z-MORNING
- **E4** (running) and **E5** (blocked on GPU). Order once the GPU is free: finish E4, then E5, then the v5 rerun.

## Test state
- Filtered pytest at E7: 1479 pass, 8 fail, 3 files uncollectable, mostly from an earlier `uv run` that re-synced `.venv` to numpy 1.26.4 (pyarrow breaks). Fix: restore numpy 2 in `.venv` when E4 is idle; do not use `uv run` here. Other failures: `test_uncertainty`, release tests. Exact counts at this refresh: 1480 pass, 7 fail, 1 error (test_zero_target setup), 3 files uncollectable, ruff clean.

## Added owner step
0. Let `e4run` finish (`tmux ls`), commit the E4 submissions, then run E5 and the v5 rerun; restore numpy 2 in `.venv`. Items 1-7 below are unchanged.

---

# Morning summary (2026-12-12, Z-MORNING)

Branch `overnight/20261211`, everything committed locally, **nothing pushed or deployed**. Related: `docs/STATUS.md`, `docs/GATES.md`.

## Gates (exact status)
| Gate | Status | Evidence |
|---|---|---|
| **G-A part 1** (engine works) | **NOT met** | v4 MAPE 47.5% at k=10 but 72.9% at k=20 (needs k=20 <= k=10); only 5 of 9 scenes improve; v4 beats Max at k=3/5/10 but not k=20, and does not beat Sum at k=5 (2 of 9 scenes). `results/pivot_a_v4/`, `docs/GATES.md` "G-A part 1". |
| **G-A part 2** (SparseCount-Synth test) | **Moot** | Depends on part 1. "Works" claims stay locked everywhere; wording is descriptive. You may override. |
| **G-B** (product works: stranger test under 3 min phone-to-count, result under 3 s on phone) | **NOT measured** | Needs your own run. Product code is built and tested against fake workers (B1 to B7, B12, B14, B15); no hosted instance, no real Modal run. |
| **G-C** (useful: >=25 own scenes, >=4 domains, >=3 zero-target, within your error target, nominal range coverage, >=2 real users) | **NOT measured** | Ingest, split freezing and the `gate` report are ready (A13); there are zero own captures, no interviews, no error target. |

## Completed this run (all `[x]` in `TASKS_OVERNIGHT.md`)
- Phase 0: X0 to X6 (viewer fix merged, result files, oracle panel, prompt audit, licences, consistency sweep).
- Lane A: A1 (v4), A2/C1/D2 (Pivot A v4, finished, G-A negative), A2b/C3 (paper and one-pager refresh), C4 (static-scene check), C5 (per-object uncertainty), C6 (exemplar path), C7 (collection estimator), C8 (SparseCount-Synth), D3 (per-domain P/R), D4 (SparseCount package), D5 (incremental engine), D6 (NBV in simulation), D7 (calibrated ranges on available data), D8 (reproduce targets), A12 (free-tier VLM baseline), A13 (own-capture ingest, waiting on data), A14 (Fuji appendix, negative), A15 (paper v3).
- Lane B: B8 to B11, B13 (viewer, method bar, research page, landing, posters), B16 and B16-final (visual QA: 11 pages x 2 viewports clean, Lighthouse >= 90), B1 to B7, B12, B14, B15 (API, MCP, ops, capture PWA, collections, corrections, live result page, gallery, leaderboard, developers page).
- Hygiene: C2, D1 (CI format, orchestrator `git add -u`, `*.db` ignored, lane files).
- Lane files `TASKS_LANE_A.md` and `TASKS_LANE_B.md` still show some of these unticked; `TASKS_OVERNIGHT.md` is the source of truth.

## `[!]` blockers and why
- **B1** real Modal run on a FruitNeRF tree: no Modal credentials (`modal` not installed, no `~/.modal.toml`). Also blocks the A5 L4 latency column.
- **B2** live VLM-vs-tool comparison and Claude Desktop recording: needs a VLM key, a deployed worker, and a desktop session.
- **B3** real Vercel and Modal deploys: no `VERCEL_TOKEN`, no Modal credentials; spend rates are still placeholders; no alert transport wired.
- **A13** own-capture ingest: code ready, waiting on capture day.
- **A14 / R1** Fuji: west-overview gate now passes, but R1 stops at the per-window rotation gate (6 of 12 training windows over 10 deg); R5 not run. Fuji stays an appendix.
- Also open: `test_mypy_clean` fails (pre-existing); gitleaks not installed; SparseCount full render and its CountOnce scores are not committed, so no CountOnce-vs-VLM claim is made.

## Your prioritized checklist (owner-only)
1. **Capture day (H1)**: >= 25 scenes, >= 4 domains, >= 3 zero-target, hand counts. Then `scripts/ingest_captures.py`, `capture_splits.py freeze`, run methods, `capture_splits.py gate`. Unblocks G-C, A8 on real data.
2. **Decide G-A**: accept "not met" (recommended) or override. Decide on Fuji: drop k=5 or fix the GT camera-orientation convention (do not loosen the 10 deg gate).
3. **Modal setup**: `modal setup && modal deploy deploy/modal_worker.py`, set a spend cap, measure one real job, replace the placeholder spend rates. Unblocks B1, B2, B3, A5 L4.
4. **Run the G-B stranger test** once a worker is deployed.
5. **Interviews (H3) and professor meeting (H4)**: gives the G-C error target (`docs/INTERVIEWS.md`).
6. **Before pushing**: decide on `.claude/` in history, run the secret scan below, install gitleaks, then push and deploy (steps below).
7. Smaller: `VERCEL_TOKEN`, free-tier VLM keys in env only (A12 reruns), privacy model file (`COUNTONCE_PRIVACY_MODEL`), full FruitNeRF extract with `fruits.obj` (SC1), keep or `git rm -r` `docs/design-refs/qa-2026-12-12/`, delete or keep `./jobs.db`.

---

## Earlier: 2026-12-11, X6 consistency sweep

Branch `overnight/20261211`, committed locally, not pushed. X6 audited README, STATUS, REPORT, ONE_PAGER,
paper and `web/` against the committed CSVs (`scripts/audit_claims.py` passes; `finding.json` sentence is
identical in README, REPORT, ONE_PAGER, paper and `web/content`).
- Gate G-A is not met, so removed "works"-style wording: site meta description and landing hero now say
  "tries to" and "research prototype, not yet accurate on real photos".
- Fuji labelled pre-fix everywhere: README section is now "Appendix: pre-fix results ... (superseded)";
  STATUS states every Fuji cell is pre-fix and that G-A is not met; web already shows `PreFixNotice`.
- `web/content/benchmark/benchmark_summary.csv` re-synced from `results/benchmark_summary.csv`
  (values were identical; only commit/timestamp provenance columns differed).
- Still open: SC3 grid and A2 (v4 rerun), Fuji R1 to R5, the items below from 2026-12-10.

---

## Earlier: 2026-12-10

Branch `overnight/20261210`, all work committed locally. Nothing has been pushed or deployed.
Finished tasks F1 to F5 (Pivot A finding, Fuji status, Vercel readiness, safety audit, one-pager).
Read first: [ONE_PAGER.md](ONE_PAGER.md), [PRE_PUSH_AUDIT.md](PRE_PUSH_AUDIT.md).

## Before you push: decide on history
`.claude/` files (hooks, settings, skills) exist in earlier commits. Either accept that, or push a
cleaned copy (rewriting history needs your explicit decision). Also run a history secret scan:

```bash
cd ~/countonce
git log -p --all | grep -iE "hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{30}|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY" | head
git ls-files CLAUDE.md .claude          # both should print nothing
```

## Push
```bash
cd ~/countonce
git status                              # expect clean
.venv/bin/ruff check . && .venv/bin/pytest -m "not slow and not gpu" -q
git push -u origin overnight/20261210   # push the branch
```
Then open a PR into `main` on GitHub (CI runs there), review, and merge. To publish `main` directly:
`git checkout main && git merge --no-ff overnight/20261210 && git push origin main`.

## Deploy the site to Vercel
Only the site (`web/`) is needed for the public demo; the API and GPU worker are not required.
```bash
cd ~/countonce/web
npm i -g vercel@latest
vercel login
vercel link                             # create project "countonce", root directory web/
vercel env add COUNTONCE_PUBLIC_URL production   # e.g. https://countonce.vercel.app (no trailing slash)
vercel deploy --prod --yes
```
- Leave `NEXT_PUBLIC_WORKER_URL` and `NEXT_PUBLIC_UPLOADS_ENABLED` unset so `/new` shows "coming soon".
- If `COUNTONCE_PUBLIC_URL` was set after the first deploy, redeploy so share previews use absolute URLs.
- Alternative: `scripts/deploy_vercel.sh` (production when `VERCEL_TOKEN` is set, else a temporary preview).
- Check: `/`, `/research`, `/benchmark`, `/demo/tiny`, `/about` (FruitNeRF credit), `/new` (coming soon).
- Paste the final URL into `docs/DEPLOY_URL.txt`, `README.md` ("Live demo") and `docs/ONE_PAGER.md`, then commit.

Full variable list and the API/worker setup: [DEPLOY.md](DEPLOY.md).

## Still open
- Fuji R1 to R5: the west overview fails the alignment gate; R2 to R4 CSVs do not exist ([REPORT.md](REPORT.md), "R1 readiness").
- Fuji numbers stay labelled pre-fix until then.
- Fig. 8 FruitNeRF reference counts need a human read of PDF p.7.
- e2e browser tests were not run (no browser in the overnight sessions); `gitleaks` is not installed.

- X0: viewer orientation fix (sceneFrame upright scenes, one-row toolbar, "Pick one of N") implemented directly; merged to main.
- Evidence: web lint/typecheck/test/build green, ruff clean, pytest 1301 passed (flaky test_zero_target teardown error).
- Next: X1.
