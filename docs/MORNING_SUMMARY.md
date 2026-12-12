# Morning summary (2026-12-12, Z-MORNING-2 refresh: E1-E7)

Branch `overnight/20261211`, everything committed locally, **nothing pushed or deployed**. Related: [[HANDOFF]] [[DECISIONS]], `docs/STATUS.md`, `docs/GATES.md`. The earlier Z-MORNING summary follows below unchanged; this section supersedes its gate table and blocker list where they differ.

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

Branch `overnight/20261211`, everything committed locally, **nothing pushed or deployed**. Related: [[HANDOFF]] [[DECISIONS]], `docs/STATUS.md`, `docs/GATES.md`.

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
