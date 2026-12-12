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
