# Morning summary (2026-12-11, X6 consistency sweep)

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
