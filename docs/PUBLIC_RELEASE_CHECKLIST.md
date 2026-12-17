# Public release checklist (owner)

Go through this in order before making the repository public. Each step has a command and a
pass condition. Nothing here has been run for the release itself, except the first-pass checks
marked **checked 2026-12-13** (run at `e6b593c` on `feat/portfolio-hf`, read-only). Related:
[PRE_PUSH_AUDIT](PRE_PUSH_AUDIT.md), [DATASETS](DATASETS.md), [MODEL_CARD](MODEL_CARD.md),
[GATES](GATES.md).

## 1. Secret scan (working tree and full history)

```bash
gitleaks detect --source . --log-opts="--all" --redact -v      # history, every branch
gitleaks dir . --redact                                        # working tree, including untracked
git log --all -p | grep -nE "hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY|modal_token|VERCEL_TOKEN=[^$ ]" | head
```

Pass: zero findings, or each finding shown to be a placeholder. gitleaks was not installed when
`docs/PRE_PUSH_AUDIT.md` was written (row 3: NOT RUN). If a real secret is found, **rotate it
first**: removing it from history does not un-leak it.

## 2. No Fuji-SfM images or Fuji-derived per-apple ground truth are tracked

Fuji-SfM is used under CC BY-NC-SA 4.0 (the stricter of its two stated licences, see `docs/DATASETS.md`).
Images and per-apple GT must never be published.

```bash
git ls-files | grep -iE "\.(jpe?g|png|webp|tif)$" | grep -i fuji              # expect nothing
git log --all --format= --name-only | sort -u | grep -iE "fuji.*\.(jpe?g|png|txt|npz|rar|ply)$|Tree[0-9]+-annotations"   # expect nothing
git grep -lE "GroundTruth-3D_apples|annotations_[0-9]{6}" -- . ':!web/node_modules'   # inspect each hit
```

- **checked 2026-12-13:** no tracked image file has "fuji" in its path. No path in any branch's
  history matches the image or annotation patterns above; the only `.jpg` files in history are
  FruitNeRF and tiny-scene thumbnails under `web/public/demo/`. This is a **filename** check, not a
  content check.
- Still to do by hand: the grep hits are `bench/datasets/fuji_sfm.py`, `docs/DATASETS.md`,
  `docs/DEVIATIONS.md`, `tests/test_dataset_validate.py` and `tests/test_fuji_gt_matching.py`.
  Confirm the two tests use synthetic fixtures, not copied GT rows. Also confirm that the tracked
  Fuji result CSVs (`results/order_invariance_fuji*.csv`, `results/assoc_decision_fuji_val.csv`)
  hold only per-window counts, not apple coordinates.

## 3. Licence audit

```bash
.venv/bin/pytest -q tests/test_licence_audit.py
grep -n "CC BY-NC\|non-commercial\|Noncommercial" docs/MODEL_CARD.md README.md
cd web && npx --yes license-checker --production --summary && cd ..
```

Pass when all of these hold:

- Code is GPL-3.0-only (`LICENSE`, `CITATION.cff`, `pyproject.toml`).
- VGGT-1B (CC BY-NC 4.0) is named as non-commercial in the README, `docs/MODEL_CARD.md` and `/about`.
- FruitNeRF images carry the Meyer, Gilson, Schmid, Stamminger CC BY 4.0 credit wherever they
  appear: workbench, README caption, `space/`.
- Fonts ship their OFL texts (`web/src/app/fonts/`).
- No web dependency is GPL or AGPL without a decision recorded. FruitNeRF's *code* is GPL-3.0 and
  is not vendored.
- `docs/DATASETS.md` has no `TODO: verify` left for any dataset whose files or derived numbers
  ship in the repo.
- The code ported from the author's VGGT benchmark repository (credited in `docs/USAGE.md`) is
  yours to license.

## 4. History rewrite decision (`.claude/` and old `docs/design-refs/` blobs)

**checked 2026-12-13:** history still contains `.claude/` files (`.claude/settings.json`,
`.claude/hooks/*.py`, `.claude/skills/frontend-design/*`), and about 495 distinct
`docs/design-refs/` paths, most of them removed from the tree in `e6b593c`.

```bash
git rev-list --objects --all | grep -E " (\.claude/|docs/design-refs/)" | wc -l
git rev-list --objects --all | git cat-file --batch-check='%(objecttype) %(objectname) %(objectsize) %(rest)' \
  | awk '$1=="blob" && ($4 ~ /^\.claude\// || $4 ~ /^docs\/design-refs\//) {s+=$3} END {print s/1e6 " MB"}'
git log --all -p -- .claude/ | grep -nE "token|secret|key|password" | head      # anything sensitive in them?
```

Decide one of these, and write the decision in `docs/GATES.md`:

- **Keep history (default).** Fine if `.claude/` holds no secrets or private paths and the
  design-ref blobs are only size. Nothing to do.
- **Rewrite before the first public push** with `git filter-repo --path .claude/ --path
  docs/design-refs/qa-2026-12-11/ ... --invert-paths` on a fresh mirror clone. Every commit hash
  changes: tags, open branches and worktrees (`~/countonce-*`) must be recreated. This needs your
  explicit go-ahead; no agent does it. Doing it before anything is public costs the least.

## 5. CI green

```bash
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/pytest -m "not slow and not gpu" -q
cd web && npm run lint && npm run typecheck && npm test && npm run build && cd ..
gh run list --branch main --limit 5                                # after the push
```

**Known blocker (checked 2026-12-13):** on a clean checkout, two CPU tests fail because
`docs/REPORT.md` and `docs/paper/paper.md` cite result files that exist only as ignored local files
in `~/countonce`: `tests/test_claims_audit.py::test_report_claims_trace_to_csv` and
`tests/test_paper_citations.py::test_paper_points_at_existing_results`. CI checks out clean, so it
will fail the same way. The paths are `results/bench.csv`,
`results/bench_synth_assoc_v3_capped.csv`, `results/calibration/coverage.csv`,
`results/detector_limited/{recall_rule,variants}.csv`,
`results/failure_sources_fuji{.json,_rows.csv}`, `results/synth_component_summary.csv`,
`results/v3_capped_synth_eval.csv` (REPORT) and `results/fuji_tune4_s0.2_k0.3.csv` (paper only). Fix: whitelist and commit them in `.gitignore` (check first
that none holds Fuji per-apple GT, per step 2), or rewrite those claims. Also listed in
`docs/GATES.md` as pre-existing e2e failures: `info-pages` how-it-works and `pivot-research` home
poster. Re-check them.

## 6. Tag `v0.1`

```bash
git switch main && git pull --ff-only
git tag -a v0.1 -m "CountOnce v0.1: research prototype; G-A not met (see docs/GATES.md)"
git push origin v0.1
```

`CITATION.cff` says `version: "0.1.0"`. Either tag `v0.1.0` to match, or set the CFF version to
`0.1` in the same commit.

## 7. Make the repository public and flip the site flag

1. GitHub: Settings → General → Change visibility → Public. Re-run step 1 on the default branch
   first.
2. Vercel (site project), Production environment: set `NEXT_PUBLIC_REPO_PUBLIC=true` and redeploy.
   It is a build-time variable, so a redeploy is required. The e2e build already sets it
   (`web/playwright.config.ts`).
3. Set `COUNTONCE_PUBLIC_URL` to the production origin and redeploy (`docs/DEPLOY.md`). Then
   replace "coming soon" in `README.md` and in the Space README with the URL.
4. Spot-check the live site: the GitHub links resolve, `/about` shows the licence notes, and no
   page shows a Fuji image.

## 8. After release

- Upload the Space (`space/`, after `python space/build_scenes.py`) and, if wanted, the
  SparseCount-Synth dataset (card draft in `docs/hf/sparsecount-synth/README.md`). Both are drafts
  and need your account.
- Record the release in `docs/GATES.md`: what was published, the commit hash, and the
  history-rewrite decision.
