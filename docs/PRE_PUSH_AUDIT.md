# Pre-push safety audit (F4), refreshed at B16-final

Run 2026-12-12 on branch `overnight/20261211`, working tree at HEAD plus the B16-final fix. Overall: **PASS** for the working tree with one pre-existing test failure (check 10) and the history finding below. Supersedes the 2026-12-11 run.

| # | Check | Result |
|---|-------|--------|
| 1 | `git grep -iE "token\|secret\|api[_-]?key"` | PASS (unchanged from 2026-12-11 review: identifier/env-var names, fixtures, and the placeholder `e2e-session-secret-not-for-prod`). |
| 2 | Credential-shaped values (`hf_`, `sk-`, `ghp_`, `AKIA`, private-key blocks) | PASS. 0 hits. |
| 3 | `gitleaks detect` | NOT RUN. gitleaks is not installed. Run it before the first push; it also scans history. |
| 4 | Fuji images/point clouds in tracked files | PASS. None tracked. |
| 5 | Per-fruit ground truth in tracked files | PASS with note: `results/k20_diagnosis/gt_fruits_apple.npz` is the public FruitNeRF synthetic apple tree, not Fuji. |
| 6 | Large raw files, tracked `*.db` | PASS. No tracked `*.db` (root `jobs.db` is ignored, see GATES). |
| 7 | `docs/MODEL_CARD.md` present | PASS. |
| 8 | `git ls-files CLAUDE.md` | PASS (untracked). `git ls-files .claude` is **not empty**: `.claude/hooks/*`, `.claude/settings.json`, `.claude/skills/frontend-design/*` are tracked. See advisory. |
| 9 | `ruff check .` / `ruff format --check .` | PASS (507 files formatted). |
| 10 | `pytest -m "not slow and not gpu"` | 1503 passed, 25 skipped, 3 xfailed, **1 failed**: `tests/test_mypy_clean.py::test_mypy_countonce_clean` (pre-existing mypy errors, not touched by B16). |
| 11 | `cd web && npm run build`, `tsc --noEmit` | PASS. Postbuild `check-no-todo`: 243 files clean. |
| 12 | Visual QA (B16-final) | PASS. 11 pages x 2 viewports = 44/44: 0 console errors, no overflow, axe clean; Lighthouse 13 all >= 90 (perf 92-100, a11y 100, best-practices 96). One axe `landmark-unique` finding on `/benchmark` mobile fixed. Report: `docs/design-refs/qa-2026-12-12/README.md` (removed from the tree in `e6b593c`; read it with `git show e6b593c~1:docs/design-refs/qa-2026-12-12/README.md`). |

## Advisory
- `CLAUDE.md` is untracked (guarded by `tests/test_repo_hygiene.py`). `.claude/settings.json` and hooks are tracked at HEAD: review for personal paths, and `git rm -r --cached .claude` if the repo goes public.
- This audit covers the working tree only. Before pushing, run gitleaks (or `git log -p | grep`) over history, since earlier commits may have held Fuji images or GT files that were later removed.

## History finding (FAIL for pushing existing history as-is)
`git log --all --name-only` shows `.claude/` files (hooks, `settings.json`, skills) were committed in earlier history, although they are untracked at HEAD. No Fuji images, `.ply/.npz/.las` files or `data/` paths appear in history. Decision for the owner: push a history-cleaned copy (rewrite needs explicit approval) or accept `.claude/` content being public. Review `.claude/settings.json` for personal paths first.

## E2 (2026-12-12): full web e2e suite
| # | Check | Result |
|---|---|---|
| 13 | `cd web && npx playwright test` (desktop + phone, 176 tests) | PASS: **172 passed, 4 skipped, 0 failed** (9.5 min). The 4 skips are by-design project conditionals (`results.spec.ts` x2, `merge-toggle.spec.ts` x2). First run on the untouched tree: 168 passed, 4 failed (`info-pages` how-it-works, `pivot-research` home, each on both viewports). |
| 14 | `npm run lint`, `npm run typecheck`, `npm test` (vitest), `npm run build` | PASS: eslint and tsc clean, vitest 95/95 (13 files), build and `check-no-todo` (243 files) clean. |
| 15 | `ruff check .`, `pytest -m "not slow and not gpu"` | ruff clean; 1504 passed, 25 skipped, 3 xfailed, 1 setup error (`test_zero_target` known flake). `test_mypy_clean` now passes (fixed in E1; row 10 is stale). |
