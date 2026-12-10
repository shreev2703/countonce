# Pre-push safety audit (F4)

Run 2026-12-10 on branch `overnight/20261210`, working tree at HEAD. Overall: **PASS** (one advisory below).

| # | Check | Result |
|---|-------|--------|
| 1 | `git grep -iE "token\|secret\|api[_-]?key"` | PASS. 532 hits, all identifier names or env-var names. Only two hard-coded strings, both the placeholder `e2e-session-secret-not-for-prod` (`web/playwright.config.ts`, `web/scripts/lighthouse-pages.mjs`). |
| 2 | Credential-shaped values (`hf_`, `sk-`, `ghp_`, `AKIA`, private-key blocks, long quoted key assignments) | PASS. 0 hits. |
| 3 | `gitleaks detect` | NOT RUN. gitleaks is not installed. Run it before the first push. It also scans history, which the greps above do not. |
| 4 | Fuji images in tracked `results/`, `web/public/`, `docs/assets/` | PASS. Tracked images are FruitNeRF posters/thumbs, the synthetic `tiny` scene, and generated figures. No file in `web/public` mentions Fuji. |
| 5 | Per-apple ground truth in tracked `results/` | PASS. `results/` has 8 tracked CSVs (per-tree/aggregate counts and the failure gallery, which holds counts only, no coordinates). No `.ply/.npz/.mat/.las` or `data/` files are tracked. `results/` is otherwise gitignored. |
| 6 | `git ls-files .claude` | PASS. Empty. |
| 7 | `ruff check .` | PASS. |
| 8 | `pytest -m "not slow and not gpu"` | PASS. 1293 passed, 25 skipped, 1 xpassed. |
| 9 | `cd web && npm run build` | PASS. Postbuild `check-no-todo` reports 222 files clean. |

## Advisory
- `tests/test_repo_hygiene.py::test_agent_rules_file_untracked` XPASSes, so `CLAUDE.md` appears untracked already. If the repo is meant to be public, confirm with `git ls-files CLAUDE.md`. The `git rm --cached CLAUDE.md` step is in `docs/GATES.md`.
- This audit covers the working tree only. Before pushing, run gitleaks (or `git log -p | grep`) over history, since earlier commits may have held Fuji images or GT files that were later removed.

## History finding (FAIL for pushing existing history as-is)
`git log --all --name-only` shows `.claude/` files (hooks, `settings.json`, skills) were committed in earlier history, although they are untracked at HEAD. No Fuji images, `.ply/.npz/.las` files or `data/` paths appear in history. Decision for the owner: push a history-cleaned copy (rewrite needs explicit approval) or accept `.claude/` content being public. Review `.claude/settings.json` for personal paths first.
