# Pre-push safety audit (F4), refreshed after SC0-SC10

Run 2026-12-11 on branch `overnight/20261210`, working tree at HEAD. Overall: **PASS** for the working tree (advisories and the history finding below still apply). The 2026-12-10 run is superseded by this one.

| # | Check | Result |
|---|-------|--------|
| 1 | `git grep -iE "token\|secret\|api[_-]?key"` | PASS. 670 hits, all identifier or env-var names, OpenAPI operation ids, or test fixtures (`secret="different"`). Only hard-coded strings are the placeholder `e2e-session-secret-not-for-prod` (`web/playwright.config.ts`, `web/scripts/lighthouse-pages.mjs`). |
| 2 | Credential-shaped values (`hf_`, `sk-`, `ghp_`, `AKIA`, private-key blocks, long quoted key/secret/password assignments) | PASS. 0 hits. |
| 3 | `gitleaks detect` | NOT RUN. gitleaks is not installed. Run it before the first push; it also scans history. |
| 4 | Fuji images in tracked `results/`, `web/public/`, `docs/assets/` | PASS. No tracked Fuji image or point-cloud file anywhere. Six tracked `results/*fuji*.csv` files hold counts and metrics only. |
| 5 | Per-fruit ground truth in tracked files | PASS with note. No Fuji GT and no `data/` paths tracked. One tracked `.npz`: `results/k20_diagnosis/gt_fruits_apple.npz` (3.4 KB, 287 fruit xyz) is the public FruitNeRF synthetic apple tree, not Fuji, and `docs/K20_DIAGNOSIS.md` cites it. Remove it if you would rather not redistribute dataset GT. |
| 6 | Large raw files under `results/pivot_a/` and `results/k20_diagnosis/` | PASS. 12 tracked files, 728 KB total, largest 256 KB (`sweep.csv`). Untracked `results/pivot_a/runs` and `datasets` are gitignored. Largest tracked file in the repo is `uv.lock` (1.1 MB); demo `points.bin` files are 0.9 MB each. |
| 7 | `docs/MODEL_CARD.md` present | PASS. |
| 8 | `git ls-files .claude CLAUDE.md` | PASS. Both empty (untracked). |
| 9 | `ruff check .` | PASS. |
| 10 | `pytest -m "not slow and not gpu"` | PASS. 1301 passed, 25 skipped, 1 xpassed. One teardown ERROR in `tests/test_zero_target.py::test_figures_on_an_all_zero_gt_csv_do_not_divide_by_zero` in the full run; the file passes alone (6 passed), so it looks order-dependent or flaky. Not fixed here. |
| 11 | `cd web && npm run build` | PASS. Postbuild `check-no-todo` reports 231 files clean. |

## Advisory
- `tests/test_repo_hygiene.py::test_agent_rules_file_untracked` XPASSes, so `CLAUDE.md` appears untracked already. If the repo is meant to be public, confirm with `git ls-files CLAUDE.md`. The `git rm --cached CLAUDE.md` step is in `docs/GATES.md`.
- This audit covers the working tree only. Before pushing, run gitleaks (or `git log -p | grep`) over history, since earlier commits may have held Fuji images or GT files that were later removed.

## History finding (FAIL for pushing existing history as-is)
`git log --all --name-only` shows `.claude/` files (hooks, `settings.json`, skills) were committed in earlier history, although they are untracked at HEAD. No Fuji images, `.ply/.npz/.las` files or `data/` paths appear in history. Decision for the owner: push a history-cleaned copy (rewrite needs explicit approval) or accept `.claude/` content being public. Review `.claude/settings.json` for personal paths first.
