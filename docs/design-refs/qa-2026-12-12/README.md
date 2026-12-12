# B16-final visual QA, 2026-12-12

Spec: `web/e2e/visual-qa.spec.ts` (now also `/developers` and `/status`). 11 pages x 2 viewports (1440x900, 390x844) = 44 checks against a production build: **44 pass, 0 fail**. Each: HTTP 200, zero console errors, no horizontal overflow, axe clean (wcag2a/aa, 2.1/2.2 aa, best-practice, any impact). Pages: `/`, `/demo`, `/demo/{tiny,fruitnerf-tree-01,-02,-03}`, `/research`, `/benchmark`, `/developers`, `/status`, `/about`. Screenshots and raw `*.json` sit next to this file (they replace the earlier run in this folder; see [[../qa-2026-12-11/README]]).

Fix found by this run: `/benchmark` at 390x844 failed axe `landmark-unique` (the leaderboard `<section>` and its inner scroll region shared the name "SparseCount leaderboard"); the inner region is now "Leaderboard values" (`web/src/components/benchmark/leaderboard.tsx`).

## Lighthouse 13 (`next start`, headless Chromium; scores 0-100)

| page-preset | performance | accessibility | best-practices |
|---|---|---|---|
| about-desktop | 100 | 100 | 96 |
| about-mobile | 98 | 100 | 96 |
| benchmark-desktop | 100 | 100 | 96 |
| benchmark-mobile | 99 | 100 | 96 |
| demo-desktop | 100 | 100 | 96 |
| demo-fruitnerf-tree-01-desktop | 100 | 100 | 96 |
| demo-fruitnerf-tree-01-mobile | 95 | 100 | 96 |
| demo-mobile | 92 | 100 | 96 |
| developers-desktop | 100 | 100 | 96 |
| developers-mobile | 97 | 100 | 96 |
| home-desktop | 100 | 100 | 96 |
| home-mobile | 93 | 100 | 96 |
| research-desktop | 100 | 100 | 96 |
| research-mobile | 98 | 100 | 96 |
| status-desktop | 100 | 100 | 96 |
| status-mobile | 95 | 100 | 96 |

All >= 90 (lowest: `/demo` mobile performance 92). Single run per cell, not a median; raw reports are not committed. Not covered: signed-in pages (`/jobs/[id]`, `/s/[token]`), see `web/scripts/lighthouse-pages.mjs`.
