# UI8 / B16 visual QA — 2026-12-11 (re-run after B8-B13)

Run: `cd web && PORT=3187 MOCK_API_PORT=4187 npx playwright test e2e/visual-qa.spec.ts --project=desktop` (spec: `web/e2e/visual-qa.spec.ts`, production build, mock API).
Checks per page and viewport: HTTP 200, zero console errors / page errors, no horizontal overflow (`scrollWidth <= clientWidth`), axe (wcag2a/aa, 2.1 aa, 2.2 aa, best-practice) with **zero violations at any impact**. Full-page screenshots sit next to this file; raw results are the `*.json` files.

| Page | Viewport | Console errors | Overflow (px) | Axe violations | Result |
|---|---|---|---|---|---|
| `/` | 1440x900 | 0 | 0 | 0 | PASS |
| `/about` | 1440x900 | 0 | 0 | 0 | PASS |
| `/benchmark` | 1440x900 | 0 | 0 | 0 | PASS |
| `/demo` | 1440x900 | 0 | 0 | 0 | PASS |
| `/demo/fruitnerf-tree-01` | 1440x900 | 0 | 0 | 0 | PASS |
| `/demo/fruitnerf-tree-02` | 1440x900 | 0 | 0 | 0 | PASS |
| `/demo/fruitnerf-tree-03` | 1440x900 | 0 | 0 | 0 | PASS |
| `/demo/tiny` | 1440x900 | 0 | 0 | 0 | PASS |
| `/research` | 1440x900 | 0 | 0 | 0 | PASS |
| `/` | 390x844 | 0 | 0 | 0 | PASS |
| `/about` | 390x844 | 0 | 0 | 0 | PASS |
| `/benchmark` | 390x844 | 0 | 0 | 0 | PASS |
| `/demo` | 390x844 | 0 | 0 | 0 | PASS |
| `/demo/fruitnerf-tree-01` | 390x844 | 0 | 0 | 0 | PASS |
| `/demo/fruitnerf-tree-02` | 390x844 | 0 | 0 | 0 | PASS |
| `/demo/fruitnerf-tree-03` | 390x844 | 0 | 0 | 0 | PASS |
| `/demo/tiny` | 390x844 | 0 | 0 | 0 | PASS |
| `/research` | 390x844 | 0 | 0 | 0 | PASS |

**Overall: all 18 checks passing** (re-run after the landing, /research and viewer rework).

## Lighthouse (12.8.2, production build, headless Chromium, WSL software GL)
Raw reports: `lighthouse-<page>-<desktop|mobile>.json`.

| Page | Preset | Performance | Accessibility | Best practices |
|---|---|---|---|---|
| `/` | desktop | 100 | 100 | 96 |
| `/demo` | desktop | 100 | 100 | 96 |
| `/demo/fruitnerf-tree-01` | desktop | 99 | 100 | 96 |
| `/research` | desktop | 100 | 100 | 96 |
| `/` | mobile | 87 | 100 | 96 |
| `/demo` | mobile | 92 | 100 | 96 |
| `/demo/fruitnerf-tree-01` | mobile | 82 | 100 | 96 |
| `/research` | mobile | 90 | 100 | 96 |

Desktop meets the >=90 bar on every page. **Mobile performance misses it on `/` (87) and the scene page (82).** Mobile Lighthouse simulates a 4x CPU slowdown on slow 4G; the remaining cost is React/Next hydration (about 1 s scripting in the framework chunk, TBT 260-490 ms) plus the 3D viewer on the scene page. Scores vary about 3 points per run. Not fixed here; next lever is deferring the viewer and framer-motion bundles.

## Fixed in the B16 pass
- Hero `rise` animation no longer applies a blur filter.
- Demo posters (landing hero, demo cards) go through `next/image` (WebP, responsive) instead of 240-460 KB PNGs.

## Fixed during this pass
- `/demo`: axe `heading-order` (card `h3` directly under `h1`); added a screen-reader-only `h2` "Real scenes" (`web/src/app/demo/page.tsx`).
- `/demo/fruitnerf-tree-*`: axe `target-size` on the photo-strip caption buttons; gave them `min-h-6` and vertical padding (`web/src/components/result-view/panels.tsx`).

## Notes
- Scene pages covered: `tiny`, `fruitnerf-tree-01..03` (every exported demo scene).
- The 3D canvas renders with software GL on this machine; screenshots are taken after a 1.5 s settle, so WebGL content may differ slightly from a hardware GPU.
- Related: [[HANDOFF]] [[DECISIONS]]
