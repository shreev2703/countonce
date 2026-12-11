# UI8 visual QA — 2026-12-11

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

**Overall: all 18 checks passing.**

## Fixed during this pass
- `/demo`: axe `heading-order` (card `h3` directly under `h1`); added a screen-reader-only `h2` "Real scenes" (`web/src/app/demo/page.tsx`).
- `/demo/fruitnerf-tree-*`: axe `target-size` on the photo-strip caption buttons; gave them `min-h-6` and vertical padding (`web/src/components/result-view/panels.tsx`).

## Notes
- Scene pages covered: `tiny`, `fruitnerf-tree-01..03` (every exported demo scene).
- The 3D canvas renders with software GL on this machine; screenshots are taken after a 1.5 s settle, so WebGL content may differ slightly from a hardware GPU.
- Related: [[HANDOFF]] [[DECISIONS]]
