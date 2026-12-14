# CountOnce web

Next.js (App Router, TypeScript strict) + Tailwind v4 + shadcn/ui-style components +
react-three-fiber + TanStack Query. See `docs/archive/PLAN.md` section 17.

```
npm ci
npm run dev          # http://localhost:3000
npm run lint && npm run typecheck && npm test && npm run build
npm run test:e2e     # Playwright + axe (needs: npx playwright install chromium)
```

- **API types:** `python scripts/export_openapi.py` (repo root) writes `openapi.json`; then
  `npm run gen:api` regenerates `src/lib/api/schema.gen.ts`. Commit both.
  `python scripts/export_openapi.py --check` fails when `openapi.json` is stale.
- **`result.json` schemas:** `src/lib/schemas/result.ts` (Zod, by `schema_version`, upgrades old
  versions). Tested against the backend's `tests/fixtures/schemas/v*/` fixtures.
- **Design tokens:** `src/app/globals.css` (PLAN 17.10).

## Information pages

- `/benchmark` reads `results/benchmark_summary.csv` and `results/v3_capped_synth_eval.csv` at
  build time (`COUNTONCE_RESULTS_DIR` overrides the folder); missing files show an empty state.
  Refresh the summary with `python -m bench.web_summary` from the repo root.
- `npm run build` ends with `scripts/check-no-todo.mjs`, which fails on placeholder markers.
- `/privacy` describes current behaviour; update it with retention, blurring or metadata changes.

## Signed-in flow

Routes: `/signin`, `/new`, `/jobs/[id]`, `/history`, `/s/[token]`. The browser only calls this
app; `/api/backend/*` proxies to the CountOnce API and adds the user's API key from an encrypted
httpOnly cookie. Environment variables are listed in the repo's `.env.example`.

Run locally against the real API with a fake worker (no GPU), from the repo root:

```
COUNTONCE_AUTH_SECRET=dev-secret .venv/bin/python scripts/e2e_api_server.py --port 8000
cd web && COUNTONCE_AUTH_SECRET=dev-secret COUNTONCE_SESSION_SECRET=local-session-secret-123 \
  COUNTONCE_DEV_AUTH=1 npm run dev
```

Google sign-in: create an OAuth web client with redirect URI
`<origin>/api/auth/google/callback` and set `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET`.

Tests: `npm run test:e2e` (mocked API) and `npm run test:e2e:live` (real API, sqlite, fake
worker; needs the repo `.venv`).
Screenshots and QA reports from the e2e suite go to `test-results/captures/` (gitignored). Run with
`UPDATE_DESIGN_REFS=1` to write them into `docs/design-refs/` when refreshing the committed references.

## Vercel deployment (gallery mode)

`vercel.json` sets the framework, security headers and `no-store` on `/api/*`. This is a Next.js
app, so routing needs no SPA rewrite. With none of `GOOGLE_CLIENT_ID`, `COUNTONCE_DEV_AUTH` and
`NEXT_PUBLIC_WORKER_URL` set, the site is a static gallery: the header shows no upload link, `/new`
and `/status` show "Showcase mode · local replay" with the steps to attach a GPU worker (Modal or
Docker) instead of polling a missing API, `/history` redirects to `/signin`, and `/api/backend/*`
answers 401 except the open `share/*`,
`health` and `status` reads. `COUNTONCE_DEV_AUTH` is ignored when `VERCEL_ENV=production`.
Do not set `NEXT_PUBLIC_WORKER_URL` on a public deployment unless the worker is guarded.
