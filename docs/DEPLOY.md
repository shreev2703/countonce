# Deploying CountOnce on Vercel

Two Vercel projects plus a worker that is not on Vercel. Related: [PLAN](archive/PLAN.md) §0.2 (M18),
[DEVIATIONS](DEVIATIONS.md).

| Piece | Where | Root directory | Does |
|---|---|---|---|
| Site (`web/`) | Vercel project `countonce` (`countonce.<domain>`) | `web/` | Pages, sign-in, same-origin proxy `/api/backend/*` |
| API | Vercel project `countonce-api` (`api.<domain>`) | repo root | FastAPI at `countonce.api.asgi:app` (`[tool.vercel]` in `pyproject.toml`) |
| Worker | The GPU laptop (M19) | n/a | Runs the pipeline; reads queued jobs from the shared store |

**Why a separate API project, not `/api` in the site:** the site is Node, the API is Python with its
own dependency set, and a path inside the site would need rewrites plus a second runtime in one
project. The browser only ever calls the site; the site proxy forwards to `COUNTONCE_API_URL`, so
no CORS is needed.

## Long work never runs in a function

The API only stores jobs, receives upload chunks, signs file URLs and reports status. It imports no
torch, transformers, pycolmap or OpenCV (`tests/test_api_vercel.py` checks this). Reconstruction,
detection and counting run in the worker, which claims jobs from the shared Postgres store and
writes results to object storage. Without a worker, jobs stay `queued` and the UI shows the
paused-worker banner.

The API function needs persistent state, so set `COUNTONCE_PG_URL` and S3/R2 storage for real use.
The SQLite and temp-dir fallback is for smoke checks only.

## Live progress: SSE, then polling

`GET /jobs/{id}/events` is Server-Sent Events. A function has a maximum duration, so the stream
closes after `COUNTONCE_SSE_MAX_S` seconds (set about 50 on a 60 s function). The web client
(`web/src/lib/job-events.ts`) treats a closed stream as an error and falls back to polling
`GET /jobs/{id}` every 2 s until the job is finished. The proxy route sets `maxDuration = 60`.
Chunk uploads are 4 MiB, under the 4.5 MB Vercel request body limit, so they pass through both
projects.

## Environment variables

API project (Production and Preview):

| Variable | Required | Purpose |
|---|---|---|
| `COUNTONCE_PG_URL` | yes | Postgres job store shared with the worker |
| `COUNTONCE_AUTH_SECRET` | yes | Shared secret for `POST /auth/exchange`; same value as the site |
| `COUNTONCE_STORAGE`, `COUNTONCE_S3_*` | yes | `s3` object storage (R2) for uploads and results |
| `COUNTONCE_STORAGE_SECRET` | if `local` | Signs local file URLs |
| `COUNTONCE_SSE_MAX_S` | recommended | SSE cap in seconds (about 50) |
| `COUNTONCE_WEB_URL` | recommended | Where `/` redirects (the site origin); `/docs` if empty |
| `COUNTONCE_DATA_DIR` | no | Scratch root (default: system temp dir) |

Site project (`web/`):

| Variable | Required | Purpose |
|---|---|---|
| `COUNTONCE_API_URL` | yes | Origin of the API project, e.g. `https://api.<domain>` |
| `COUNTONCE_AUTH_SECRET` | yes | Same value as the API |
| `COUNTONCE_SESSION_SECRET` | yes | 16+ random characters; encrypts the session cookie |
| `COUNTONCE_PUBLIC_URL` | yes | Public origin for OAuth redirects and share previews |
| `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET` | yes | Google sign-in (redirect URI `<origin>/api/auth/google/callback`) |
| `COUNTONCE_DEV_AUTH` | never in production | Test sign-in without Google |
| `COUNTONCE_RESULTS_DIR` | no | Benchmark CSV folder; default `content/benchmark` when `../results` is absent |

The benchmark page reads the committed `web/content/benchmark/benchmark_summary.csv`; refresh it
with `npm run sync:results` after `python -m bench.web_summary`.

## Steps (need your Vercel account; not done by the agent)

1. Create the API project from the repo root. Add the variables above. Deploy.
2. Check `https://api.<domain>/health` returns 200 and `/` redirects to the site.
3. Create the site project with root `web/`. Set `COUNTONCE_API_URL` to the API origin. Deploy.
4. Open `/status` on the site: it should show the API as reachable.
5. Start the worker against the same Postgres and storage, then run one job from `/new`:

   ```bash
   COUNTONCE_STORE=postgres COUNTONCE_PG_URL=... COUNTONCE_STORAGE=s3 scripts/start_worker.sh
   ```

   Local sqlite: `scripts/start_worker.sh` alone (`COUNTONCE_DB` picks the file). Reads `.env`.

### Worker service (M19)

- `scripts/start_worker.sh` runs `countonce worker --supervise`: a crash (CUDA fault, OOM kill)
  restarts the worker with 1 s to 60 s backoff; Ctrl-C/SIGTERM finishes the current job first.
- Boot-time start: `countonce worker --print-unit > ~/.config/systemd/user/countonce-worker.service`
  then `systemctl --user enable --now countonce-worker`.
- Heartbeat: running jobs beat every 15 s; an idle worker updates its `workers` row every 10 s, which
  is what `/health` and the site's paused banner read.
- Errors are typed (`ERR_*`); retryable ones back off, permanent ones go to `dead_letter`.
  `countonce jobs --db jobs.db dead` lists them, `... retry <job id>` requeues one.
- Retention: the worker purges finished jobs older than `--retention-days` (default 30, 0 disables)
  hourly. `/privacy` says so.

Local equivalent without Vercel: see `web/README.md` (fake worker + dev sign-in).

## Vercel production checklist (F3)

- `COUNTONCE_PUBLIC_URL`: set to the production origin (for example `https://countonce.vercel.app`, no trailing slash) in the Production environment, then redeploy. It feeds `metadataBase`, so `og:image` / `twitter:image` URLs on `/s/<token>` are absolute and link-preview crawlers can fetch them. If unset, the site falls back to `VERCEL_PROJECT_PRODUCTION_URL`, then to `http://localhost:3000` (which breaks previews, so set it).
- With neither `NEXT_PUBLIC_WORKER_URL` (GPU worker) nor `NEXT_PUBLIC_UPLOADS_ENABLED=1` (self-hosted API) set at build time, the site runs in showcase mode: `/new` and `/status` show "Showcase mode · local replay" ("No GPU worker is attached") with the steps to attach one, no photo is sent anywhere, and the demo scenes, 3D workbench and developer sandbox keep replaying recorded runs. Leave both unset on Vercel until a worker is deployed.
- Fuji numbers stay labeled "Pre-fix alignment — rerun in progress" until R1 to R5 finish (`docs/REPORT.md`, "R1 readiness"); Pivot A numbers come from `web/content/pivot_a/finding.json`, copied from `results/pivot_a/finding.json` after `python -m bench.pivot_a_report`.

## Modal API and worker (B1/B3)

The public `/v1` API (`countonce/api/v1.py`) runs in the API project above. Its jobs go to the GPU
worker through `countonce worker --runner modal`, which POSTs to the Modal endpoint printed by
`modal deploy deploy/modal_worker.py` (see [deploy/MODAL_DEPLOY.md](../deploy/MODAL_DEPLOY.md);
the L4 scales to zero after 120 s idle). Run the runner next to the shared store:

```bash
COUNTONCE_MODAL_URL=https://<workspace>--countonce-worker-worker-web.modal.run \
  countonce worker --runner modal
```

Order: (1) `modal deploy`, (2) set the cost model and caps below on the API project, (3) start the
runner, (4) check `/status`, (5) deploy the site. No Modal credentials were available when this was
written, so the Modal path has only been exercised against a stubbed endpoint and the fake worker
(`docs/GATES.md`). The default spend rates are placeholders; measure a real job and set
`COUNTONCE_V1_USD_PER_JOB` and `COUNTONCE_V1_USD_PER_PHOTO` before relying on the cap.

## Upload guardrails (public uploads)

Keep the site in showcase mode until all of these are in place. Full table, with the code paths that
enforce each limit: [SELF_HOSTING, "Upload guardrails"](SELF_HOSTING.md#upload-guardrails).

**Already enforced by the API** (`countonce/api/v1.py`, `PublicApiConfig`):

| Variable | Default | Effect |
|---|---|---|
| `COUNTONCE_V1_MIN_PHOTOS`, `COUNTONCE_V1_MAX_PHOTOS` | `2`, `32` | Photos per job; outside the range the job is refused with a typed error |
| `COUNTONCE_V1_MAX_PHOTO_BYTES` | 10 MiB | Size cap per photo |
| `COUNTONCE_V1_RATE_LIMIT_PER_MIN` | `60` | Requests per API key per minute; over it, 429 `ERR_RATE_LIMITED` with `Retry-After` |
| Spend caps | see below | Per key and global per UTC day |

Static scenes only: the pipeline's static-scene check (`static_check: refuse`, the default) fails a job
with `ERR_MOVING_SCENE` when too many objects look like they moved between photos.

**Planned public-upload policy, not in code yet.** The names below are not read by any code at
`e6b593c`, so they are written as plain text, not code. Once the web lane adds them, put them in code
format here so `tests/test_deploy_doc.py` checks that they exist:

- COUNTONCE_INVITE_CODES: comma-separated invite codes; uploads without one are refused.
- COUNTONCE_DAILY_JOB_QUOTA: jobs per day across all users, on top of the spend caps.
- A per-IP rate limit on the site's upload route. The per-key limit above applies after sign-in only.
- Accepted input: 3 to 20 photos of a static scene. This is stricter than the API defaults
  above, so set `COUNTONCE_V1_MIN_PHOTOS=3` and `COUNTONCE_V1_MAX_PHOTOS=20` with it.
- Expected time: about a minute per job on a warm GPU. This is a target, not a measured service
  time. The closest measurement is a local RTX 5070 laptop run: v2 takes 46.0 s per tree at 10
  photos and 77.6 s at 20 photos, excluding upload and queueing.
  <!-- results/pivot_a_v4/cost.csv: co_v2_vggt pipeline_s_per_tree k=10, k=20 -->

## Spend caps (API project)

| Variable | Default | Purpose |
|---|---|---|
| `COUNTONCE_V1_DAILY_SPEND_CAP_USD` | `5` | Per API key per UTC day; over it, 429 `ERR_DAILY_SPEND_CAP` |
| `COUNTONCE_V1_GLOBAL_DAILY_SPEND_CAP_USD` | none | All keys together. **Set this in production**: `/status` reports spend against it |
| `COUNTONCE_V1_USD_PER_JOB`, `COUNTONCE_V1_USD_PER_PHOTO` | `0.02`, `0.01` | Cost model charged at submit, refunded if the queue rejects |
| `COUNTONCE_PUBLIC_URL` | none | Public site origin; the API echoes it in `/status` so monitors can confirm the right deployment |

## `/status` and alerts

`GET /status` on the API (also shown at `/status` on the site) is public and anonymous: no ids,
users, prompts, key names or worker names. Fields:

| Field | Meaning |
|---|---|
| `worker.online`, `worker.last_heartbeat_age_s` | Workers with a heartbeat in the last `WORKER_ONLINE_S`, and the newest beat's age |
| `worker.queued`, `worker.running`, `worker.queue_oldest_wait_s` | Queue length and how long the oldest queued job has waited |
| `spend.spent_usd`, `spend.cap_usd`, `spend.fraction` | Today's (UTC) spend against the global cap (`cap_usd` is null when unset) |
| `spend.busiest_key_fraction` | The busiest key's spend over the per-key cap |
| `alerts[]` | `SPEND_80` (any cap at 80% or more), `SPEND_CAP_REACHED`, `WORKER_DOWN` (jobs waiting 15 min, no worker online) |

Alert delivery: point any uptime monitor or cron at

```bash
python -m countonce.ops https://api.<domain>   # (or set COUNTONCE_PUBLIC_API_URL) prints alerts; exit 1 if any, or if the API is down
```

The site `/status` page shows the same alerts. A Vercel scheduled check can run this command or
fetch `/status` and read `alerts`; no alert transport (email, Slack) is wired in the repo, so
connect one to the monitor of your choice.
