# Self-hosting CountOnce

Three ways to use CountOnce, from no setup at all to your own counting API. None of them needs the
maintainer's laptop to stay on. Related: [DEPLOY](DEPLOY.md) (the Vercel split),
[API](API.md), [MCP](MCP.md), [deploy/MODAL_DEPLOY.md](../deploy/MODAL_DEPLOY.md).

| Mode | You get | Needs | Runs the models? |
|---|---|---|---|
| 1. Web showcase and 3D workbench | The site: findings, research, demo gallery, the per-object 3D workbench on precomputed scenes | Node 20+, or any static-capable Next.js host | No |
| 2. Local Python CLI | `countonce run` on your own photos or video, `result.json` and annotated views | Python 3.11+; an NVIDIA GPU for the real models | Yes, on your machine |
| 3. Self-hosted REST and MCP API | The full site with sign-in and uploads, the `/v1` REST API, the MCP tool | Docker and an NVIDIA GPU box, or a Modal account and a small CPU host | Yes, on your GPU box or on Modal |

**Status:** CountOnce is a research prototype and is not yet accurate on real photos (see the
[README](../README.md) and [STATUS](STATUS.md)). The deployment files below have been
syntax-checked; the Docker images and the Modal endpoint have not yet been built or run end to end.

## Mode 1: web showcase and 3D workbench (no GPU, no backend)

The site in `web/` reads committed files only (`web/content/`, `web/public/demo/`), so it needs no
API, database or GPU.

```bash
cd web && npm ci && npm run dev        # http://localhost:3000
```

- `/`: the main finding and the 3D proof stage.
- `/research`: benchmark tables and figures, from the committed CSV copies.
- `/demo` and `/demo/<scene>`: precomputed scenes (a synthetic `tiny` scene and FruitNeRF trees)
  in the 3D workbench: photo-count scrubber, uncertainty and failure lenses, sightlines.

With no sign-in configured (`GOOGLE_CLIENT_ID`, `COUNTONCE_DEV_AUTH` and `NEXT_PUBLIC_WORKER_URL`
all unset) the site is a read-only gallery: no upload link, and `/new` redirects to `/signin`. That
is how it deploys to Vercel's free tier; see "Vercel production checklist" in
[DEPLOY](DEPLOY.md#vercel-production-checklist-f3).

## Mode 2: local Python CLI

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev,worker]"
countonce env                                                      # Python / torch / CUDA check
countonce run --images path/to/photos --prompt "apple" --out results/run1
```

No GPU? The bundled synthetic scene runs on CPU with the test-only stand-in detector and backbone:

```bash
countonce run examples/tiny_scene --prompt "red sphere" --detector color_blob --backbone fixture \
  --assoc v2 --config examples/tiny_scene/all_views.yaml --out results/tiny
```

Weights download from Hugging Face on first use. VGGT-1B weights are CC BY-NC 4.0
(non-commercial only); see [MODEL_CARD](MODEL_CARD.md). Full flags: README, "Reproduce".

## Mode 3: self-hosted REST and MCP API

### How the pieces fit

```
browser -> web (Next.js) -> /api/backend/* proxy -> api (countonce serve-api) <- worker
                            adds "Authorization:      job store + uploads          claims queued jobs,
                            Bearer <user API key>"    (SQLite on /data, or         runs the pipeline,
                            from the session cookie   Postgres + S3/R2)            stores result.json
MCP client / curl --------------------- Bearer co_... -> /v1/*
```

- **web**: the browser only ever calls the site. The proxy
  (`web/src/app/api/backend/[...path]/route.ts`) forwards to `COUNTONCE_API_URL` and adds the
  signed-in user's API key; only `GET /health`, `GET /status` and `GET /share/*` pass without one.
- **api** (`countonce serve-api`): stores jobs and uploads, signs in users through
  `POST /auth/exchange` (shared `COUNTONCE_AUTH_SECRET`), and serves the public `/v1` API that MCP
  clients call. No torch; it never runs a model. Routes: [API](API.md).
- **worker** (`countonce worker`): claims queued jobs and either runs the pipeline on a local GPU
  (`--runner local`) or sends the photos to the Modal endpoint (`--runner modal`). It heartbeats
  every 10 s while idle; `/health` and `/status` report `workers_online`, and with no worker the site
  shows the paused-worker banner and jobs wait as `queued`.

Every hop uses the same header scheme, `Authorization: Bearer <key>`: the user's API key from the
web proxy to the API, and `WORKER_TOKEN` from the queue runner to Modal.

### 3a. Everything on one Linux GPU box (Docker)

Needs Docker with Compose v2, an NVIDIA GPU with a driver for CUDA 12.8 (R570 or newer), and the
NVIDIA Container Toolkit. VGGT-1B is the large model; a 24 GB card is the safe choice at the default
32-photo cap.

```bash
cp deploy/.env.selfhost.example deploy/.env     # fill in the two secrets and a sign-in method
docker compose -f deploy/docker-compose.selfhost.yml up -d --build
```

Then open `http://localhost:3000`, sign in, and count from `/new`. The first job downloads the
weights into the `countonce-hf-cache` volume; later jobs and restarts reuse them.

| Service | Image | Port | Does |
|---|---|---|---|
| `web` | `deploy/Dockerfile.web` (context `web/`) | `127.0.0.1:3000` (`COUNTONCE_WEB_BIND`, `COUNTONCE_WEB_PORT`) | The site and the authenticated proxy |
| `api` | `deploy/Dockerfile.api` | `127.0.0.1:8000` (`COUNTONCE_API_PORT`) | Job store, uploads, `/status`, `/v1` |
| `worker` (profile `gpu`) | `deploy/Dockerfile.worker` | none | GPU pipeline |
| `modal-runner` (profile `modal`) | `deploy/Dockerfile.api` | none | Sends jobs to Modal (3b) |

State is in two named volumes: `countonce-data` (`/data/jobs.db`, `uploads/`, `outputs/`) and
`countonce-hf-cache` (model weights). Back up `countonce-data`; the cache can always be
re-downloaded. Finished jobs older than `COUNTONCE_RETENTION_DAYS` (default 30) are purged.

Checks:

```bash
curl -s http://127.0.0.1:8000/health      # status ok, workers_online >= 1 once the worker is up
curl -s http://127.0.0.1:8000/status      # queue, spend against caps, alerts
docker compose -f deploy/docker-compose.selfhost.yml logs -f worker
```

To expose the site beyond the machine, put a TLS reverse proxy or tunnel in front of port 3000, set
`COUNTONCE_PUBLIC_URL` to the public origin, use Google sign-in, and leave `COUNTONCE_DEV_AUTH`
empty. Keep the API on loopback: the web proxy is its only public entrance.

### 3b. GPU on Modal, $0 while idle

[`deploy/modal_worker.py`](../deploy/modal_worker.py) runs the same pipeline on a Modal GPU and
scales to zero: with no requests nothing runs (`min_containers=0`), and a container stops
`COUNTONCE_MODAL_SCALEDOWN_S` (default 120) seconds after its last request. Weights live in the
Modal Volume `countonce-hf-cache`, so only the first cold start downloads them.

```bash
pip install modal && modal setup
modal secret create countonce-worker-token WORKER_TOKEN=<random string>
COUNTONCE_REQUIRE_TOKEN=1 COUNTONCE_MODAL_GPU=L4 modal deploy deploy/modal_worker.py
```

Deploy-time settings (all optional):

| Variable | Default | Effect |
|---|---|---|
| `COUNTONCE_MODAL_GPU` | `L4` | Modal GPU class. `A10G` is the same 24 GB size; `T4` (16 GB) is cheaper but tighter, so lower `COUNTONCE_MAX_FRAMES` if it runs out of memory |
| `COUNTONCE_MODAL_SCALEDOWN_S` | `120` | Idle seconds before a container stops |
| `COUNTONCE_MAX_CONTAINERS` | `3` | Most GPUs running at once: the ceiling on the spend *rate* |
| `COUNTONCE_MAX_CONCURRENT` | `2` | Jobs per container; beyond it, 429 `busy` |
| `COUNTONCE_MAX_FRAMES` | `32` | Photos per job |
| `COUNTONCE_REQUIRE_TOKEN` | off | `1` requires `Authorization: Bearer <WORKER_TOKEN>`; a secret without `WORKER_TOKEN` then refuses every count (503) instead of running open |
| `COUNTONCE_ALLOWED_ORIGINS` | `*` | CORS allow-list for browser callers |

**Capping the bill.** Scale-to-zero makes idle time free, but a busy endpoint still bills per GPU
second. Two limits bound it:

1. `COUNTONCE_MAX_CONTAINERS` caps how many GPUs can run at once.
2. A workspace spending limit in the Modal dashboard (Settings, Usage and Billing) caps the monthly
   total; at the limit Modal stops starting containers. Setting it to your plan's included monthly
   credit keeps the bill at $0, and the endpoint simply stops answering once the credit is used.

Modal's included credit and per-GPU prices change; check modal.com/pricing rather than any number
written here. The cost of a real job on each GPU class has not been measured yet.

**Connecting it.** Two options:

- *Queue (recommended, full API and MCP):* run the stack from 3a on any small always-on CPU host (a
  low-cost VPS; the API and runner import no torch) with `COMPOSE_PROFILES=modal`,
  `COUNTONCE_MODAL_URL` = the URL `modal deploy` printed and `COUNTONCE_MODAL_TOKEN` = the
  `WORKER_TOKEN`. The `modal-runner` service claims each job and posts its photos to Modal. Then set
  `COUNTONCE_V1_USD_PER_JOB` and `COUNTONCE_V1_USD_PER_PHOTO` to the measured Modal cost, and
  `COUNTONCE_V1_GLOBAL_DAILY_SPEND_CAP_USD`, so `/v1` refuses work before Modal bills it.
- *Browser direct (demo only, no API):* build the site with `NEXT_PUBLIC_WORKER_URL` set to the
  Modal URL; `/new` then posts photos straight to the worker. `NEXT_PUBLIC_*` values are visible in
  the browser, so no secret token is possible: rely on `COUNTONCE_ALLOWED_ORIGINS`, the caps above
  and the Modal spending limit. See [deploy/MODAL_DEPLOY.md](../deploy/MODAL_DEPLOY.md).

### Using the API: REST and MCP

Create a key for yourself (it is printed once; only a salted hash is stored):

```bash
docker compose -f deploy/docker-compose.selfhost.yml exec api \
  countonce jobs --db /data/jobs.db apikey create me
```

(`countonce jobs` works on the SQLite store; with Postgres, sign in on the site instead, which
mints a key through `/auth/exchange`.)

REST: send `Authorization: Bearer co_...` (or `X-API-Key`) to `http://127.0.0.1:8000/v1/...`;
routes, limits and error codes are in [API](API.md).

MCP (Claude Desktop and other MCP clients), on the machine where the client runs:

```bash
pip install '.[mcp]'      # from a checkout; adds the countonce-mcp command
COUNTONCE_API_URL=http://127.0.0.1:8000 COUNTONCE_API_KEY=co_... countonce-mcp
```

Client configuration: [MCP](MCP.md) and `mcp/claude_desktop_config.example.json`.

### Environment variables

Every variable the compose file passes is listed, with its default, in
[`deploy/.env.selfhost.example`](../deploy/.env.selfhost.example). The ones you must set:

| Variable | Used by | Purpose |
|---|---|---|
| `COUNTONCE_AUTH_SECRET` | web, api | Shared secret for `POST /auth/exchange` (sign-in to API key) |
| `COUNTONCE_SESSION_SECRET` | web | 16+ characters; encrypts the session cookie holding the key |
| `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET` *or* `COUNTONCE_DEV_AUTH=1` | web | Sign-in. Dev sign-in only on a box nobody else can reach |
| `COMPOSE_PROFILES` | compose | `gpu` (local worker) or `modal` (Modal runner) |
| `COUNTONCE_MODAL_URL`, `COUNTONCE_MODAL_TOKEN` | modal-runner | Modal endpoint and its `WORKER_TOKEN` (profile `modal` only) |

Optional: `COUNTONCE_PUBLIC_URL`, `COUNTONCE_STORE` and `COUNTONCE_PG_URL` (Postgres instead of
SQLite), `COUNTONCE_STORAGE` and `COUNTONCE_S3_*` (S3 or R2 instead of local files),
`COUNTONCE_RETENTION_DAYS`, `COUNTONCE_SSE_MAX_S`, the `COUNTONCE_V1_*` limits, and the bind
address and ports.

## Upload guardrails

Before you open uploads to anyone you do not know, set these limits. The table says which ones exist in
code today and which ones are still planned.

| Guardrail | How | Status at `e6b593c` |
|---|---|---|
| Photos per job | `COUNTONCE_V1_MIN_PHOTOS` / `COUNTONCE_V1_MAX_PHOTOS` (defaults 2 / 32, `countonce/api/v1.py`); the site's own preflight asks for at least 6 (`web/src/lib/upload/preflight.ts`) | **in code** |
| Photo size | `COUNTONCE_V1_MAX_PHOTO_BYTES` (default 10 MiB) | **in code** |
| Requests per API key | `COUNTONCE_V1_RATE_LIMIT_PER_MIN` (default 60) | **in code** |
| Spend per key and in total | `COUNTONCE_V1_DAILY_SPEND_CAP_USD`, `COUNTONCE_V1_GLOBAL_DAILY_SPEND_CAP_USD` | **in code** |
| Static scenes only | `static_check: refuse` (default) fails a job with `ERR_MOVING_SCENE` when too many objects look like they moved | **in code** |
| Invite codes | COUNTONCE_INVITE_CODES: comma-separated list; uploads without a valid code are refused | planned, not in code |
| Daily job quota | COUNTONCE_DAILY_JOB_QUOTA: jobs per day across all users | planned, not in code |
| Per-IP rate limit | on the site's upload route, before sign-in | planned, not in code |

Recommended public policy: 3 to 20 photos of a **static** scene (nothing moves between photos), and
expect about one minute per job on a warm GPU. Set `COUNTONCE_V1_MIN_PHOTOS=3` and
`COUNTONCE_V1_MAX_PHOTOS=20` to match. The minute is a target, not a measured service time. The
closest measurement is a local laptop run (RTX 5070): v2 takes 46.0 s per tree at 10 photos and
77.6 s at 20, excluding upload, queueing and Modal cold start.
<!-- results/pivot_a_v4/cost.csv: co_v2_vggt pipeline_s_per_tree k=10, k=20 -->

The two planned variable names are not in code format above because no code reads them yet. When
they land, document them in [DEPLOY](DEPLOY.md#upload-guardrails-public-uploads) too, where
`tests/test_deploy_doc.py` checks every documented variable against the code.

## Not verified yet

- No image in `deploy/` has been built and no compose stack started; the files were checked for
  syntax only. Expect small fixes on the first build (package names, base-image tag).
- The Modal endpoint has been unit-tested with the SDK stubbed (`tests/test_modal_worker.py`), not
  deployed. Cold-start time and cost per job are unmeasured.
- GPU memory on T4 at the 32-photo cap is untested.
