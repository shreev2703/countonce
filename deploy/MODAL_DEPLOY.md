# Deploy the GPU worker on Modal

`deploy/modal_worker.py` runs VGGT + Grounding DINO on an L4 and scales to zero after 120 s idle, so an
idle worker costs nothing. Model weights are cached in the Modal Volume `countonce-hf-cache`; only the first
cold start downloads them. Related: [DEPLOY](../docs/DEPLOY.md).

## The 3 commands

```
pip install modal
modal setup
modal deploy deploy/modal_worker.py
```

`modal deploy` prints the endpoint URL, shaped like `https://<workspace>--countonce-worker-worker-web.modal.run`.

## Point the Vercel frontend at it

In the Vercel project for `web/`, set `NEXT_PUBLIC_WORKER_URL` to that URL (Settings, Environment Variables, or
`vercel env add NEXT_PUBLIC_WORKER_URL`), then redeploy. When it is set, `/new` sends the chosen photos (images only, 2 to 32; photos are downscaled in the browser to 1568 px) straight
to the worker and shows the count inline; when unset, `/new` uses the normal queue flow.

## CORS

The worker answers browser preflights (`OPTIONS`) itself. Pin it to your site at deploy time:

```
COUNTONCE_ALLOWED_ORIGINS=https://your-app.vercel.app modal deploy deploy/modal_worker.py
```

Comma-separate several origins. Unset means `*`, which is acceptable only because the worker uses a bearer
token and no cookies. A blocked origin shows in the browser as "Could not reach the GPU worker".

## Request

```
curl "$NEXT_PUBLIC_WORKER_URL/health"   # {"status": "ok"}
curl -X POST "$NEXT_PUBLIC_WORKER_URL" -H 'content-type: application/json' \
  -d '{"images": ["https://example.com/a.jpg", "https://example.com/b.jpg"], "prompt": "red apples", "assoc": "v2"}'
```

Send `images` (2 to 32 public http/https URLs) or `frames_b64` (base64 JPEGs), plus `prompt`; `assoc` is `v2` by default
and may be `v1`. The reply is the `result.json` payload.

## Optional: require a bearer token

`NEXT_PUBLIC_*` values are visible in the browser, so a token set there is not secret. Use the token only from a
server-side proxy.

```
modal secret create countonce-worker-token WORKER_TOKEN=<random string>
COUNTONCE_REQUIRE_TOKEN=1 modal deploy deploy/modal_worker.py
```

Callers then send `Authorization: Bearer <random string>`. With `COUNTONCE_REQUIRE_TOKEN=1`, a secret that
has no `WORKER_TOKEN` makes every count fail with 503 `token_not_configured` rather than leaving the endpoint
open. The token is compared in constant time.

## GPU class and a $0 budget cap

`COUNTONCE_MODAL_GPU` picks the GPU at deploy time (default `L4`; `A10G` and `T4` also work as Modal GPU
names), and `COUNTONCE_MODAL_SCALEDOWN_S` the idle window (default 120 s). These and the caps below are
written into the container's environment, so the in-container limits match what was deployed. Nothing
stays warm (`min_containers=0`). To cap the total bill, set a workspace spending limit in the Modal
dashboard; at your plan's included credit, the bill stays at $0. Details: [SELF_HOSTING](../docs/SELF_HOSTING.md#3b-gpu-on-modal-0-while-idle).

## Not verified here

The Modal SDK was not installed in the build environment, so the worker has been syntax-checked and its input
handling, CORS, auth and error codes unit-tested (`tests/test_modal_worker.py`, `web/src/lib/worker/client.test.ts`), but not deployed or run on a GPU. The first deploy may need small SDK adjustments.
Cold-start latency and cost: `TODO: fill from results`.

## Cost guardrails

All enforced before the GPU runs; rejections are typed (`detail: {code, message}`):

| Limit | Default (env override) | Rejection |
|---|---|---|
| Frames per job | 32 (`COUNTONCE_MAX_FRAMES`) | 422 `too_many_frames` / `too_few_frames` |
| Request body | 96 MiB | 413 `request_too_large` |
| One image | 25 MiB, 100 MP decode guard | 413 `image_too_large`, 422 `image_too_many_pixels` / `image_unreadable` |
| Image resolution | longer side downscaled to 1568 px | (resized, not rejected) |
| Concurrent jobs per container | 2 (`COUNTONCE_MAX_CONCURRENT`) | 429 `busy` + `Retry-After` |
| Containers (GPUs) | 3 (`COUNTONCE_MAX_CONTAINERS`) | Modal queues beyond this |

The web client (`web/src/lib/worker/client.ts`) mirrors these and surfaces them as `WorkerError`
kinds `invalid`, `too_large` and `busy`.

## Use it as the queue worker for the public `/v1` API

The `/v1` routes (`countonce serve-api`) put jobs on the queue; a worker started with the Modal runner sends
the sanitised photos to this endpoint and stores the returned `result.json`:

```
COUNTONCE_MODAL_URL=https://<workspace>--countonce-worker-worker-web.modal.run \
COUNTONCE_MODAL_TOKEN=<WORKER_TOKEN> countonce worker --db jobs.db --runner modal
```

Limits and the daily spend cap are `COUNTONCE_V1_*` env vars on the API process (see `countonce/api/v1.py`).
