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
`vercel env add NEXT_PUBLIC_WORKER_URL`), then redeploy. When it is set, `/new` sends the chosen photos (images only, 2 to 64) straight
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

Send `images` (2 to 64 public http/https URLs) or `frames_b64` (base64 JPEGs), plus `prompt`; `assoc` is `v2` by default
and may be `v1`. The reply is the `result.json` payload.

## Optional: require a bearer token

`NEXT_PUBLIC_*` values are visible in the browser, so a token set there is not secret. Use the token only from a
server-side proxy.

```
modal secret create countonce-worker-token WORKER_TOKEN=<random string>
COUNTONCE_REQUIRE_TOKEN=1 modal deploy deploy/modal_worker.py
```

Callers then send `Authorization: Bearer <random string>`.

## Not verified here

The Modal SDK was not installed in the build environment, so the worker has been syntax-checked and its input
handling, CORS, auth and error codes unit-tested (`tests/test_modal_worker.py`, `web/src/lib/worker/client.test.ts`), but not deployed or run on a GPU. The first deploy may need small SDK adjustments.
Cold-start latency and cost: `TODO: fill from results`.
