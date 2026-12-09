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

`modal deploy` prints the endpoint URL, shaped like `https://<workspace>--countonce-worker-worker-count.modal.run`.

## Point the Vercel frontend at it

In the Vercel project for `web/`, set `NEXT_PUBLIC_WORKER_URL` to that URL (Settings, Environment Variables, or
`vercel env add NEXT_PUBLIC_WORKER_URL`), then redeploy.

## Request

```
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
handling unit-tested, but not deployed or run on a GPU. The first deploy may need small SDK adjustments.
Cold-start latency and cost: `TODO: fill from results`.
