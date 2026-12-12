# CountOnce Capture (guided capture PWA)

Static, build-free PWA for iOS Safari and Android Chrome: full-screen camera, coverage ring,
blur/exposure check, a text prompt or a 1-box exemplar on the first photo, live count from the
`/v1` session API, a next-view arrow plus one-line instruction, an offline retry queue, and
`Done` -> the result page (`<result site>/jobs/<id>`).

```bash
cd app && npm install
npm run serve          # static files + a mock /v1 API on http://127.0.0.1:4200 (key: co_e2e)
npm test               # unit tests (node:test)
npm run test:e2e       # Playwright mobile e2e (Pixel 7 + iPhone 14 profiles, mocked camera)
```

Against a real API, serve `app/` over HTTPS (camera access needs a secure context) and open
`/?api=https://<api>/v1&root=https://<api>&web=https://<site>&key=co_...`. Settings are kept on
the device in `localStorage`. `root` is where the full `result.json` is fetched for the next-view
hint (`GET /jobs/{id}/result`); without it the hint falls back to the coverage ring.

Notes

- The next-view hint is the small heuristic ported from `web/src/lib/result-view/live.ts`, not the
  evaluated A7 policy (`countonce/nbv.py`); it gives directions, not distances.
- The iPhone e2e project emulates the iPhone viewport and UA on Chromium; real iOS Safari is not
  covered (WebKit is not installed here). Install to the home screen for full-screen mode.
