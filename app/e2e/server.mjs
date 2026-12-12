// Static server for app/ plus a mock of the /v1 session API, for the e2e tests and `npm run serve`.
import { createServer } from "node:http";
import { spawnSync } from "node:child_process";
import { readFile } from "node:fs/promises";
import { dirname, extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const PORT = Number(process.env.APP_PORT ?? 4200);
const KEY = "co_e2e";
const TYPES = {
  ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".png": "image/png",
  ".svg": "image/svg+xml", ".webmanifest": "application/manifest+json",
};

/** @type {Map<string, any>} */
const sessions = new Map();
const REPO = join(ROOT, "..");
const PY = process.env.COUNTONCE_PYTHON ?? (process.platform === "win32" ? "python" : join(REPO, ".venv/bin/python"));

/** The real A9 estimator (countonce.collection), same handler body as POST /collections/total. */
function collectionTotal(payload) {
  const code = [
    "import json,sys",
    "from countonce.collection import *",
    "b=json.load(sys.stdin)",
    "try:",
    " e=estimate_total([SpotCount(s['model_count'],s.get('model_sd',0)) for s in b['sampled']],b['n_spots'],[CalibrationSpot(c['model_count'],c['hand_count'],c.get('model_sd',0)) for c in b.get('calibration',[])],b.get('level',0.9))",
    " print(json.dumps(e.to_dict()))",
    "except CollectionError as x:",
    " print(json.dumps({'error':{'code':'ERR_INVALID_INPUT','message':str(x)}})); sys.exit(3)",
  ].join("\n");
  const r = spawnSync(PY, ["-c", code], { cwd: REPO, input: JSON.stringify(payload), encoding: "utf8" });
  return { status: r.status === 0 ? 200 : r.status === 3 ? 400 : 500, out: r.stdout ? JSON.parse(r.stdout) : { error: { code: "ERR_INTERNAL", message: r.stderr } } };
}
let failNext = 0; // answer the next N photo uploads with 503

function worldCameras(n) {
  // Cameras on a ring of radius 2 around the origin, y up; extrinsics are world-to-camera, camera y points down.
  const cams = [];
  for (let i = 0; i < n; i++) {
    const th = (i * Math.PI) / 8;
    const C = [2 * Math.cos(th), 0, 2 * Math.sin(th)];
    const f = [-C[0] / 2, 0, -C[2] / 2];
    const right = [f[1] * 0 - f[2] * 1, f[2] * 0 - f[0] * 0, f[0] * 1 - f[1] * 0]; // f x up
    const R = [right, [0, -1, 0], f];
    const t = R.map((r) => -(r[0] * C[0] + r[1] * C[1] + r[2] * C[2]));
    cams.push({ view: i, extrinsics: R.map((r, k) => [...r, t[k]]) });
  }
  return cams;
}

function resultFor(n) {
  const instances = [0, 1, 2].map((id) => ({
    id, xyz: [0.2 * id - 0.2, 0, 0.1], n_views: 1, seen_once: true, tri_angle_deg: null, members: [`0:${id}`],
  }));
  return { count: 3 * n, cameras: worldCameras(n), instances };
}

function json(res, status, body, headers = {}) {
  res.writeHead(status, { "Content-Type": "application/json", ...headers });
  res.end(JSON.stringify(body));
}

const err = (res, status, code, message, retryable = false) =>
  json(res, status, { error: { code, message, tip: null, retryable } });

async function body(req) {
  const chunks = [];
  for await (const c of req) chunks.push(c);
  return Buffer.concat(chunks);
}

function sessionOut(s) {
  const done = s.photos.length >= 2;
  return {
    id: s.id, status: s.status, n_photos: s.photos.length, latest_job_id: s.job,
    latest: s.job ? {
      id: s.job, status: done ? "done" : "queued", stage: done ? "counting" : "queued",
      result: done ? { count: 3 * s.photos.length, interval: { low: 3 * s.photos.length - 1, high: 3 * s.photos.length + 1, level: 0.9 }, warnings: [] } : null,
    } : null,
  };
}

const server = createServer(async (req, res) => {
  const url = new URL(req.url, "http://x");
  const p = url.pathname;
  if (p.startsWith("/__mock/")) {
    if (p === "/__mock/fail") failNext = Number(url.searchParams.get("n") ?? 1);
    if (p === "/__mock/state") return json(res, 200, { sessions: [...sessions.values()].map((s) => ({ ...s, photos: s.photos })) });
    if (p === "/__mock/reset") sessions.clear();
    return json(res, 200, { ok: true });
  }
  if (p === "/collections/total" && req.method === "POST") {
    if (req.headers.authorization !== `Bearer ${KEY}`) return err(res, 401, "ERR_AUTH", "bad API key");
    const r = collectionTotal(JSON.parse((await body(req)).toString() || "{}"));
    return json(res, r.status, r.out);
  }
  if (p.startsWith("/v1/") || /^\/jobs\/[^/]+\/result$/.test(p)) {
    if (req.headers.authorization !== `Bearer ${KEY}`) return err(res, 401, "ERR_AUTH", "bad API key");
    let m;
    if (p === "/v1/sessions" && req.method === "POST") {
      const b = JSON.parse((await body(req)).toString() || "{}");
      if (!b.prompt?.trim() && !b.exemplar) return err(res, 422, "ERR_BAD_QUERY", "give a text prompt or an exemplar");
      const s = { id: `s${sessions.size + 1}`, status: "open", prompt: b.prompt, exemplar: b.exemplar ?? null, photos: [], job: null };
      sessions.set(s.id, s);
      return json(res, 201, sessionOut(s));
    }
    if ((m = p.match(/^\/v1\/sessions\/([^/]+)\/photos$/)) && req.method === "POST") {
      const s = sessions.get(m[1]);
      const data = await body(req);
      if (!s) return err(res, 404, "ERR_NOT_FOUND", "no such session");
      if (failNext > 0) { failNext--; return err(res, 503, "ERR_UNAVAILABLE", "try again", true); }
      s.photos.push({ type: req.headers["content-type"], bytes: data.length, magic: data.subarray(0, 2).toString("hex") });
      if (s.photos.length >= 2) s.job = `j${s.photos.length}`;
      return json(res, 201, { session_id: s.id, photo_index: s.photos.length - 1, n_photos: s.photos.length, bytes: data.length, recount_job_id: s.job, cost_usd: 0.01 });
    }
    if ((m = p.match(/^\/v1\/sessions\/([^/]+)$/))) {
      const s = sessions.get(m[1]);
      return s ? json(res, 200, sessionOut(s)) : err(res, 404, "ERR_NOT_FOUND", "no such session");
    }
    if ((m = p.match(/^\/v1\/sessions\/([^/]+)\/finish$/)) && req.method === "POST") {
      const s = sessions.get(m[1]);
      if (!s) return err(res, 404, "ERR_NOT_FOUND", "no such session");
      if (s.photos.length < 2) return err(res, 422, "ERR_TOO_FEW_FRAMES", `need at least 2 photos, got ${s.photos.length}`);
      s.status = "finished";
      s.job = "final";
      return json(res, 200, sessionOut(s));
    }
    if ((m = p.match(/^\/jobs\/([^/]+)\/result$/))) {
      const s = [...sessions.values()].find((x) => x.job === m[1]);
      return s ? json(res, 200, resultFor(s.photos.length)) : err(res, 404, "ERR_NOT_FOUND", "no such job");
    }
    return err(res, 404, "ERR_NOT_FOUND", "no such route");
  }
  if (/^\/jobs\/[^/]+$/.test(p)) {
    res.writeHead(200, { "Content-Type": "text/html" });
    return res.end(`<!doctype html><title>Result</title><h1 data-testid="result-page">Result ${p.split("/")[2]}</h1>`);
  }
  const rel = normalize(p === "/" ? "/index.html" : p).replace(/^(\.\.[/\\])+/, "");
  try {
    const data = await readFile(join(ROOT, rel));
    const headers = { "Content-Type": TYPES[extname(rel)] ?? "application/octet-stream" };
    if (rel.endsWith("sw.js")) headers["Service-Worker-Allowed"] = "/";
    res.writeHead(200, headers);
    res.end(data);
  } catch {
    res.writeHead(404);
    res.end("not found");
  }
});

server.listen(PORT, "127.0.0.1", () => console.log(`capture app on http://127.0.0.1:${PORT}`));
