import assert from "node:assert/strict";
import { test } from "node:test";
import { Coverage, sectorOf, headingFromEvent } from "../src/coverage.js";
import { suggestNextView, instructionFor } from "../src/nbv.js";
import { UploadQueue, isRetryable } from "../src/queue.js";
import { assessFrame } from "../src/quality.js";
import { resultUrl } from "../src/config.js";

function frame(w, h, f) {
  const d = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const v = f(x, y);
    d.set([v, v, v, 255], (y * w + x) * 4);
  }
  return d;
}

test("quality: sharp passes, flat is blurry, black is dark, white is bright", () => {
  const sharp = assessFrame(frame(64, 48, (x, y) => ((x + y) % 2 ? 80 : 180)), 64, 48);
  assert.ok(sharp.ok, sharp.issues.join());
  const flat = assessFrame(frame(64, 48, () => 128), 64, 48);
  assert.match(flat.issues.join(), /blurry/);
  assert.match(assessFrame(frame(64, 48, (x, y) => ((x + y) % 2 ? 0 : 6)), 64, 48).issues.join(), /dark/);
  assert.match(assessFrame(frame(64, 48, (x, y) => ((x + y) % 2 ? 250 : 255)), 64, 48).issues.join(), /bright/);
});

test("coverage: sectors from heading, fallback fills in order, nextEmpty", () => {
  assert.equal(sectorOf(0), 0);
  assert.equal(sectorOf(359), 11);
  assert.equal(sectorOf(-10), 11);
  assert.equal(headingFromEvent({ alpha: 90 }), 270);
  assert.equal(headingFromEvent({ webkitCompassHeading: 45, alpha: 1 }), 45);
  const c = new Coverage();
  c.mark();
  c.mark();
  assert.equal(c.count, 2);
  assert.ok([2, 11].includes(c.nextEmpty())); // no heading: nearest free sector
  c.setHeading(95);
  assert.equal(c.mark(), 3);
  c.mark(); // same sector again does not add
  assert.equal(c.count, 3);
  assert.equal(c.fraction, 3 / 12);
});

test("queue: retries retryable errors in order, drops permanent ones", async () => {
  const sent = [];
  const dropped = [];
  let offline = true;
  const timers = [];
  const q = new UploadQueue({
    send: async (it) => {
      if (offline) throw Object.assign(new Error("net"), { status: null });
      if (it.bad) throw Object.assign(new Error("bad"), { status: 415 });
      sent.push(it.n);
    },
    onDropped: (it) => dropped.push(it.n),
    setTimer: (fn) => timers.push(fn),
  });
  await q.add({ n: 1 });
  await q.add({ n: 2, bad: true });
  await q.add({ n: 3 });
  assert.deepEqual(sent, []);
  assert.equal(q.pending, 3);
  assert.ok(timers.length >= 1);
  await new Promise((r) => setTimeout(r, 5)); // let the in-flight flush settle
  offline = false;
  await q.flush();
  assert.deepEqual(sent, [1, 3]);
  assert.deepEqual(dropped, [2]);
  assert.equal(q.pending, 0);
  assert.ok(isRetryable({ status: 429 }) && isRetryable({ status: 503 }) && !isRetryable({ status: 422 }));
});

test("nbv: instruction wording and a suggestion from a result", () => {
  // camera at (2,0,0) looking at the origin; world +y up, camera y down
  const ext = [[0, 0, 1, -0], [0, -1, 0, 0], [-1, 0, 0, 2]].map((r, i) => (i === 0 ? [0, 0, -1, 0] : r));
  const text = instructionFor(ext, [0, 0, 2], [0, 0, 0]);
  assert.match(text, /^(Step|Stay)/);
  assert.equal(suggestNextView({ cameras: [], instances: [] }), null);
  const solid = { cameras: [{ view: 0, extrinsics: ext }], instances: [{ id: 0, xyz: [0, 0, 0], n_views: 4, tri_angle_deg: 60, members: [] }] };
  assert.equal(suggestNextView(solid), null);
  const once = { cameras: [{ view: 0, extrinsics: ext }], instances: [{ id: 0, xyz: [0, 0, 0], n_views: 1, seen_once: true, members: ["0:0"] }] };
  const hint = suggestNextView(once);
  assert.match(hint.instruction, /\.$/);
  assert.deepEqual(hint.helps, [0]);
});

test("result url", () => {
  assert.equal(resultUrl("https://x.io/", "a b"), "https://x.io/jobs/a%20b");
  assert.equal(resultUrl("", "j1"), "/jobs/j1");
});

import { CollectionStore, MemoryKv, calibrationCandidates, sdFromInterval, toCsv, toJson, totalRequest } from "../src/collections.js";

test("collections: spots, optional GPS, per-spot results, calibration split, request body", async () => {
  const st = new CollectionStore({ kv: new MemoryKv(), now: () => "2026-01-01T00:00:00Z" });
  const c = await st.create({ name: "Orchard", label: "apples", nSpots: 3 });
  const a = await st.addArea(c.id, "North");
  const s1 = await st.addSpot(c.id, { areaId: a.id, name: "T1", gps: { lat: 1, lon: 2, accuracy: 5 } });
  const s2 = await st.addSpot(c.id, { name: "T2", gps: { lat: NaN, lon: 2 } });
  const s3 = await st.addSpot(c.id, {});
  assert.equal(s2.gps, null);
  assert.equal(s3.name, "Spot 3");
  await assert.rejects(() => st.addSpot(c.id, { name: "extra" }), /only 3 spots/);
  await assert.rejects(() => st.addSpot(c.id, { areaId: "nope", name: "x" }), /No such area/);
  assert.equal(totalRequest(await st.get(c.id)), null);
  await assert.rejects(() => st.setHandCount(c.id, s1.id, 5), /camera first/);
  const iv = { low: 8, high: 12, level: 0.9 };
  await st.recordResult(c.id, s1.id, { count: 10, interval: iv, jobId: "j1" });
  await st.recordResult(c.id, s2.id, { count: 20 });
  await st.setHandCount(c.id, s1.id, 12);
  const req = totalRequest(await st.get(c.id));
  assert.equal(req.n_spots, 3);
  assert.deepEqual(req.sampled, [{ model_count: 20, model_sd: 0 }]);
  assert.equal(req.calibration[0].hand_count, 12);
  assert.ok(Math.abs(req.calibration[0].model_sd - 4 / (2 * 1.645)) < 1e-9);
  assert.deepEqual(calibrationCandidates(await st.get(c.id)).map((s) => s.id), [s2.id]);
  await assert.rejects(() => st.setHandCount(c.id, s2.id, 1.5), /whole number/);
  await st.saveTotal(c.id, { total: 40, interval: { low: 30, high: 50, level: 0.9 } });
  await st.recordResult(c.id, s3.id, { count: 5 });
  assert.equal((await st.get(c.id)).total, null, "a new result invalidates the saved total");
  assert.equal(sdFromInterval(null), 0);
});

test("collections: CSV quotes fields, JSON carries a format tag", async () => {
  const st = new CollectionStore({ kv: new MemoryKv(), now: () => "t" });
  const c = await st.create({ name: 'Mum, "Dad"', nSpots: 1 });
  const s = await st.addSpot(c.id, { name: "a\nb" });
  await st.recordResult(c.id, s.id, { count: 3, interval: { low: 2, high: 4, level: 0.9 } });
  const full = await st.get(c.id);
  const csv = toCsv(full);
  assert.match(csv, /^collection,area,spot,/);
  assert.ok(csv.includes('"Mum, ""Dad""",,"a\nb"'));
  assert.equal(JSON.parse(toJson(full)).format, "countonce-collection/1");
});
