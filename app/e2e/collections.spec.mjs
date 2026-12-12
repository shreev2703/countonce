import { expect, test } from "@playwright/test";

const KEY = "co_e2e";

// Deterministic simulated collection: 20 spots, true counts 30..70, the model undercounts by ~15%.
function mulberry(a) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rnd = mulberry(20);
const SPOTS = Array.from({ length: 20 }, (_, i) => {
  const truth = 30 + Math.floor(rnd() * 41);
  const model = Math.round(truth * (0.85 + (rnd() - 0.5) * 0.06));
  return { name: `Tree ${i + 1}`, truth, model, area: i < 10 ? "North row" : "South row" };
});
const TRUTH_TOTAL = SPOTS.reduce((a, s) => a + s.truth, 0);

async function open(page) {
  await page.goto("/collections.html");
  await page.waitForSelector("html[data-ready='1']");
}

async function connect(page) {
  await page.addInitScript((key) => localStorage.setItem("countonce.settings", JSON.stringify({ api: "/v1", root: "", web: "/", key })), KEY);
}

test("20-spot collection: areas, spots, calibration, total + interval, export, offline persistence", async ({ page, context }) => {
  await connect(page);
  await context.grantPermissions(["geolocation"]);
  await context.setGeolocation({ latitude: 51.5, longitude: -0.12, accuracy: 12 });
  await open(page);

  await page.getByTestId("c-name").fill("Orchard");
  await page.getByTestId("c-label").fill("apples");
  await page.getByTestId("c-n").fill("20");
  await page.getByTestId("c-create").click();
  await expect(page.getByTestId("coll-name")).toHaveText("Orchard");

  // areas and spots through the UI (first spot with GPS), rest in bulk
  for (const area of ["North row", "South row"]) {
    await page.getByTestId("a-name").fill(area);
    await page.getByTestId("a-add").click();
  }
  await page.getByTestId("s-name").fill(SPOTS[0].name);
  await page.getByTestId("s-area").selectOption({ label: "North row" });
  await page.getByTestId("s-gps").check();
  await page.getByTestId("s-add").click();
  await expect(page.getByTestId("spot")).toHaveCount(1);
  await expect(page.getByTestId("spots")).toContainText("51.50000, -0.12000");

  await page.evaluate(async (spots) => {
    const { store } = window.__collections;
    const [c] = await store.list();
    const areas = Object.fromEntries(c.areas.map((a) => [a.name, a.id]));
    for (const s of spots.slice(1)) await store.addSpot(c.id, { name: s.name, areaId: areas[s.area] });
    // The camera flow records one model result per spot; count 12 of the 20 spots.
    const fresh = await store.get(c.id);
    for (const [i, s] of spots.slice(0, 12).entries()) {
      const w = Math.max(2, s.model * 0.1);
      await store.recordResult(c.id, fresh.spots[i].id, { count: s.model, interval: { low: s.model - 1.645 * w, high: s.model + 1.645 * w, level: 0.9 }, jobId: `j${i}` });
    }
  }, SPOTS);
  await page.reload();
  await page.waitForSelector("html[data-ready='1']");
  await page.getByTestId("open-Orchard").click();
  await expect(page.getByTestId("spot")).toHaveCount(20);
  await expect(page.getByTestId("no-total")).toBeVisible();

  // total without calibration
  await page.getByTestId("update-total").click();
  await expect(page.getByTestId("total")).toBeVisible();
  const uncorrected = Number(await page.getByTestId("total").textContent());
  await expect(page.getByTestId("basis")).toContainText("12 sampled, 0 hand-counted, 20 spots");

  // "hand-count this spot" calibration on 4 of the counted spots
  for (const [n, i] of [8, 9, 10, 11].entries()) {
    await expect(page.getByTestId("badge")).toHaveCount(n); // wait for the re-render after each save
    await page.getByTestId("cal-spot").selectOption({ index: 8 }); // list shrinks as spots are calibrated
    await page.getByTestId("cal-hand").fill(String(SPOTS[i].truth));
    await page.getByTestId("cal-save").click();
  }
  await expect(page.getByTestId("badge")).toHaveCount(4);
  await page.getByTestId("update-total").click();
  await expect(page.getByTestId("basis")).toContainText("8 sampled, 4 hand-counted");
  await expect(page.getByTestId("basis")).toContainText("model correction x1.1");
  const total = Number(await page.getByTestId("total").textContent());
  const [lo, hi] = (await page.getByTestId("interval").textContent()).match(/-?\d+/g).slice(-2).map(Number);
  expect(total).toBeGreaterThan(uncorrected); // the model undercounts, so calibration raises the total
  expect(Math.abs(total - TRUTH_TOTAL)).toBeLessThan(Math.abs(uncorrected - TRUTH_TOTAL));
  expect(lo).toBeLessThanOrEqual(TRUTH_TOTAL);
  expect(hi).toBeGreaterThanOrEqual(TRUTH_TOTAL);

  // validation
  await page.getByTestId("cal-hand").fill("");
  await page.getByTestId("cal-save").click();
  await expect(page.locator("#cal-error")).toContainText("Enter the number");

  // export
  const [csvDl] = await Promise.all([page.waitForEvent("download"), page.getByTestId("export-csv").click()]);
  const csv = (await (await import("node:fs/promises")).readFile(await csvDl.path(), "utf8")).split("\n");
  expect(csv[0]).toBe("collection,area,spot,lat,lon,gps_accuracy_m,model_count,low,high,hand_count,role,job_id,updated_at");
  expect(csv.filter((l) => l.startsWith("Orchard,")).length).toBe(20);
  expect(csv.filter((l) => l.includes(",calibration,")).length).toBe(4);
  expect(csv.filter((l) => l.includes(",uncounted,")).length).toBe(8);
  expect(csv.find((l) => l.startsWith("Orchard,North row,Tree 1,")), csv.slice(0,4).join(" / ")).toContain("51.5,-0.12,12");
  expect(csv.some((l) => l.startsWith("total,"))).toBe(true);
  const [jsonDl] = await Promise.all([page.waitForEvent("download"), page.getByTestId("export-json").click()]);
  const doc = JSON.parse(await (await import("node:fs/promises")).readFile(await jsonDl.path(), "utf8"));
  expect(doc.format).toBe("countonce-collection/1");
  expect(doc.spots).toHaveLength(20);
  expect(doc.total.total).toBeCloseTo(total, 0);

  // offline-first: collections persist in IndexedDB across reloads
  // (the app shell itself is cached by the service worker, covered in capture.spec.mjs)
  await page.reload();
  await page.waitForSelector("html[data-ready='1']");
  await page.getByTestId("open-Orchard").click();
  await expect(page.getByTestId("spot")).toHaveCount(20);
  await expect(page.getByTestId("total")).toHaveText(String(total));
});

test("offline: spots save, and the total says so instead of failing silently", async ({ page, context }) => {
  await connect(page);
  await open(page);
  await page.getByTestId("c-name").fill("Shop");
  await page.getByTestId("c-n").fill("5");
  await page.getByTestId("c-create").click();
  await page.getByTestId("s-name").fill("Shelf A");
  await page.getByTestId("s-add").click();
  await expect(page.getByTestId("spot")).toHaveCount(1);
  await page.evaluate(async () => {
    const { store } = window.__collections;
    const [c] = await store.list();
    await store.recordResult(c.id, c.spots[0].id, { count: 10, interval: { low: 8, high: 12, level: 0.9 } });
  });
  await page.reload();
  await page.waitForSelector("html[data-ready='1']");
  await page.getByTestId("open-Shop").click();
  await context.setOffline(true);
  await page.getByTestId("update-total").click();
  await expect(page.getByTestId("total-error")).toBeVisible();
  await context.setOffline(false);
  await expect(page.getByTestId("spot")).toHaveCount(1);
});

test("a spot can be counted with the camera and its result lands on the spot", async ({ page, request }) => {
  await request.get("/__mock/reset");
  await connect(page);
  await page.addInitScript(() => {
    navigator.mediaDevices.getUserMedia = async () => {
      const c = document.createElement("canvas");
      c.width = 640; c.height = 480;
      const ctx = c.getContext("2d");
      const draw = () => {
        for (let y = 0; y < 480; y += 8) for (let x = 0; x < 640; x += 8) {
          ctx.fillStyle = ((x + y) / 8) % 2 ? "#505050" : "#c0c0c0";
          ctx.fillRect(x, y, 8, 8);
        }
      };
      draw(); setInterval(draw, 50);
      return c.captureStream(20);
    };
  });
  await open(page);
  await page.getByTestId("c-name").fill("Rooms");
  await page.getByTestId("c-label").fill("chairs");
  await page.getByTestId("c-n").fill("12");
  await page.getByTestId("c-create").click();
  await page.getByTestId("s-name").fill("Kitchen");
  await page.getByTestId("s-add").click();
  await page.getByTestId("count-spot").click();
  await page.waitForSelector("html[data-ready='1']");
  await expect(page.getByTestId("prompt")).toHaveValue("chairs");
  await page.getByTestId("begin").click();
  await expect.poll(() => page.evaluate(() => document.getElementById("video").videoWidth)).toBeGreaterThan(0);
  for (const h of [10, 100]) {
    await page.evaluate((d) => window.dispatchEvent(Object.assign(new Event("deviceorientation"), { alpha: 360 - d })), h);
    await page.getByTestId("shutter").click();
  }
  await expect(page.getByTestId("count-chip")).toContainText("Count: 6");
  await page.getByTestId("done").click();
  await page.waitForURL(/collections\.html\?c=/);
  await expect(page.getByTestId("spots")).toContainText("6 (5-7)");
});
