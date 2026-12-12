import { expect, test } from "@playwright/test";

const KEY = "co_e2e";

/** Replace getUserMedia with a canvas stream whose look is set by window.__cam ('sharp'|'blur'|'dark'). */
async function mockCamera(page) {
  await page.addInitScript(() => {
    window.__cam = { mode: "sharp" };
    navigator.mediaDevices.getUserMedia = async () => {
      const c = document.createElement("canvas");
      c.width = 640;
      c.height = 480;
      const ctx = c.getContext("2d");
      const draw = () => {
        const m = window.__cam.mode;
        if (m === "sharp") {
          for (let y = 0; y < 480; y += 8) for (let x = 0; x < 640; x += 8) {
            ctx.fillStyle = ((x + y) / 8) % 2 ? "#505050" : "#c0c0c0";
            ctx.fillRect(x, y, 8, 8);
          }
          ctx.fillStyle = "#c33";
          ctx.fillRect(220, 160, 120, 100);
        } else {
          ctx.fillStyle = m === "dark" ? "#050505" : "#808080";
          ctx.fillRect(0, 0, 640, 480);
        }
      };
      draw();
      setInterval(draw, 50);
      return c.captureStream(20);
    };
  });
}

async function setup(page, { prompt = "apples" } = {}) {
  await mockCamera(page);
  await page.goto("/");
  await page.waitForSelector("html[data-ready='1']");
  await page.getByTestId("key").fill(KEY);
  if (prompt) await page.getByTestId("prompt").fill(prompt);
  await page.getByTestId("web").fill("/");
  await page.getByTestId("begin").click();
  await expect(page.getByTestId("camera")).toBeVisible();
  await expect.poll(() => page.evaluate(() => document.getElementById("video").videoWidth)).toBeGreaterThan(0);
}

const heading = (page, deg) =>
  page.evaluate((d) => window.dispatchEvent(Object.assign(new Event("deviceorientation"), { alpha: 360 - d })), deg);

const mock = async (request) => (await (await request.get("/__mock/state")).json()).sessions;

test.beforeEach(async ({ request }) => {
  await request.get("/__mock/reset");
});

test("is an installable PWA", async ({ page, request }) => {
  await page.goto("/");
  const href = await page.locator("link[rel=manifest]").getAttribute("href");
  const m = await (await request.get(`/${href}`)).json();
  expect(m.display).toBe("fullscreen");
  expect(m.start_url).toBeTruthy();
  for (const size of ["192x192", "512x512"]) expect(m.icons.some((i) => i.sizes === size)).toBe(true);
  await expect(page.locator("meta[name=viewport]")).toHaveAttribute("content", /viewport-fit=cover/);
  expect((await request.get("/sw.js")).ok()).toBe(true);
});

test("guided capture: ring, live count, next-view hint, Done -> result page", async ({ page, request }) => {
  await setup(page);
  await heading(page, 10);
  await page.getByTestId("shutter").click();
  await expect(page.getByTestId("n-photos")).toHaveText("1 photo");
  await expect(page.getByTestId("done")).toBeDisabled();
  await heading(page, 100);
  await page.getByTestId("shutter").click();
  await expect(page.getByTestId("n-photos")).toHaveText("2 photos");
  await expect(page.getByTestId("ring")).toHaveAttribute("data-filled", "2");
  await expect(page.locator("#ring path.on")).toHaveCount(2);
  // live count from the session API, then the NBV instruction computed from the result
  await expect(page.getByTestId("count-chip")).toContainText("Count: 6");
  await expect(page.getByTestId("hint-text")).toHaveText(/^(Step |Stay where you are)/);
  const [s] = await mock(request);
  expect(s.prompt).toBe("apples");
  expect(s.photos).toHaveLength(2);
  expect(s.photos[0]).toMatchObject({ type: "image/jpeg", magic: "ffd8" });
  await expect(page.getByTestId("done")).toBeEnabled();
  await page.getByTestId("done").click();
  await page.waitForURL(/\/jobs\/final$/);
  await expect(page.getByTestId("result-page")).toBeVisible();
});

test("blurry and dark frames are flagged; retake sends nothing, use-anyway does", async ({ page, request }) => {
  await setup(page);
  await page.evaluate(() => (window.__cam.mode = "blur"));
  await page.waitForTimeout(150);
  await page.getByTestId("shutter").click();
  await expect(page.getByTestId("quality")).toContainText("blurry");
  await page.getByTestId("retake").click();
  await expect(page.getByTestId("quality")).toBeHidden();
  await page.evaluate(() => (window.__cam.mode = "dark"));
  await page.waitForTimeout(150);
  await page.getByTestId("shutter").click();
  await expect(page.getByTestId("quality")).toContainText("dark");
  expect(await mock(request)).toHaveLength(0);
  await page.getByTestId("use-anyway").click();
  await expect(page.getByTestId("n-photos")).toHaveText("1 photo");
  await expect.poll(async () => (await mock(request))[0]?.photos.length).toBe(1);
});

test("no prompt: first photo asks for a 1-box exemplar", async ({ page, request }) => {
  await setup(page, { prompt: "" });
  await page.getByTestId("shutter").click();
  await expect(page.getByTestId("exemplar")).toBeVisible();
  await expect(page.getByTestId("ex-ok")).toBeDisabled();
  const r = await page.getByTestId("ex-canvas").boundingBox();
  await page.mouse.move(r.x + r.width * 0.3, r.y + r.height * 0.3);
  await page.mouse.down();
  await page.mouse.move(r.x + r.width * 0.5, r.y + r.height * 0.55, { steps: 5 });
  await page.mouse.up();
  await expect(page.getByTestId("ex-ok")).toBeEnabled();
  await page.getByTestId("ex-ok").click();
  await expect(page.getByTestId("camera")).toBeVisible();
  await expect.poll(async () => (await mock(request))[0]?.exemplar).toBeTruthy();
  const [s] = await mock(request);
  expect(s.exemplar.photo_index).toBe(0);
  const [x0, y0, x1, y1] = s.exemplar.box;
  expect(x1).toBeGreaterThan(x0);
  expect(y1).toBeGreaterThan(y0);
  expect(x1).toBeLessThanOrEqual(640);
  expect(y1).toBeLessThanOrEqual(480);
  expect(s.prompt).toBe("");
});

test("offline photos are queued and retried when the connection returns", async ({ page, context, request }) => {
  await setup(page);
  await context.setOffline(true);
  await page.getByTestId("shutter").click();
  await expect(page.getByTestId("n-photos")).toHaveText("1 photo");
  await expect(page.getByTestId("net")).toContainText("Offline: 1 photo waiting");
  expect(await mock(request)).toHaveLength(0);
  await context.setOffline(false);
  await expect.poll(async () => (await mock(request))[0]?.photos.length, { timeout: 15000 }).toBe(1);
  await expect(page.getByTestId("net")).toBeHidden();
});

test("server errors are retried with backoff", async ({ page, request }) => {
  await setup(page);
  await request.get("/__mock/fail?n=2");
  await page.getByTestId("shutter").click();
  await expect(page.getByTestId("net")).toBeVisible();
  await expect.poll(async () => (await mock(request))[0]?.photos.length, { timeout: 15000 }).toBe(1);
});
