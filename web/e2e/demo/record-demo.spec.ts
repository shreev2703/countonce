import { spawnSync } from "node:child_process";
import { mkdirSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { join, resolve } from "node:path";

import { expect, test, type Locator, type Page } from "@playwright/test";

/**
 * A ~13 s walkthrough of the proof workbench, saved as `demo-video/countonce-demo.webm`: the 3D
 * proof for one apple, a fly to the next one, every photo's detections merging into one count, and
 * the photos-used scrubber. `DEMO_NEW=1` appends the /new form filled with the scene's own photos
 * (not submitted: the mocked API's result is a fixture, not a real count).
 *
 * The clip is rendered frame by frame rather than screen-recorded: the page clock is paused and
 * advanced 1/30 s per frame, with a screenshot after each step, so every animation lands at a steady
 * 30 fps even where WebGL runs in software (WSL, CI). ffmpeg joins the frames.
 */
const SCENE = "fruitnerf-tree-01";
const FPS = 30;
const WITH_NEW = process.env.DEMO_NEW === "1";
const FFMPEG = process.env.FFMPEG ?? "ffmpeg";

/** A soft cursor with a press state, drawn in the page because screenshots carry no pointer. */
const CURSOR = () => {
  const mount = () => {
    const dot = document.createElement("div");
    dot.setAttribute("aria-hidden", "true");
    dot.style.cssText =
      "position:fixed;left:0;top:0;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;" +
      "background:rgba(255,255,255,.92);box-shadow:0 0 0 2px rgba(10,14,24,.55),0 4px 14px rgba(0,0,0,.35);" +
      "pointer-events:none;z-index:2147483647;transform:translate(-100px,-100px)";
    document.documentElement.appendChild(dot);
    let x = -100;
    let y = -100;
    const place = (s: number) => (dot.style.transform = `translate(${x}px,${y}px) scale(${s})`);
    addEventListener("pointermove", (e) => ((x = e.clientX), (y = e.clientY), place(e.buttons ? 0.78 : 1)), true);
    addEventListener("pointerdown", () => place(0.78), true);
    addEventListener("pointerup", () => place(1), true);
  };
  if (document.readyState === "loading") addEventListener("DOMContentLoaded", mount);
  else mount();
};

const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
const framesFor = (ms: number) => Math.max(1, Math.round((ms / 1000) * FPS));

/** Frame-stepped camera: each `shot` advances the page clock one frame and saves a screenshot. */
class Reel {
  private n = 0;
  readonly at = { x: 960, y: 540 };

  constructor(
    private readonly page: Page,
    readonly dir: string,
  ) {}

  get frames() {
    return this.n;
  }

  async shot() {
    await this.page.clock.runFor(1000 / FPS);
    const name = `${String(this.n++).padStart(5, "0")}.jpg`;
    await this.page.screenshot({ path: join(this.dir, name), type: "jpeg", quality: 95 });
  }

  async hold(ms: number) {
    for (let i = framesFor(ms); i > 0; i--) await this.shot();
  }

  /** Move the mouse along an eased path, one position per frame. */
  async glide(x: number, y: number, ms = 600) {
    const from = { ...this.at };
    const n = framesFor(ms);
    for (let i = 1; i <= n; i++) {
      const t = ease(i / n);
      this.at.x = from.x + (x - from.x) * t;
      this.at.y = from.y + (y - from.y) * t;
      await this.page.mouse.move(this.at.x, this.at.y);
      await this.shot();
    }
  }

  async glideTo(l: Locator, ms = 600) {
    const b = (await l.boundingBox())!;
    await this.glide(b.x + b.width / 2, b.y + b.height / 2, ms);
  }

  async click(l: Locator, ms = 600) {
    await this.glideTo(l, ms);
    await this.page.mouse.down();
    await this.hold(90);
    await this.page.mouse.up();
    await this.shot();
  }

  async drag(x: number, y: number, ms: number) {
    await this.page.mouse.down();
    await this.glide(x, y, ms);
    await this.page.mouse.up();
    await this.shot();
  }

  /** Scroll a container to `top`, eased, one step per frame. */
  async scroll(l: Locator, top: number, ms: number) {
    const from = await l.evaluate((el) => el.scrollTop);
    const n = framesFor(ms);
    for (let i = 1; i <= n; i++) {
      await l.evaluate((el, y) => (el.scrollTop = y), from + (top - from) * ease(i / n));
      await this.shot();
    }
  }

  async type(l: Locator, text: string, perChar = 70) {
    await l.focus();
    for (const ch of text) {
      await this.page.keyboard.type(ch);
      await this.hold(perChar);
    }
  }
}

/** Let time run normally (loading, network), then freeze it again for the next frames. */
async function live(page: Page, work: () => Promise<void>) {
  await page.clock.resume();
  await work();
  // The clock keeps running until the pause lands, so aim a little ahead of "now".
  await page.clock.pauseAt((await page.evaluate(() => Date.now())) + 1000);
}

test("record the proof walkthrough", async ({ page }, info) => {
  test.setTimeout(20 * 60_000);
  const out = resolve(info.config.rootDir, "../../demo-video/countonce-demo.webm");
  const frames = info.outputPath("frames");
  rmSync(frames, { recursive: true, force: true });
  mkdirSync(frames, { recursive: true });
  const reel = new Reel(page, frames);

  await page.addInitScript(CURSOR);
  await page.clock.install();

  await live(page, async () => {
    if (WITH_NEW) {
      // Sign in and load /new once off camera, so the recorded visit is warm.
      await page.goto("/signin?next=%2Fnew");
      await page.getByLabel("Test user name").fill("demo");
      await page.getByRole("button", { name: "Sign in as test user" }).click();
      await expect(page.getByTestId("file-input")).toBeAttached();
    }
    await page.goto(`/demo/${SCENE}?obj=7&rays=1`);
    const load = page.getByRole("button", { name: "Load 3D view" });
    if (await load.isVisible()) await load.click();
    await expect(page.getByTestId("viewer").locator("canvas")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId("ray-label").filter({ hasText: /^\d+\.\d px$/ })).toHaveCount(2, { timeout: 30_000 });
    await page.mouse.move(reel.at.x, reel.at.y);
    await page.waitForTimeout(3000); // points finish streaming in and the camera settles
  });

  // 1. The proof for apple #7: two kept sightlines and the refused candidates. Orbit a little.
  const vb = (await page.getByTestId("viewer").boundingBox())!;
  await reel.hold(500);
  await reel.glide(vb.x + vb.width * 0.3, vb.y + vb.height * 0.45, 600);
  await reel.drag(vb.x + vb.width * 0.36, vb.y + vb.height * 0.45, 1300);
  await reel.hold(300);

  // 2. Fly to the next apple.
  await reel.click(page.getByRole("button", { name: "Next object" }).first(), 700);
  await reel.hold(1100);

  // 3. Every photo's detections, then merged: 171 sightings become 156 apples.
  await reel.click(page.getByTestId("mode-sightings"), 600);
  await reel.hold(1100);
  await reel.click(page.getByTestId("mode-merged"), 450);
  await reel.hold(1000);

  // 4. Down the inspector to the scrubber: fewer photos, fewer apples found.
  const inspector = page.getByTestId("inspector");
  const ib = (await inspector.boundingBox())!;
  await reel.glide(ib.x + ib.width / 2, ib.y + ib.height * 0.55, 400);
  const scrubber = page.getByTestId("k-scrubber");
  // The scrubber ends up a third of the way down the panel, with the k chart below it.
  const goal = await scrubber.evaluate((el) => {
    const panel = el.closest<HTMLElement>("[data-testid=inspector]")!;
    const top = panel.scrollTop + el.getBoundingClientRect().top - panel.getBoundingClientRect().top - panel.clientHeight / 3;
    return Math.min(top, panel.scrollHeight - panel.clientHeight);
  });
  await reel.scroll(inspector, goal, 800);
  await reel.hold(150);

  const sb = (await scrubber.boundingBox())!;
  const max = Number(await scrubber.getAttribute("max"));
  const thumbX = (k: number) => sb.x + 8 + ((sb.width - 16) * (k - 1)) / (max - 1);
  const y = sb.y + sb.height / 2;
  await reel.glide(thumbX(max), y, 450);
  await page.mouse.down();
  await reel.glide(thumbX(2), y, 1500);
  await reel.hold(400);
  await reel.glide(thumbX(max), y, 1200);
  await page.mouse.up();
  await reel.hold(900);
  await expect(page.getByTestId("k-countonce")).toHaveText("156");

  if (WITH_NEW) {
    // 5. A new count: the scene's own photos, a prompt and one example box.
    await live(page, async () => {
      await page.goto("/new");
      const dir = join(info.config.rootDir, "../../public/demo", SCENE, "photos");
      const files = readdirSync(dir)
        .filter((f) => f.endsWith(".webp"))
        .sort()
        .map((f) => ({ name: f, mimeType: "image/webp", buffer: readFileSync(join(dir, f)) }));
      await page.getByTestId("file-input").setInputFiles(files);
      await expect(page.getByTestId("example-box-canvas")).toBeVisible();
      await page.waitForTimeout(1000);
    });
    await reel.hold(400);
    const prompt = page.getByTestId("prompt");
    await reel.click(prompt, 600);
    await reel.type(prompt, "apples");
    const box = page.getByTestId("example-box-canvas");
    const r = (await box.boundingBox())!;
    await reel.glide(r.x + r.width * 0.42, r.y + r.height * 0.38, 600);
    await reel.drag(r.x + r.width * 0.56, r.y + r.height * 0.58, 700);
    await expect(page.getByTestId("example-box")).toBeVisible();
    await expect(page.getByTestId("submit")).toBeEnabled();
    await reel.glideTo(page.getByTestId("submit"), 700);
    await reel.hold(1200);
  }

  mkdirSync(resolve(out, ".."), { recursive: true });
  const enc = spawnSync(
    FFMPEG,
    ["-y", "-loglevel", "error", "-framerate", String(FPS), "-i", join(frames, "%05d.jpg"), "-c:v", "libvpx-vp9", "-crf", "16", "-b:v", "0", "-pix_fmt", "yuv420p", "-row-mt", "1", out],
    { stdio: "inherit" },
  );
  expect(enc.error, `${FFMPEG} not found; install ffmpeg or set FFMPEG`).toBeUndefined();
  expect(enc.status).toBe(0);
  console.log(`demo video: ${out} (${reel.frames} frames, ${(reel.frames / FPS).toFixed(1)} s)`);
});
