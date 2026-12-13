import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";

/**
 * Home hero, proof workbench and developer replay at 1440x900 and 390x844, with and without
 * reduced motion: no console errors, no failed requests, no horizontal overflow.
 */
const VIEWPORTS = [
  { name: "1440x900", width: 1440, height: 900 },
  { name: "390x844", width: 390, height: 844 },
];

function watch(page: Page): string[] {
  const problems: string[] = [];
  page.on("console", (m) => m.type() === "error" && problems.push(m.text()));
  page.on("pageerror", (e) => problems.push(String(e)));
  page.on("requestfailed", (r) => {
    // Next aborts speculative route prefetches when the page moves on; that is not a failure.
    if (r.failure()?.errorText !== "net::ERR_ABORTED") problems.push(`failed ${r.url()}`);
  });
  page.on("response", (r) => r.status() >= 400 && problems.push(`${r.status()} ${r.url()}`));
  return problems;
}

const overflow = (page: Page) => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);

/** Scroll to fraction `f` of the hero's sticky track. */
const scrollHero = (page: Page, f: number) =>
  page.evaluate((f) => {
    const track = document.querySelector<HTMLElement>("[data-hero-track]")!;
    const sticky = document.querySelector<HTMLElement>("[data-hero-sticky]")!;
    const top = track.getBoundingClientRect().top + window.scrollY - parseFloat(getComputedStyle(sticky).top);
    window.scrollTo(0, top + f * (track.offsetHeight - sticky.offsetHeight));
  }, f);

for (const vp of VIEWPORTS) {
  test.describe(vp.name, () => {
    test.use({ viewport: { width: vp.width, height: vp.height } });

    test("cinema hero scrubs the film with one beat at a time", async ({ page }) => {
      const problems = watch(page);
      const frames: string[] = [];
      page.on("request", (r) => r.url().includes("/hero/") && frames.push(r.url()));
      await page.goto("/");
      await expect(page.getByTestId("hero-poster")).toBeVisible();
      await expect(page.getByTestId("hero-canvas")).toHaveAttribute("data-live", "true", { timeout: 15_000 });
      await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
      const shown = () =>
        page.locator("[data-beat]").evaluateAll((els) => els.filter((e) => getComputedStyle(e).visibility === "visible" && Number(getComputedStyle(e).opacity) > 0.01).map((e) => e.getAttribute("data-beat")));
      const telemetry = page.getByTestId("hero-telemetry");
      for (const [f, beat, readout] of [[0.375, "1", "views"], [0.625, "2", "unique 3D objects"], [1, "3", null]] as const) {
        await scrollHero(page, f);
        await expect(page.locator(`[data-beat="${beat}"]`)).toBeVisible();
        await expect.poll(shown).toEqual([beat]);
        // The HUD readout names the real run and ticks with the scroll; it is gone on the last beat.
        if (readout) {
          await expect(telemetry).toHaveAttribute("data-on", "true");
          await expect(telemetry).toContainText(readout);
          await expect(telemetry).toContainText("FruitNeRF tree 1");
        } else await expect(telemetry).toHaveAttribute("data-on", "false");
      }
      await expect(page.locator('[data-beat="0"]')).toBeHidden();
      await expect(page.getByTestId("hero-caption")).toContainText("atmospheric intro");
      // Frames come straight from /hero, never through the image optimiser.
      expect(frames.some((u) => /\/hero\/frames-(desktop|mobile)\/frame_\d{4}\.webp$/.test(u))).toBe(true);
      expect(frames.filter((u) => u.includes("/_next/image"))).toEqual([]);
      expect(await overflow(page)).toBe(0);
      expect(problems).toEqual([]);
    });

    test("reduced motion: one screen, no runway, and an instant scrub control that drives the film", async ({ page }) => {
      await page.emulateMedia({ reducedMotion: "reduce" });
      const problems = watch(page);
      const assets: string[] = [];
      page.on("request", (r) => assets.push(r.url()));
      await page.goto("/");
      await page.mouse.wheel(0, 400);
      await page.waitForTimeout(1000);
      await expect(page.getByTestId("hero-poster")).toBeVisible();
      // Nothing beyond the poster (on portrait screens, mobile frame 0) is fetched until the visitor touches the scrubber.
      expect(assets.filter((u) => /\/hero\/frames-(desktop|mobile)\//.test(u) && !u.endsWith("/frames-mobile/frame_0000.webp"))).toEqual([]);
      await expect(page.locator('[data-beat="1"]')).toBeHidden();
      const hero = page.getByTestId("hero");
      const parts = [
        hero.getByRole("heading", { level: 1 }),
        hero.getByRole("link", { name: "Launch 3D workbench" }),
        hero.getByRole("link", { name: /research/i }),
        page.getByTestId("hero-motion-toggle"),
        page.getByTestId("hero-scrub"),
        page.getByTestId("hero-caption"),
      ];
      const boxes = [];
      for (const part of parts) {
        await expect(part).toBeVisible();
        boxes.push((await part.boundingBox())!);
      }
      for (const [i, a] of boxes.entries())
        for (const b of boxes.slice(i + 1)) {
          const hit = a.x < b.x + b.width - 1 && b.x < a.x + a.width - 1 && a.y < b.y + b.height - 1 && b.y < a.y + a.height - 1;
          expect(hit, JSON.stringify([a, b])).toBe(false);
        }
      expect(await overflow(page)).toBe(0);
      // Scrubbing is instant: the film goes live and the beats follow the slider, no scrolling needed.
      const scrub = page.getByTestId("hero-scrub").locator("input");
      await scrub.fill("620");
      await expect(page.getByTestId("hero-canvas")).toHaveAttribute("data-live", "true", { timeout: 15_000 });
      await expect(page.locator('[data-beat="2"]')).toBeVisible();
      await expect(page.getByTestId("hero-telemetry")).toContainText("unique 3D objects");
      await scrub.fill("1000");
      await expect(page.locator('[data-beat="3"]')).toBeVisible();
      await expect(page.locator('[data-beat="0"]')).toBeHidden();
      expect(await page.evaluate(() => window.scrollY)).toBeLessThan(600);
      expect(problems).toEqual([]);
    });

    test("reduced motion: the pill opts into the film for this tab and back out again", async ({ page }) => {
      await page.emulateMedia({ reducedMotion: "reduce" });
      const problems = watch(page);
      await page.goto("/");
      const pill = page.getByTestId("hero-motion-toggle");
      await expect(pill).toHaveText("Play scroll film");
      await pill.click();
      await expect(page.getByTestId("hero-canvas")).toHaveAttribute("data-live", "true", { timeout: 15_000 });
      await scrollHero(page, 1);
      await expect(page.locator('[data-beat="3"]')).toBeVisible();
      await page.getByTestId("hero-motion-toggle").click();
      await expect(page.getByTestId("hero-motion-toggle")).toHaveText("Play scroll film");
      await expect(page.getByTestId("hero-canvas")).toBeHidden();
      await expect(page.locator('[data-beat="0"]')).toBeVisible();
      expect(await page.evaluate(() => window.scrollY)).toBe(0);
      expect(problems).toEqual([]);
    });

    test("no motion pill without reduced motion, and no unused preloads from route prefetches", async ({ page }, info) => {
      test.skip(info.project.name !== "desktop" || vp.width !== 1440, "one run is enough: prefetch hints do not depend on the viewport");
      await page.emulateMedia({ reducedMotion: "no-preference" });
      const warnings: string[] = [];
      page.on("console", (m) => m.type() === "warning" && m.text().includes("preloaded") && warnings.push(m.text()));
      for (const path of ["/", "/research"]) {
        await page.goto(path);
        await page.mouse.wheel(0, 1200);
        await page.waitForTimeout(5000);
      }
      await page.goto("/");
      await expect(page.getByTestId("hero-motion-toggle")).toBeHidden();
      expect(warnings).toEqual([]);
    });

    for (const motion of ["no-preference", "reduce"] as const) {
      test(`workbench: sightlines, lenses, scrubber, ghost, deep links, exports (${motion})`, async ({ page }, info) => {
        // A 2.6x-DPR phone profile stretched to a desktop viewport renders WebGL in software (SwiftShader) here.
        test.setTimeout(info.project.name === "phone" && (page.viewportSize()?.width ?? 0) > 1000 ? 180_000 : 90_000);
        await page.emulateMedia({ reducedMotion: motion });
        const problems = watch(page);
        await page.goto("/demo/fruitnerf-tree-01?obj=7&rays=1");
        await expect(page.getByTestId("proof-summary")).toContainText("2 views");
        await expect(page.getByTestId("ray-label").filter({ hasText: /^\d+\.\d px$/ })).toHaveCount(2, { timeout: 20_000 });
        await expect(page.getByTestId("ray-label").filter({ hasText: "refused" }).first()).toBeAttached();
        await page.getByTestId("rays-toggle").uncheck();
        await expect(page.getByTestId("ray-label")).toHaveCount(0);
        await expect(page).toHaveURL(/rays=0/);
        await page.getByTestId("rays-toggle").check();

        for (const [lens, n] of [["uncertain", 39], ["merged", 15], ["single", 141], ["split", 12], ["all", 156]] as const) {
          await page.getByTestId(`lens-${lens}`).click();
          await expect(page.getByTestId("lens-help")).toContainText(`Showing ${n}.`);
        }

        await page.getByTestId("k-scrubber").fill("5");
        await expect(page.getByTestId("k-countonce")).toHaveText("51");
        await expect(page.getByTestId("k-sum")).toHaveText("54");
        await expect(page.getByTestId("k-max")).toHaveText("18");
        await expect(page.getByTestId("k-hand")).toHaveText("179");
        await expect(page).toHaveURL(/k=5/);
        await page.getByTestId("k-scrubber").fill("12");

        await page.getByTestId("ghost-toggle").check();
        await expect(page.getByTestId("ghost-hint")).toContainText("Step");
        await expect(page.getByTestId("ray-label").filter({ hasText: "next photo" })).toBeAttached();
        await expect(page).toHaveURL(/ghost=1/);

        await page.getByTestId("export-button").click();
        const download = async (id: string) => {
          const [file] = await Promise.all([page.waitForEvent("download"), page.getByTestId(id).click()]);
          return readFileSync(await file.path(), "utf8");
        };
        expect(JSON.parse(await download("export-coco")).annotations).toHaveLength(171);
        expect((await download("export-csv")).trim().split("\n")).toHaveLength(157);
        await page.getByTestId("export-python").click();
        await expect(page.getByTestId("python-code")).toContainText("/demo/fruitnerf-tree-01/result.json");
        expect(await overflow(page)).toBe(0);
        expect(problems).toEqual([]);
      });

      test(`developer replay runs both traces offline (${motion})`, async ({ page }) => {
        await page.emulateMedia({ reducedMotion: motion });
        const problems = watch(page);
        await page.goto("/developers");
        await page.waitForLoadState("networkidle");
        const calls: string[] = [];
        page.on("request", (r) => /\/(v1|api)\//.test(r.url()) && calls.push(r.url()));
        await page.getByTestId("sandbox-run").click();
        await expect(page.getByTestId("sandbox-result")).toContainText("156", { timeout: 15_000 });
        await expect(page.getByTestId("sandbox-body")).toContainText('"status": "done"');
        await page.getByTestId("sandbox-tab-mcp").click();
        await expect(page.getByTestId("sandbox-provenance")).toContainText("fake worker");
        await page.getByTestId("sandbox-run").click();
        await expect(page.getByTestId("sandbox-result")).toContainText("4", { timeout: 15_000 });
        expect(calls).toEqual([]);
        expect(await overflow(page)).toBe(0);
        expect(problems).toEqual([]);
      });
    }
  });
}
