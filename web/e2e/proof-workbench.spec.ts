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

    test("hero scrubs from sightings to merged objects", async ({ page }) => {
      const problems = watch(page);
      await page.goto("/");
      // Phones fetch the 3D scene on the first sign of use, so wait for hydration before giving one.
      await page.waitForLoadState("networkidle");
      await page.mouse.move(20, 300);
      await expect(page.getByTestId("hero-canvas")).toHaveCSS("opacity", "1", { timeout: 20_000 });
      await expect(page.getByTestId("hero-tally")).toHaveText("171");
      await scrollHero(page, 1);
      await expect(page.getByTestId("hero-tally")).toHaveText("156");
      await expect(page.locator('[data-beat="3"]')).toBeVisible();
      await expect(page.locator('[data-beat="0"]')).toBeHidden();
      expect(await overflow(page)).toBe(0);
      expect(problems).toEqual([]);
    });

    test("reduced motion: one static frame, no 3D, every caption in flow", async ({ page }) => {
      await page.emulateMedia({ reducedMotion: "reduce" });
      const problems = watch(page);
      const assets: string[] = [];
      page.on("request", (r) => assets.push(r.url()));
      await page.goto("/");
      await page.mouse.move(20, 300);
      await page.mouse.wheel(0, 400);
      await page.waitForTimeout(1500);
      await expect(page.getByTestId("hero-canvas")).toBeHidden();
      expect(assets.filter((u) => u.includes("points.bin"))).toEqual([]);
      // Captions, stage and photo grid must not sit on top of one another.
      const boxes = await page.locator("[data-beat], .hero-stage, .hero-photos").evaluateAll((els) =>
        els.map((e) => e.getBoundingClientRect().toJSON() as DOMRect),
      );
      expect(boxes).toHaveLength(6);
      for (const [i, a] of boxes.entries())
        for (const b of boxes.slice(i + 1)) {
          const overlap = a.left < b.right - 1 && b.left < a.right - 1 && a.top < b.bottom - 1 && b.top < a.bottom - 1;
          expect(overlap, JSON.stringify([a, b])).toBe(false);
        }
      expect(await overflow(page)).toBe(0);
      expect(problems).toEqual([]);
    });

    for (const motion of ["no-preference", "reduce"] as const) {
      test(`workbench: sightlines, lenses, scrubber, ghost, deep links, exports (${motion})`, async ({ page }) => {
        test.setTimeout(90_000);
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
