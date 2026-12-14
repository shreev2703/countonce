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
      // Phones fetch frames only after the first scroll or touch; larger screens once the page is idle.
      if (vp.width < 640) {
        await page.waitForTimeout(1500);
        expect(frames.filter((u) => u.includes("/frames-"))).toEqual([]);
        await scrollHero(page, 0.02);
      }
      await expect(page.getByTestId("hero-canvas")).toHaveAttribute("data-live", "true", { timeout: 15_000 });
      await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
      const shown = () =>
        page.locator("[data-beat]").evaluateAll((els) => els.filter((e) => getComputedStyle(e).visibility === "visible" && Number(getComputedStyle(e).opacity) > 0.01).map((e) => e.getAttribute("data-beat")));
      const telemetry = page.getByTestId("hero-telemetry");
      // The readout walks the idea in plain words, with no run named and no run's numbers.
      for (const [f, beat, readout] of [[0.375, "1", "same apples seen again"], [0.625, "2", "counted once"], [1, "3", "Each apple counted once"]] as const) {
        await scrollHero(page, f);
        await expect(page.locator(`[data-beat="${beat}"]`)).toBeVisible();
        await expect.poll(shown).toEqual([beat]);
        await expect(telemetry).toContainText(readout);
        await expect(page.getByTestId("hero")).not.toContainText(/real run|FruitNeRF|\b(171|162|156|179|178)\b|12 views|frame \d+|\bV\d\d\b/i);
      }
      await expect(page.locator('[data-beat="0"]')).toBeHidden();
      // One call to action on the last beat: down to the 3D stage.
      await expect(page.getByTestId("hero-cta")).toHaveAttribute("href", "#proof-stage");
      // No caption under the film; the footer says what the film is.
      await expect(page.getByTestId("hero-caption")).toHaveCount(0);
      await expect(page.getByTestId("film-disclaimer")).toContainText("AI-rendered studio illustration");
      // Frames come straight from /hero, never through the image optimiser; phones get the light set.
      const set = vp.width < 640 ? /\/hero\/frames-mobile-lite\/frame_\d{4}\.(avif|webp)$/ : /\/hero\/frames-(desktop|mobile)\/frame_\d{4}\.webp$/;
      expect(frames.some((u) => set.test(u))).toBe(true);
      expect(frames.filter((u) => u.includes("/_next/image"))).toEqual([]);
      expect(await overflow(page)).toBe(0);
      expect(problems).toEqual([]);
    });

    test("the hero's text never runs under the nav as the film scrolls away, in either direction", async ({ page }) => {
      const problems = watch(page);
      await page.goto("/");
      const runway = await page.evaluate(() => document.querySelector<HTMLElement>("[data-hero-track]")!.offsetHeight - innerHeight);
      const vh = vp.height;
      /** Visible hero text whose box reaches into the nav band, wherever the nav itself is. */
      const underNav = () =>
        page.evaluate(() => {
          const band = document.querySelector<HTMLElement>(".site-nav")!.offsetHeight;
          for (const n of document.querySelectorAll<HTMLElement>("[data-testid=hero] [data-nav-text]")) {
            const r = n.getBoundingClientRect();
            if (r.height === 0 || r.bottom <= 0 || r.top >= band) continue;
            let o = 1;
            for (let e: HTMLElement | null = n; e && e !== document.body; e = e.parentElement) {
              const cs = getComputedStyle(e);
              if (cs.visibility === "hidden" || cs.display === "none") o = 0;
              o *= Number.parseFloat(cs.opacity);
            }
            if (o > 0.02) return `${n.className} top=${Math.round(r.top)} opacity=${o.toFixed(2)}`;
          }
          return null;
        });
      const ys: number[] = [];
      for (let y = runway - 24; y <= runway + vh * 1.1; y += 16) ys.push(Math.round(y));
      for (const y of [...ys, ...ys.reverse()]) {
        await page.evaluate((v) => window.scrollTo(0, v), y);
        await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
        expect(await underNav(), `scrollY ${y}`).toBeNull();
      }
      expect(problems).toEqual([]);
    });

    test("reduced motion: the poster only, no frames fetched, chips step the copy in place", async ({ page }) => {
      await page.emulateMedia({ reducedMotion: "reduce" });
      const problems = watch(page);
      const frames: string[] = [];
      page.on("request", (r) => /\/hero\/(frames-|hud\.json)/.test(r.url()) && frames.push(r.url()));
      await page.goto("/");
      const hero = page.getByTestId("hero");
      await expect(hero).toHaveAttribute("data-film", "static");
      await expect(page.getByTestId("hero-poster")).toBeVisible();
      const parts = [hero.getByRole("heading", { level: 1 }), page.getByTestId("hero-motion-toggle"), page.getByTestId("hero-chips")];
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
      await page.mouse.wheel(0, 400);
      await page.getByTestId("hero-chips").getByRole("button", { name: /Merge/ }).click();
      await expect(page.locator('[data-beat="2"]')).toBeVisible();
      // Crossfade only: the incoming beat is never lifted.
      const lift = await page.locator('[data-beat="2"]').evaluate((e) => getComputedStyle(e).transform);
      expect(["none", "matrix(1, 0, 0, 1, 0, 0)"]).toContain(lift);
      await page.waitForTimeout(1000);
      expect(frames).toEqual([]);
      await expect(page.getByTestId("hero-canvas")).not.toHaveAttribute("data-live", "true");
      expect(await overflow(page)).toBe(0);
      expect(problems).toEqual([]);
    });

    test("reduced motion: Play film opts into the scroll film, and Pause film goes back to the poster", async ({ page }) => {
      await page.emulateMedia({ reducedMotion: "reduce" });
      const problems = watch(page);
      await page.goto("/");
      const pill = page.getByTestId("hero-motion-toggle");
      await expect(pill).toHaveText("Play film");
      await pill.click();
      await expect(page.getByTestId("hero")).toHaveAttribute("data-film", "scroll");
      await scrollHero(page, 0.05);
      await expect(page.getByTestId("hero-canvas")).toHaveAttribute("data-live", "true", { timeout: 15_000 });
      await expect(page.getByTestId("hero-motion-toggle")).toHaveText("Pause film");
      await page.evaluate(() => window.scrollTo(0, 0));
      await page.getByTestId("hero-motion-toggle").click();
      await expect(page.getByTestId("hero")).toHaveAttribute("data-film", "static");
      await page.getByTestId("hero-chips").getByRole("button", { name: /Explore/ }).click();
      await expect(page.locator('[data-beat="3"]')).toBeVisible();
      await expect(page.locator('[data-beat="0"]')).toBeHidden();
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
