import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

test("home renders and has no serious accessibility violations", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Count it once");
  const results = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"])
    .analyze();
  const serious = results.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
  expect(serious, JSON.stringify(serious, null, 2)).toEqual([]);
});

test("landing has the proof stage, method strip, the stack section and no Fuji numbers", async ({ page }) => {
  await page.goto("/");
  for (const name of ["Circle each apple once, across every photo.", "Pick any apple. See every photo that saw it.", "Three steps, every one checkable", "Bring CountOnce to your stack"]) {
    await expect(page.getByRole("heading", { name })).toBeVisible();
  }
  // The audience strip is gone.
  for (const name of ["For teams", "For developers", "For researchers"]) await expect(page.getByRole("heading", { name })).toHaveCount(0);
  // Limits, gate G-A and the evidence numbers live on /research now.
  for (const id of ["limits-box", "gate-ga", "bench-kpis", "by-k-chart", "roadmap-note"]) await expect(page.getByTestId(id)).toHaveCount(0);
  const body = await page.locator("body").innerText();
  expect(body).not.toMatch(/Fuji|40\.1 apples|68\.2 apples|Numbers so far|Pre-fix|Not met|140\.1%/);
  await page.getByTestId("stage-open").click();
  await expect(page).toHaveURL(/\/demo\/fruitnerf-tree-01/);
});

test("stack section: the verified run, three ways to run CountOnce, and CTAs to developers and research", async ({ page }) => {
  await page.goto("/");
  const stack = page.getByTestId("stack");
  await stack.scrollIntoViewIfNeeded();
  await expect(stack.getByTestId("verified-run")).toContainText(/12 photos · 171 sightings\s*→\s*156 unique/);
  await expect(stack.getByTestId("stack-api")).toContainText("REST API & MCP");
  await expect(stack.getByTestId("stack-cli")).toContainText("Local Python CLI");
  await expect(stack.getByTestId("stack-selfhost")).toContainText(/Self-hosted Docker or serverless GPU/i);
  await expect(stack.getByTestId("stack-selfhost").getByRole("link")).toHaveAttribute("href", /SELF_HOSTING\.md$/);
  await expect(stack.getByRole("link", { name: "Read the research" })).toHaveAttribute("href", "/research");
  await stack.getByRole("link", { name: "For Developers" }).click();
  await expect(page).toHaveURL(/\/developers$/);
});

test("proof stage: the chapters follow the scroll, the active step is marked, and a click holds its chapter", async ({ page }) => {
  await page.goto("/");
  const stage = page.getByTestId("proof-stage");
  const chapter = (n: number) => stage.getByTestId(`stage-chapter-${n}`);
  // On a pin-sized window (PIN_QUERY in proof-stage.tsx) wait for hydration to switch the tour to the runway mapping.
  const pins = await page.evaluate(() => matchMedia("(min-width: 1024px) and (min-height: 680px) and (prefers-reduced-motion: no-preference)").matches);
  await expect(page.getByTestId("stage-runway")).toHaveAttribute("data-pinned", pins ? "true" : "false");
  // Put the stage at a given scroll progress: runwayProgress when the stage pins, else stageProgress.
  const scrollTo = (p: number) =>
    page.evaluate((p) => {
      const vh = innerHeight;
      const runway = document.querySelector<HTMLElement>("[data-testid=stage-runway]")!;
      if (runway.dataset.pinned === "true") {
        const top = runway.getBoundingClientRect().top + scrollY;
        window.scrollTo(0, top + p * (runway.offsetHeight - vh));
        return;
      }
      const el = document.querySelector<HTMLElement>("[data-testid=proof-stage]")!;
      const top = el.getBoundingClientRect().top + scrollY;
      const span = Math.max(1, el.offsetHeight - 0.35 * vh);
      window.scrollTo(0, top - 0.65 * vh + p * span);
    }, p);
  for (const [p, n] of [[0.1, 1], [0.37, 2], [0.62, 3], [0.9, 4]] as const) {
    await scrollTo(p);
    await expect(chapter(n)).toHaveAttribute("aria-current", "step");
    await expect(stage.getByTestId("stage-caption")).toContainText(`0${n}`);
  }
  // Earlier steps are marked done; the rail fills to the active one.
  await expect(chapter(1)).toHaveAttribute("data-done", "true");
  await expect(stage.getByTestId("stage-chapters")).toHaveAttribute("style", /--stage-step:\s*1/);
  // A click holds its chapter while the visitor stays put...
  await scrollTo(0.1);
  await expect(chapter(1)).toHaveAttribute("aria-current", "step");
  await chapter(3).click();
  await expect(chapter(3)).toHaveAttribute("aria-current", "step");
  await page.waitForTimeout(300);
  await expect(chapter(3)).toHaveAttribute("aria-current", "step");
  // ...and scrolling into another band hands the tour back to the scroll.
  await scrollTo(0.9);
  await expect(chapter(4)).toHaveAttribute("aria-current", "step");
});

test("contact sheet: 12 photos, loops on one merged object and a struck refusal, caption from the run", async ({ page }) => {
  await page.goto("/");
  const sheet = page.getByTestId("contact-sheet");
  await expect(sheet.locator("img")).toHaveCount(12);
  await expect(sheet.locator('[data-mark="kept"]')).not.toHaveCount(0);
  await expect(sheet.locator('[data-mark="refused"]')).toHaveCount(1);
  const caption = page.locator("#sheet figcaption");
  await expect(caption).toContainText(/Circled: object #\d+, kept in photos \d+ and \d+/);
  await expect(caption).toContainText(/refused, \d+\.\d px off/);
});

test("proof stage: the guided simulation hands over to Try it now, curated jumps fill the crop dock, the toggle rolls 156 back to 171", async ({ page }) => {
  test.setTimeout(90_000);
  await page.goto("/");
  const stage = page.getByTestId("proof-stage");
  await stage.scrollIntoViewIfNeeded();
  await expect(stage.locator("canvas")).toBeVisible({ timeout: 30_000 });
  // Simulation first: chapters, no picker.
  await expect(stage).toHaveAttribute("data-live", "false");
  await expect(stage.getByTestId("stage-chapter-1")).toBeVisible();
  await expect(stage.getByTestId("stage-pick-merged")).toHaveCount(0);
  await stage.getByTestId("stage-chapter-4").click();
  await expect(stage.getByTestId("stage-caption")).toContainText("refused");
  // Same canvas, no reload: the stage switches to interactive in place.
  const canvas = await stage.locator("canvas").elementHandle();
  await stage.getByTestId("stage-try").click();
  await expect(stage).toHaveAttribute("data-live", "true");
  expect(await stage.locator("canvas").elementHandle().then((c) => c?.evaluate((el, old) => el === old, canvas))).toBe(true);
  await stage.getByTestId("stage-pick-refused").click();
  await expect(stage.getByTestId("dock-summary")).toContainText("refused at");
  await expect(stage.getByTestId("dock-crops").locator("li")).not.toHaveCount(0);
  await stage.getByTestId("stage-pick-merged").click();
  await expect(stage.getByTestId("dock-summary")).toContainText("Merged");
  await expect(stage.getByTestId("dock-summary")).toContainText("px");
  await stage.getByTestId("stage-mode-sightings").click();
  await expect(stage.getByTestId("stage-count")).toContainText("171");
  await stage.getByTestId("stage-mode-merged").click();
  await expect(stage.getByTestId("stage-count")).toContainText("156");
  await expect(stage.getByTestId("stage-open")).toHaveAttribute("href", /\/demo\/fruitnerf-tree-01\?obj=\d+&rays=1/);
});

test("hero: chips step the film, the CTA scrolls to the stage, and the nav reaches research", async ({ page, isMobile }) => {
  await page.goto("/");
  const hero = page.getByTestId("hero");
  const chips = hero.getByTestId("hero-chips");
  await expect(chips.getByRole("button")).toHaveCount(4);
  await expect(chips.getByRole("button", { name: /Capture/ })).toHaveAttribute("aria-current", "step");
  await chips.getByRole("button", { name: /Merge/ }).click();
  await expect(chips.getByRole("button", { name: /Merge/ })).toHaveAttribute("aria-current", "step");
  await expect(hero.getByTestId("hero-telemetry")).toContainText("Concept illustration");
  await expect(hero.getByTestId("hero-telemetry")).toContainText("Overlaps merged · counted once");
  await expect(hero.getByTestId("hero-telemetry")).not.toContainText(/frame|\d+\s*\/\s*145/i);
  await chips.getByRole("button", { name: /Explore/ }).click();
  // Let the chip's smooth scroll land: clicking mid-glide would cut it short of the last beat.
  await expect(chips.getByRole("button", { name: /Explore/ })).toHaveAttribute("aria-current", "step");
  await expect(page.locator('[data-beat="3"]')).not.toHaveAttribute("inert");
  await expect.poll(() => page.evaluate(() => getComputedStyle(document.querySelector('[data-beat="3"]')!).opacity)).toBe("1");
  await hero.getByTestId("hero-cta").click();
  await expect(page.getByTestId("proof-stage")).toBeInViewport();
  // The header hides while scrolling down past the film; back at the top it is there again.
  await page.evaluate(() => window.scrollTo(0, 0));
  if (isMobile) await page.getByRole("button", { name: "Menu" }).click();
  await page.getByRole("navigation", { name: isMobile ? "Menu" : "Main" }).getByRole("link", { name: "Research" }).click();
  await expect(page).toHaveURL(/\/research$/);
  await expect(page.getByRole("heading", { level: 1, name: "Counting from many views, once" })).toBeVisible();
});

test("demo gallery lists the exported scenes", async ({ page }) => {
  await page.goto("/demo");
  await expect(page.getByRole("heading", { level: 1, name: "Demo gallery" })).toBeVisible();
  await expect(page.getByRole("link", { name: "synthetic test scene" })).toBeVisible();
});

test("demo gallery: one domain needs no filter, truth vs CountOnce, synthetic scenes last, and the v2 note", async ({ page }) => {
  await page.goto("/demo");
  const nav = page.getByRole("navigation", { name: "Filter by domain" });
  // Every exported scene is orchard fruit, so the domain filter is hidden.
  await expect(nav).toHaveCount(0);
  await expect(page.getByTestId("demo-version-note")).toContainText("v2");
  await expect(page.getByTestId("demo-version-note")).toContainText("v4");
  const cards = page.locator("article");
  await expect(cards.first().getByTestId("scene-kind")).toContainText("Real");
  await expect(cards.last().getByTestId("scene-kind")).toContainText("Synthetic");
  await expect(cards.first()).toContainText("hand count");
  await expect(cards.first()).toContainText("CountOnce");
  await expect(cards.first().locator("img")).toHaveAttribute("src", /poster/);

  // The domain query still filters when given directly.
  await page.goto("/demo?domain=Orchard%20fruit");
  for (const k of await page.getByTestId("scene-kind").allTextContents().then((a) => a.slice(0, -1))) expect(k).toContain("Orchard fruit");
  // Synthetic scenes stay visible, after the real ones.
  await expect(page.getByRole("heading", { name: /How merging works/ })).toBeVisible();
});
