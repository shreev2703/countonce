import { expect, test } from "@playwright/test";

// Windows' "Animation effects" switch (and the OS settings like it) reports prefers-reduced-motion.
// The site does not branch on it: with it set, every animation still plays.
test.beforeEach(async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
});

test("the hero is the scroll film and its chips scroll the page", async ({ page }) => {
  await page.goto("/");
  const hero = page.getByTestId("hero");
  const chips = hero.getByTestId("hero-chips");
  await expect(chips.getByRole("button", { name: /Capture/ })).toHaveAttribute("aria-current", "step");
  await expect(hero.getByTestId("hero-motion-toggle")).toHaveCount(0);
  const y = await page.evaluate(() => window.scrollY);
  await chips.getByRole("button", { name: /Merge/ }).click();
  await expect(chips.getByRole("button", { name: /Merge/ })).toHaveAttribute("aria-current", "step");
  expect(await page.evaluate(() => window.scrollY)).toBeGreaterThan(y);
  await expect(hero.getByTestId("hero-canvas")).toHaveAttribute("data-live", "true", { timeout: 15_000 });
});

test("CSS transitions keep their length", async ({ page }) => {
  await page.goto("/research");
  const link = page.locator(".jumpbar-link").first();
  expect(await link.evaluate((e) => getComputedStyle(e).transitionDuration)).toBe("0.2s, 0.2s");
});

test("the proof stage tours as usual: chapters follow clicks and the merge rolls", async ({ page }) => {
  await page.goto("/");
  const stage = page.getByTestId("proof-stage");
  await stage.scrollIntoViewIfNeeded();
  await expect(stage.locator("canvas")).toBeVisible({ timeout: 30_000 });
  await stage.getByTestId("stage-chapter-3").click();
  await expect(stage.getByTestId("stage-chapter-3")).toHaveAttribute("aria-current", "step");
  await stage.getByTestId("stage-try").click();
  await expect(stage).toHaveAttribute("data-live", "true");
  await expect(stage.getByTestId("stage-count")).toContainText("156", { timeout: 10_000 });
});

test("the proof stage still pins on a desktop window", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.goto("/");
  await expect(page.getByTestId("stage-runway")).toHaveAttribute("data-pinned", "true");
  await expect(page.getByTestId("stage-skip")).toBeVisible();
});

test("research jump-bar clicks glide over many frames instead of jumping", async ({ page }) => {
  await page.goto("/research");
  await page.evaluate(() => {
    const w = window as unknown as { __ys: number[] };
    w.__ys = [];
    addEventListener("scroll", () => w.__ys.push(scrollY), { passive: true });
  });
  await page.getByRole("navigation", { name: "On this page" }).getByRole("link", { name: /Failure autopsy/ }).click();
  await expect(page).toHaveURL(/#failure-autopsy$/);
  // An instant jump fires one scroll event; a glide fires one per frame.
  await expect.poll(() => page.evaluate(() => new Set((window as unknown as { __ys: number[] }).__ys).size)).toBeGreaterThan(5);
});
