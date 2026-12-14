import { expect, test } from "@playwright/test";

// "Reduced motion, not zero motion": the film still follows the scroll, only the decorative motion
// goes (smooth scrolling, the copy's lift). A Pause film toggle, remembered across visits, freezes it.
test.beforeEach(async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
});

test("the film stays scroll-driven under reduced motion, without smooth scrolling", async ({ page }) => {
  await page.goto("/");
  const hero = page.getByTestId("hero");
  await expect(hero).toHaveAttribute("data-film", "scroll");
  await expect(hero.getByTestId("hero-canvas")).toBeVisible();
  expect(await page.evaluate(() => getComputedStyle(document.documentElement).scrollBehavior)).toBe("auto");
  const chips = hero.getByTestId("hero-chips");
  await expect(chips.getByRole("button", { name: /Capture/ })).toHaveAttribute("aria-current", "step");
  // Scrolling still advances the film and its copy.
  const runway = await page.evaluate(() => document.querySelector<HTMLElement>("[data-hero-track]")!.offsetHeight - innerHeight);
  await page.evaluate((y) => window.scrollTo(0, y), Math.round(runway * 0.62));
  await expect(chips.getByRole("button", { name: /Merge/ })).toHaveAttribute("aria-current", "step");
  await expect(hero.getByTestId("hero-telemetry")).toContainText(/sightings|unique/);
  // Chips jump at once instead of gliding.
  await chips.getByRole("button", { name: /Detect/ }).click();
  await expect(chips.getByRole("button", { name: /Detect/ })).toHaveAttribute("aria-current", "step");
});

test("Pause film freezes the hero in place and is remembered", async ({ page }) => {
  await page.goto("/");
  const hero = page.getByTestId("hero");
  const toggle = hero.getByTestId("hero-motion-toggle");
  await expect(toggle).toHaveText("Pause film");
  await expect(toggle).toHaveAttribute("aria-pressed", "false");
  await toggle.click();
  await expect(hero).toHaveAttribute("data-film", "static");
  await expect(toggle).toHaveText("Play film");
  await expect(toggle).toHaveAttribute("aria-pressed", "true");
  expect(await page.evaluate(() => localStorage.getItem("countonce:hero-film"))).toBe("static");

  // Static: the chips step the film without scrolling the page.
  const y = await page.evaluate(() => window.scrollY);
  const chips = hero.getByTestId("hero-chips");
  await chips.getByRole("button", { name: /Merge/ }).click();
  await expect(chips.getByRole("button", { name: /Merge/ })).toHaveAttribute("aria-current", "step");
  expect(await page.evaluate(() => window.scrollY)).toBe(y);

  await page.reload();
  await expect(page.getByTestId("hero")).toHaveAttribute("data-film", "static");
  await page.getByTestId("hero-motion-toggle").click();
  await expect(page.getByTestId("hero")).toHaveAttribute("data-film", "scroll");
  expect(await page.evaluate(() => localStorage.getItem("countonce:hero-film"))).toBeNull();
});

test("the proof stage holds still under reduced motion: no auto-orbit, the tour shows the verified merge", async ({ page }) => {
  await page.goto("/");
  const stage = page.getByTestId("proof-stage");
  await stage.scrollIntoViewIfNeeded();
  await expect(stage.locator("canvas")).toBeVisible({ timeout: 30_000 });
  await expect(stage.getByTestId("stage-chapter-4")).toHaveAttribute("aria-current", "step");
  await stage.getByTestId("stage-try").click();
  await expect(stage).toHaveAttribute("data-live", "true");
});
