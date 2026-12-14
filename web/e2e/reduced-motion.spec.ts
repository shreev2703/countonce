import { expect, test } from "@playwright/test";

// Reduced motion means the poster: one still hero screen, no frames fetched, chips that switch the
// copy in place. A Play film toggle, remembered across visits, opts back into the scroll film.
test.beforeEach(async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
});

test("the hero is the poster under reduced motion, without smooth scrolling", async ({ page }) => {
  const frames: string[] = [];
  page.on("request", (r) => r.url().includes("/hero/frames-") && frames.push(r.url()));
  await page.goto("/");
  const hero = page.getByTestId("hero");
  await expect(hero).toHaveAttribute("data-film", "static");
  await expect(hero.getByTestId("hero-poster")).toBeVisible();
  expect(await page.evaluate(() => getComputedStyle(document.documentElement).scrollBehavior)).toBe("auto");
  const chips = hero.getByTestId("hero-chips");
  await expect(chips.getByRole("button", { name: /Capture/ })).toHaveAttribute("aria-current", "step");
  // Chips switch the copy at once, without scrolling the page.
  const y = await page.evaluate(() => window.scrollY);
  await chips.getByRole("button", { name: /Merge/ }).click();
  await expect(chips.getByRole("button", { name: /Merge/ })).toHaveAttribute("aria-current", "step");
  await expect(hero.getByTestId("hero-telemetry")).toContainText("counted once");
  expect(await page.evaluate(() => window.scrollY)).toBe(y);
  await page.mouse.wheel(0, 600);
  await page.waitForTimeout(800);
  expect(frames).toEqual([]);
});

test("Play film opts into the scroll film and is remembered", async ({ page }) => {
  await page.goto("/");
  const hero = page.getByTestId("hero");
  const toggle = hero.getByTestId("hero-motion-toggle");
  await expect(toggle).toHaveText("Play film");
  await expect(toggle).toHaveAttribute("aria-pressed", "true");
  await toggle.click();
  await expect(hero).toHaveAttribute("data-film", "scroll");
  await expect(toggle).toHaveText("Pause film");
  await expect(toggle).toHaveAttribute("aria-pressed", "false");
  expect(await page.evaluate(() => localStorage.getItem("countonce:hero-film"))).toBe("play");

  // Opted in, scrolling advances the film and its copy.
  const runway = await page.evaluate(() => document.querySelector<HTMLElement>("[data-hero-track]")!.offsetHeight - innerHeight);
  await page.evaluate((y) => window.scrollTo(0, y), Math.round(runway * 0.62));
  await expect(hero.getByTestId("hero-chips").getByRole("button", { name: /Merge/ })).toHaveAttribute("aria-current", "step");

  await page.reload();
  await expect(page.getByTestId("hero")).toHaveAttribute("data-film", "scroll");
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.getByTestId("hero-motion-toggle").click();
  await expect(page.getByTestId("hero")).toHaveAttribute("data-film", "static");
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
