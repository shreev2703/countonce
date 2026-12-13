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

test("landing has the purpose sections, the by-k chart and no Fuji numbers", async ({ page }) => {
  await page.goto("/");
  for (const name of ["Count anything you can walk around", "How it works", "For teams", "For developers", "For researchers"]) {
    await expect(page.getByRole("heading", { name })).toBeVisible();
  }
  await expect(page.getByTestId("by-k-chart")).toBeVisible();
  await expect(page.getByTestId("limits-box")).toHaveCount(1);
  const body = await page.locator("body").innerText();
  expect(body).not.toMatch(/Fuji|40\.1 apples|68\.2 apples|Numbers so far|Pre-fix/);
  await page.getByRole("link", { name: "Explore the interactive demo" }).click();
  await expect(page).toHaveURL(/\/demo\/fruitnerf-tree-01$/);
});

test("scope bento shows the measured Synth domains with the matched 70-scene numbers", async ({ page }) => {
  await page.goto("/");
  const synth = page.getByTestId("scope-synth");
  await synth.scrollIntoViewIfNeeded();
  await expect(synth).toContainText("simulation only");
  const bars = synth.getByTestId("scope-synth-bars");
  for (const v of ["97.3%", "125.6%", "140.1%"]) await expect(bars).toContainText(v);
  await expect(page.getByRole("heading", { name: "Real photos beyond fruit" })).toBeVisible();
});

test("research tab links the overview, method and benchmark pages", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("navigation", { name: "Main" }).getByRole("link", { name: "Research" }).click();
  await expect(page).toHaveURL(/\/research$/);
  const tabs = page.getByRole("navigation", { name: "Research sections" });
  await tabs.getByRole("link", { name: "Benchmark" }).click();
  await expect(page.getByRole("heading", { level: 1, name: "Benchmark" })).toBeVisible();
  await page.getByRole("navigation", { name: "Research sections" }).getByRole("link", { name: "Method" }).click();
  await expect(page.getByRole("heading", { level: 1, name: "How it works" })).toBeVisible();
});

test("demo gallery lists the exported scenes", async ({ page }) => {
  await page.goto("/demo");
  await expect(page.getByRole("heading", { level: 1, name: "Demo gallery" })).toBeVisible();
  await expect(page.getByRole("link", { name: "synthetic test scene" })).toBeVisible();
});

test("demo gallery filters by domain, shows truth vs CountOnce and puts synthetic scenes last", async ({ page }) => {
  await page.goto("/demo");
  const nav = page.getByRole("navigation", { name: "Filter by domain" });
  await expect(nav.getByRole("link", { name: "All domains" })).toHaveAttribute("aria-current", "true");
  const cards = page.locator("article");
  await expect(cards.first().getByTestId("scene-kind")).toContainText("Real");
  await expect(cards.last().getByTestId("scene-kind")).toContainText("Synthetic");
  await expect(cards.first()).toContainText("hand count");
  await expect(cards.first()).toContainText("CountOnce");
  await expect(cards.first().locator("img")).toHaveAttribute("src", /poster/);

  await nav.getByRole("link", { name: "Orchard fruit" }).click();
  await expect(page).toHaveURL(/domain=Orchard/);
  for (const k of await page.getByTestId("scene-kind").allTextContents().then((a) => a.slice(0, -1))) expect(k).toContain("Orchard fruit");
  // Synthetic scenes stay visible, after the real ones.
  await expect(page.getByRole("heading", { name: /How merging works/ })).toBeVisible();
});
