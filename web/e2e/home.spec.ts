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

test("numbers show measured values with the pre-fix label, and the demo link works", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("Pre-fix alignment — rerun in progress").first()).toBeVisible();
  // Fuji numbers come from the committed benchmark summary.
  await expect(page.getByText("40.1 apples")).toBeVisible();
  await expect(page.getByText("68.2 apples")).toBeVisible();
  await page.getByRole("link", { name: "Explore the interactive demo" }).click();
  await expect(page).toHaveURL(/\/demo\/tiny$/);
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
