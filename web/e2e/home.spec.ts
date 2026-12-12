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
