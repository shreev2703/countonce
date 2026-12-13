import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

const finding = JSON.parse(readFileSync(join(process.cwd(), "content", "pivot_a_v4", "finding.json"), "utf8")).finding as string;

test("home shows the verified finding sentence, a real tree poster and the limits box", async ({ page }) => {
  await page.goto("/");
  // The landing page (B13) shows only the first sentence of finding.json; /research shows all of it.
  await expect(page.getByText(finding.split(". ")[0]!, { exact: false }).first()).toBeVisible();
  // The hero is a real tree run; its still frame and canvas replaced the old poster card.
  await expect(page.getByTestId("hero").getByRole("img", { name: /FruitNeRF apple tree/ })).toBeAttached();
  const box = page.getByTestId("limits-box");
  await expect(box.getByRole("heading", { name: "What CountOnce can't do yet" })).toBeVisible();
  for (const t of ["Static scenes only", "above about 300 objects", "mango and plum", "More than 10 photos", "gate G-A: not yet met"]) {
    await expect(box.getByText(t)).toBeVisible();
  }
});

test("research heatmap: hover values, method switch, table fallback, finding copy", async ({ page }) => {
  await page.goto("/research");
  await expect(page.getByText(finding, { exact: false }).first()).toBeVisible();
  await expect(page.getByTestId("limits-box")).toBeVisible();
  const map = page.getByTestId("pivot-heatmap");
  await expect(map.locator('[data-testid^="heat-fruitnerf_"]')).toHaveCount(36);
  const cell = map.getByTestId("heat-fruitnerf_real_tree_01-3");
  await expect(cell).toHaveText("64.7%"); // v4 at k=3, from per_tree.csv
  await cell.hover();
  const detail = map.getByTestId("heat-detail");
  await expect(detail).toContainText("Tracking 84.4%");
  await expect(detail).toContainText("hand count 179");
  await map.getByText("Tracking", { exact: true }).first().click();
  await expect(cell).toHaveText("84.4%");
  await map.getByText("Show as a table").click();
  await expect(map.getByRole("table", { name: /table/i }).or(map.locator("details table"))).toBeVisible();
  await expect(map.locator("details tbody tr")).toHaveCount(36);
  expect(await page.locator('img[src*="pivot_a_where_3d_beats_max"]').count()).toBe(0);
});

test("research page has no serious axe violations", async ({ page }) => {
  await page.goto("/research");
  const r = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa"]).analyze();
  expect(r.violations.filter((v) => v.impact === "serious" || v.impact === "critical")).toEqual([]);
});

test("research page order, no empty panels, single limits section, collapsed Fuji appendix", async ({ page }) => {
  await page.goto("/research");
  await expect(page.getByText("No results")).toHaveCount(0);
  const ids = await page.locator("section[aria-labelledby], section[data-testid]").evaluateAll((els) =>
    els.map((e) => e.getAttribute("data-testid") ?? e.getAttribute("aria-labelledby")),
  );
  const order = ["pivot-a", "why-worse", "v4-results", "nbv-results", "limits-box", "fuji-appendix"].map((id) => ids.indexOf(id));
  expect(order.every((i) => i >= 0)).toBe(true);
  expect([...order].sort((a, b) => a - b)).toEqual(order);
  await expect(page.getByTestId("by-k-chart")).toBeVisible();
  await expect(page.getByRole("heading", { name: "Why more photos made it worse" })).toBeVisible();
  await expect(page.getByRole("heading", { name: /Known limits|What CountOnce can't do yet/ })).toHaveCount(1);
  const appendix = page.getByTestId("fuji-appendix").locator("details").first();
  await expect(appendix).not.toHaveAttribute("open", "");
});
