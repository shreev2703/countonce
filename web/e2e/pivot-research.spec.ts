import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

const finding = JSON.parse(readFileSync(join(process.cwd(), "content", "pivot_a_v4", "finding.json"), "utf8")).finding as string;

test("home stays positive: no limits there, and the footer labels the hero film as an illustration", async ({ page }) => {
  await page.goto("/");
  for (const id of ["limits-box", "gate-ga", "bench-kpis"]) await expect(page.getByTestId(id)).toHaveCount(0);
  // The opening film is labelled as an AI illustration, not a result; the disclaimer lives in the footer.
  await expect(page.getByTestId("film-disclaimer")).toContainText("AI-rendered studio illustration");
  // No caption under the film, and none of the real run's numbers on it: those start below.
  await expect(page.getByTestId("hero-caption")).toHaveCount(0);
  await expect(page.getByTestId("hero")).not.toContainText(/FruitNeRF|real run|171|156/);
  await expect(page.getByTestId("verified-run")).toContainText("171 sightings");
});

test("research: Current Limits & Next Engineering Steps carries gate G-A, the evidence numbers and the limits box", async ({ page }) => {
  await page.goto("/research#limitations");
  await expect(page.getByRole("heading", { level: 2, name: "Current Limits & Next Engineering Steps" })).toBeVisible();
  const kpis = page.getByTestId("bench-kpis");
  for (const v of ["47.5%", "72.9%", "140.1%", "97.3%", "125.6%", "70 synthetic scenes"]) await expect(kpis).toContainText(v);
  await expect(page.getByTestId("gate-ga")).toContainText(/not met/i);
  await expect(page.getByTestId("roadmap-note")).toContainText("not yet measured");
  const chart = page.getByTestId("by-k-chart");
  await chart.getByRole("button", { name: "k=10" }).click();
  await expect(chart.getByTestId("k-tooltip")).toContainText("10 photos");
  await expect(chart.getByTestId("k-tooltip")).toContainText("47.5%");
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
  await expect(page.getByRole("heading", { level: 1, name: "Counting from many views, once" })).toBeVisible();
  await expect(page.getByText("No results")).toHaveCount(0);
  const ids = await page.locator("section[aria-labelledby], section[data-testid]").evaluateAll((els) =>
    els.map((e) => e.getAttribute("data-testid") ?? e.getAttribute("aria-labelledby")),
  );
  // Overview, then every benchmark, then the failure autopsy (v5, G7), then the limits.
  const order = ["overview-title", "why-worse", "v4-results", "nbv-results", "benchmarks", "pivot-a", "fuji-appendix", "v5-result", "g7-result", "limitations-title", "limits-box"].map((id) =>
    ids.indexOf(id),
  );
  expect(order.every((i) => i >= 0)).toBe(true);
  expect([...order].sort((a, b) => a - b)).toEqual(order);
  await expect(page.getByTestId("by-k-chart")).toBeVisible();
  await expect(page.getByRole("heading", { name: "Why more photos made it worse" })).toBeVisible();
  await expect(page.getByRole("heading", { name: /Known limits|What CountOnce can't do yet/ })).toHaveCount(1);
  const appendix = page.getByTestId("fuji-appendix").locator("details").first();
  await expect(appendix).not.toHaveAttribute("open", "");
});

test("research jump bar links every part and follows the reader", async ({ page }) => {
  await page.goto("/research");
  const bar = page.getByRole("navigation", { name: "On this page" });
  for (const [name, id] of [["Overview", "overview"], ["Benchmarks", "benchmarks"], ["Failure autopsy", "failure-autopsy"], ["Limits & next steps", "limitations"]] as const)
    await expect(bar.getByRole("link", { name: new RegExp(name) })).toHaveAttribute("href", `#${id}`);
  await bar.getByRole("link", { name: /Failure autopsy/ }).click();
  await expect(page).toHaveURL(/#failure-autopsy$/);
  await expect(page.getByTestId("v5-result")).toContainText("72.9%");
  await expect(page.getByTestId("v5-result")).toContainText("60.0%");
  await expect(page.getByTestId("g7-result")).toContainText("66%");
  await expect(bar.getByRole("link", { name: /Failure autopsy/ })).toHaveAttribute("aria-current", "location");
  // The bar stays on screen while reading.
  await expect(bar).toBeInViewport();
});

test("/benchmark redirects to the benchmarks part of /research", async ({ page }) => {
  await page.goto("/benchmark");
  await expect(page).toHaveURL(/\/research#benchmarks$/);
  await expect(page.getByTestId("benchmarks")).toBeVisible();
});
