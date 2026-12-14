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

test("landing has the proof stage, method strip, benchmark band and no Fuji numbers", async ({ page }) => {
  await page.goto("/");
  for (const name of ["Circle each apple once, across every photo.", "Pick any apple. See every photo that saw it.", "Three steps, every one checkable", "What we have measured, failures included", "For teams", "For developers", "For researchers"]) {
    await expect(page.getByRole("heading", { name })).toBeVisible();
  }
  await expect(page.getByTestId("by-k-chart")).toBeVisible();
  await expect(page.getByTestId("limits-box")).toHaveCount(1);
  // The old empty scope cards are gone; the roadmap is one honest footnote.
  await expect(page.getByText("Not measured", { exact: true })).toHaveCount(0);
  await expect(page.getByTestId("roadmap-note")).toContainText("not yet measured");
  const body = await page.locator("body").innerText();
  expect(body).not.toMatch(/Fuji|40\.1 apples|68\.2 apples|Numbers so far|Pre-fix/);
  await page.getByRole("link", { name: "Launch 3D workbench" }).click();
  await expect(page).toHaveURL(/\/demo\/fruitnerf-tree-01$/);
});

test("benchmark band: matched 70-scene Synth numbers, gate G-A and chart read-outs from the committed files", async ({ page }) => {
  await page.goto("/");
  const kpis = page.getByTestId("bench-kpis");
  await kpis.scrollIntoViewIfNeeded();
  for (const v of ["47.5%", "72.9%", "140.1%", "97.3%", "125.6%", "70 synthetic scenes"]) await expect(kpis).toContainText(v);
  await expect(page.getByTestId("gate-ga")).toContainText("not met");
  const chart = page.getByTestId("by-k-chart");
  await chart.getByRole("button", { name: "k=10" }).click();
  await expect(chart.getByTestId("k-tooltip")).toContainText("10 photos");
  await expect(chart.getByTestId("k-tooltip")).toContainText("47.5%");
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

test("proof stage: curated jumps light up the crop dock, and the toggle rolls 156 back to 171 sightings", async ({ page }) => {
  test.setTimeout(90_000);
  await page.goto("/");
  const stage = page.getByTestId("proof-stage");
  await stage.scrollIntoViewIfNeeded();
  await expect(stage.locator("canvas")).toBeVisible({ timeout: 30_000 });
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
