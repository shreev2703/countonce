import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

const PAGES = [
  ["/research", "Counting from many views, once"],
  ["/benchmark", "Benchmark"],
  ["/how-it-works", "How it works"],
  ["/developers", "Developers"],
  ["/status", "Status"],
  ["/about", "About"],
  ["/privacy", "Privacy"],
] as const;

for (const [path, heading] of PAGES) {
  test(`${path} renders without placeholders or serious accessibility violations`, async ({ page }) => {
    await page.goto(path);
    await expect(page.getByRole("heading", { level: 1, name: heading })).toBeVisible();
    await expect(page.locator("body")).not.toContainText("TODO");
    const results = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"]).analyze();
    const serious = results.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
    expect(serious, JSON.stringify(serious, null, 2)).toEqual([]);
  });
}

test("how-it-works steps through to the count", async ({ page }) => {
  await page.goto("/how-it-works");
  for (let i = 0; i < 3; i++) await page.getByRole("button", { name: "Next stage" }).click();
  await expect(page.getByRole("heading", { level: 2, name: "Count" })).toBeVisible();
  await expect(page.getByRole("link", { name: "Explore this scene in 3D" })).toHaveAttribute("href", /^\/demo\/fruitnerf-tree-\d+$/);
});

test("status shows the worker state without signing in", async ({ page, request }) => {
  await request.post(`http://127.0.0.1:${process.env.MOCK_API_PORT ?? 4010}/__mock/reset`);
  await page.goto("/status");
  await expect(page.getByTestId("status-panel")).toContainText("Online");
  await expect(page.getByText("No finished jobs yet.")).toBeVisible();
});

test("benchmark shows measured tables or the empty state", async ({ page }) => {
  await page.goto("/benchmark");
  // results/ is local-only apart from the committed summary, so either state is valid.
  await expect(page.getByTestId("benchmark-empty").first().or(page.getByRole("region", { name: "Benchmark values" })).first()).toBeVisible();
});

test("benchmark shows the SparseCount leaderboard with submission instructions", async ({ page }) => {
  await page.goto("/benchmark");
  const board = page.getByTestId("leaderboard");
  await expect(board.getByRole("heading", { name: "SparseCount leaderboard" })).toBeVisible();
  const rows = board.getByTestId("leaderboard-row");
  await expect(rows).toHaveCount(7);
  await expect(board.getByRole("rowheader", { name: "fruitnerf:real" })).toBeVisible();
  // Phones stack the interval under the method name instead of using a column.
  if ((page.viewportSize()?.width ?? 0) >= 640) await expect(board.getByRole("columnheader", { name: "95% interval" })).toBeVisible();
  else await expect(rows.first()).toContainText(/\[\d+\.\d, \d+\.\d\]/);
  await expect(page.getByRole("banner").getByRole("link", { name: "Developers" })).toBeVisible();
  const v4 = rows.filter({ hasText: "CountOnce v4" });
  await expect(v4).toHaveCount(1);
  await expect(v4.getByRole("link", { name: "source" })).toHaveAttribute("href", /bench\/sparsecount/);
  const vlm = rows.filter({ hasText: "gemini-3.5-flash-lite" });
  await expect(vlm).toHaveCount(1);
  await expect(vlm).toContainText("2026-12-12");
  await expect(vlm).toContainText("0 unanswered, not imputed");
  await expect(board).toContainText("python -m bench.sparsecount.evaluate");
});

test("developers page has quick starts, MCP setup, limits, pricing and licences", async ({ page }) => {
  await page.goto("/developers");
  await expect(page.getByLabel("curl example")).toContainText("/v1/jobs");
  await expect(page.getByLabel("Python example")).toContainText("httpx.post");
  await expect(page.getByLabel("Claude Desktop config")).toContainText("countonce-mcp");
  await expect(page.getByTestId("limits")).toContainText("60 per minute");
  await expect(page.getByTestId("pricing")).toContainText("Free, with caps");
  await expect(page.getByTestId("licences")).toContainText("CC BY-NC 4.0");
  await expect(page.getByTestId("attribution")).toBeVisible();
  await page.getByRole("contentinfo").getByRole("link", { name: "Developers" }).click();
  await expect(page).toHaveURL(/\/developers$/);
});
