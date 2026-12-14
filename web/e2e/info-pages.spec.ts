import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

const PAGES = [
  ["/research", "Counting from many views, once"],
  ["/how-it-works", "From a handful of photos to one honest count."],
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

test("how-it-works: pipeline chapters, ring map, epipolar sketch, then the step-through", async ({ page }) => {
  await page.goto("/how-it-works");
  const stage = page.getByTestId("proof-stage");
  await stage.getByTestId("stage-chapter-3").click();
  await expect(stage.getByTestId("stage-caption")).toContainText("Triangulate");
  await stage.getByTestId("stage-chapter-1").click();
  await expect(stage.getByTestId("stage-caption")).toContainText("Capture");
  await expect(page.getByTestId("ring-map").locator("svg")).toBeVisible();
  await expect(page.getByTestId("epipolar").locator("svg")).toBeVisible();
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

test("status turns into showcase mode, not an error, when the backend does not answer", async ({ page }) => {
  await page.route("**/api/backend/status", (r) =>
    r.fulfill({
      status: 502,
      contentType: "application/json",
      body: JSON.stringify({ error: { code: "ERR_API_UNREACHABLE", message: "The CountOnce API is not reachable", tip: null, retryable: true } }),
    }),
  );
  await page.goto("/status");
  const down = page.getByTestId("status-down");
  await expect(down).toHaveAttribute("data-reason", "unreachable");
  await expect(down.getByRole("heading", { level: 2, name: "The GPU backend is not answering" })).toBeVisible();
  await expect(down).toContainText("Showcase mode · local replay");
  await expect(down).toContainText("modal deploy deploy/modal_worker.py");
  await expect(down).toContainText("docker/worker.Dockerfile");
  await expect(down).not.toContainText("502");
  await expect(down.getByRole("link", { name: "Open the 3D workbench" })).toHaveAttribute("href", "/demo/fruitnerf-tree-01");
  const results = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"]).analyze();
  const serious = results.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
  expect(serious, JSON.stringify(serious, null, 2)).toEqual([]);
});

test("benchmark shows measured tables or the empty state", async ({ page }) => {
  await page.goto("/research#benchmarks");
  await page.getByTestId("fuji-appendix").locator("summary").first().click();
  // results/ is local-only apart from the committed summary, so either state is valid.
  await expect(page.getByTestId("benchmark-empty").first().or(page.getByRole("region", { name: "Benchmark values" })).first()).toBeVisible();
});

test("benchmark shows the SparseCount leaderboard with submission instructions", async ({ page }) => {
  await page.goto("/research#benchmarks");
  const board = page.getByTestId("leaderboard");
  await expect(board.getByRole("heading", { name: "SparseCount leaderboard" })).toBeVisible();
  const rows = board.getByTestId("leaderboard-row");
  await expect(rows).toHaveCount(8);
  await expect(rows.filter({ hasText: "true cameras" })).toHaveCount(0);
  await expect(board.getByRole("rowheader", { name: "fruitnerf:real" })).toBeVisible();
  // Phones stack the interval under the method name instead of using a column.
  if ((page.viewportSize()?.width ?? 0) >= 640) await expect(board.getByRole("columnheader", { name: "95% interval" })).toBeVisible();
  else await expect(rows.first()).toContainText(/\[\d+\.\d, \d+\.\d\]/);
  await expect(page.getByRole("contentinfo").getByRole("link", { name: "Developers" })).toBeVisible();
  const v4 = rows.filter({ has: page.getByRole("rowheader", { name: /^CountOnce v4($|\s*\d+ photos)/ }) });
  await expect(v4).toHaveCount(1);
  await expect(v4.getByRole("link", { name: "source" })).toHaveAttribute("href", /bench\/sparsecount/);
  const vlm = rows.filter({ hasText: "gemini-3.5-flash-lite" });
  await expect(vlm).toHaveCount(1);
  await expect(vlm).toContainText("2026-12-12");
  await expect(vlm).toContainText("0 unanswered, not imputed");
  await expect(board).toContainText("python -m bench.sparsecount.evaluate");
});

test("benchmark compares every method on the same 70 Synth scenes", async ({ page }) => {
  await page.goto("/research#benchmarks");
  const matched = page.getByTestId("matched-synth");
  await expect(matched.getByRole("heading", { name: "Seven synthetic domains: the same 70 scenes" })).toBeVisible();
  await expect(matched.getByTestId("matched-row")).toHaveCount(6);
  // The numbers quoted in REPORT E4, the GATES G2 correction and paper section 8.
  const quoted: [string, string][] = [["CountOnce v4", "140.1%"], ["CountOnce v4, true cameras (control)", "125.6%"], ["Max of photos", "97.3%"], ["Median of photos", "79.5%"]];
  for (const [name, mape] of quoted)
    await expect(matched.getByRole("row", { name: new RegExp(`^${name.replace(/[()]/g, "\\$&")} `) })).toContainText(mape);
  await expect(matched).toContainText("G-A part 2 is not met");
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

test("header: three zones, research highlighted on /research, and a footer with the film disclaimer", async ({ page, isMobile }) => {
  await page.goto("/research");
  const banner = page.getByRole("banner");
  // Phones fold the section links behind a Menu button.
  if (isMobile) await banner.getByRole("button", { name: "Menu" }).click();
  const main = banner.getByRole("navigation", { name: isMobile ? "Menu" : "Main" });
  for (const name of ["How it works", "Research", "Developers"]) await expect(main.getByRole("link", { name })).toBeVisible();
  await expect(main.getByRole("link", { name: "Research" })).toHaveAttribute("aria-current", "page");
  await expect(banner.getByRole("link", { name: "CountOnce home" })).toHaveAttribute("href", "/");
  if (!isMobile) await expect(banner.getByRole("link", { name: /try demo/i })).toHaveAttribute("href", "/demo/fruitnerf-tree-01");
  const footer = page.getByRole("contentinfo");
  await expect(footer.getByTestId("film-disclaimer")).toContainText("atmospheric intro");
  await expect(footer.getByRole("navigation", { name: "Footer" }).getByRole("link", { name: "Research" })).toHaveAttribute("href", "/research");
});
