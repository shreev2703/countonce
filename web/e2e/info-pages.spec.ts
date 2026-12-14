import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

const PAGES = [
  ["/research", "Counting from many views, once"],
  ["/how-it-works", "From a handful of photos to one honest count."],
  ["/developers", "For Developers"],
  ["/status", "Status"],
  ["/about", "One researcher, every number checkable."],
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

for (const [label, fulfil] of [
  ["the proxy reports the API offline", { status: 200, body: { offline: true } }],
  ["a raw 502 reaches the browser", { status: 502, body: { error: { code: "ERR_API_UNREACHABLE", message: "The CountOnce API is not reachable", tip: null, retryable: true } } }],
] as const) {
  test(`status is calm, not an error, when ${label}`, async ({ page }) => {
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    page.on("console", (m) => m.type() === "error" && !/status of 502/.test(m.text()) && errors.push(m.text()));
    await page.route("**/api/backend/status", (r) => r.fulfill({ status: fulfil.status, contentType: "application/json", body: JSON.stringify(fulfil.body) }));
    await page.goto("/status");
    const down = page.getByTestId("status-down");
    await expect(down).toHaveAttribute("data-reason", "unreachable");
    await expect(down.getByRole("heading", { level: 2, name: "Uploads are offline right now." })).toBeVisible();
    await expect(down).toContainText("The demos and benchmark work.");
    await expect(down).toContainText("Showcase mode · local replay");
    await expect(down).toContainText("modal deploy deploy/modal_worker.py");
    await expect(down).not.toContainText(/502|error/i);
    await expect(down.getByRole("link", { name: "Open the 3D workbench" })).toHaveAttribute("href", "/demo/fruitnerf-tree-01");
    // Calm, not alarming: no red, no alert role.
    expect(await down.evaluate((el) => el.innerHTML)).not.toMatch(/rejected|coral|destructive/);
    await expect(down.getByRole("alert")).toHaveCount(0);
    expect(errors).toEqual([]);
    const results = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"]).analyze();
    const serious = results.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
    expect(serious, JSON.stringify(serious, null, 2)).toEqual([]);
  });
}

test("status lives in the footer, not the main nav", async ({ page, isMobile }) => {
  await page.goto("/");
  if (isMobile) await page.getByRole("button", { name: "Menu" }).click();
  const nav = page.getByRole("navigation", { name: isMobile ? "Menu" : "Main" });
  await expect(nav.getByRole("link", { name: "Research" })).toBeVisible();
  await expect(nav.getByRole("link", { name: "Status" })).toHaveCount(0);
  await expect(page.getByRole("navigation", { name: "Footer" }).getByRole("link", { name: "Status" })).toHaveAttribute("href", "/status");
});

test("unknown pages get an on-brand 404 with links to the demo, research and home", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  const resp = await page.goto("/no-such-page");
  expect(resp?.status()).toBe(404);
  await expect(page.getByRole("heading", { level: 1, name: "Nothing to count here." })).toBeVisible();
  await expect(page.getByTestId("not-found-demo")).toHaveAttribute("href", "/demo/fruitnerf-tree-01");
  await expect(page.getByTestId("not-found-research")).toHaveAttribute("href", "/research");
  await expect(page.getByTestId("not-found-home")).toHaveAttribute("href", "/");
  expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)).toBe(0);
  expect(errors).toEqual([]);
});

test("robots and sitemap: public pages and every demo scene in, the API and private pages out", async ({ request }) => {
  const robots = await (await request.get("/robots.txt")).text();
  for (const line of ["Allow: /", "Disallow: /api", "Disallow: /s/", "Disallow: /jobs"]) expect(robots).toContain(line);
  expect(robots).toMatch(/Sitemap: https?:\/\/\S+\/sitemap\.xml/);
  const map = await (await request.get("/sitemap.xml")).text();
  for (const path of ["/how-it-works", "/research", "/developers", "/demo", "/about", "/privacy", "/status"]) expect(map).toContain(`${path}</loc>`);
  for (const scene of ["fruitnerf-tree-01", "fruitnerf-tree-02", "fruitnerf-tree-03", "tiny"]) expect(map).toContain(`/demo/${scene}</loc>`);
  for (const hidden of ["/jobs", "/s/", "/api", "/signin", "/new", "/history"]) expect(map).not.toContain(`${hidden}</loc>`);
});

test("citations render as links, never as a client-reference error", async ({ page }) => {
  for (const path of ["/about", "/research", "/developers", "/"]) {
    const html = await (await page.request.get(path)).text();
    expect(html, path).not.toContain("Attempted to call");
  }
  const about = await (await page.request.get("/about")).text();
  // The e2e build sets NEXT_PUBLIC_REPO_PUBLIC=true (playwright.config.ts), so the repo is linked.
  expect(about).toContain("https://github.com/shreev2703/countonce/blob/main/CITATION.cff");
  const research = await (await page.request.get("/research")).text();
  expect(research).toContain("https://github.com");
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
  await expect(page.getByRole("contentinfo").getByRole("link", { name: "For Developers" })).toBeVisible();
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
  await page.getByRole("contentinfo").getByRole("link", { name: "For Developers" }).click();
  await expect(page).toHaveURL(/\/developers$/);
});

test("header: three zones, research highlighted on /research, and a footer with the film disclaimer", async ({ page, isMobile }) => {
  await page.goto("/research");
  const banner = page.getByRole("banner");
  // Phones fold the section links behind a Menu button.
  if (isMobile) await banner.getByRole("button", { name: "Menu" }).click();
  const main = banner.getByRole("navigation", { name: isMobile ? "Menu" : "Main" });
  for (const name of ["Home", "How it works", "Research", "For Developers"]) await expect(main.getByRole("link", { name, exact: true })).toBeVisible();
  await expect(main.getByRole("link", { name: "Home", exact: true })).not.toHaveAttribute("aria-current", "page");
  await expect(main.getByRole("link", { name: "Research" })).toHaveAttribute("aria-current", "page");
  await expect(banner.getByRole("link", { name: "CountOnce home" })).toHaveAttribute("href", "/");
  if (!isMobile) await expect(banner.getByRole("link", { name: /try demo/i })).toHaveAttribute("href", "/demo/fruitnerf-tree-01");
  const footer = page.getByRole("contentinfo");
  await expect(footer.getByTestId("film-disclaimer")).toContainText("AI-rendered studio illustration");
  // Utility row: about, support, privacy and the two profiles, which open in a new tab.
  const utility = footer.getByTestId("footer-utility");
  await expect(utility.getByRole("link", { name: "About & Works Cited" })).toHaveAttribute("href", "/about");
  await expect(utility.getByRole("link", { name: "Support" })).toHaveAttribute("href", "/about#support");
  await expect(utility.getByRole("link", { name: "Privacy" })).toHaveAttribute("href", "/privacy");
  const linkedin = utility.getByRole("link", { name: /LinkedIn/ });
  await expect(linkedin).toHaveAttribute("href", "https://www.linkedin.com/in/shreevbabu");
  await expect(linkedin).toHaveAttribute("target", "_blank");
  await expect(linkedin).toHaveAttribute("rel", "noopener noreferrer");
  await expect(footer.getByTestId("footer-wordmark")).toBeVisible();
  // The header's right side: GitHub and LinkedIn open in a new tab, Try demo goes to the real run.
  if (!isMobile) {
    const hl = banner.getByRole("link", { name: /LinkedIn/ });
    await expect(hl).toHaveAttribute("href", "https://www.linkedin.com/in/shreevbabu");
    await expect(hl).toHaveAttribute("rel", "noopener noreferrer");
    await expect(banner.getByRole("link", { name: /GitHub/ })).toHaveAttribute("href", /github\.com\/shreev2703\/countonce/);
  }
  await expect(footer.getByRole("navigation", { name: "Footer" }).getByRole("link", { name: "Research" })).toHaveAttribute("href", "/research");
});

test("about: author, method history, works cited with licences, and one support path shared with privacy", async ({ page }) => {
  await page.goto("/about");
  for (const id of ["author", "how-it-was-built", "works-cited", "support"]) await expect(page.locator(`#${id}`)).toHaveCount(1);
  const author = page.locator("#author");
  await expect(author).toContainText("Shreevatson Babu Sreegeetha");
  await expect(author).toContainText("Cal Poly");
  await expect(author.getByRole("link", { name: /LinkedIn/ })).toHaveAttribute("href", "https://www.linkedin.com/in/shreevbabu");
  const cited = page.locator("#works-cited");
  for (const work of ["FruitNeRF", "VGGT", "DINOv2", "CountGD++", "MapAnything", "SparseCount"]) await expect(cited).toContainText(work);
  await expect(page.getByTestId("noncommercial-note")).toContainText("CC BY-NC 4.0");
  // Privacy points its questions at the same support section.
  await page.goto("/privacy");
  await expect(page.locator("#contact").getByRole("link", { name: /support/i }).first()).toHaveAttribute("href", "/about#support");
});
