import fs from "node:fs";
import path from "node:path";
import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

/**
 * UI8 visual QA: every public page at 1440x900 and 390x844 must load with no console
 * errors, no horizontal overflow and no axe violations (any impact). Screenshots go to
 * docs/design-refs/qa-<date>/ and results to results.json next to them.
 */
const DATE = process.env.QA_DATE ?? new Date().toISOString().slice(0, 10);
const OUT = path.resolve(process.cwd(), "../docs/design-refs", `qa-${DATE}`);
const SCENES = ["tiny", "fruitnerf-tree-01", "fruitnerf-tree-02", "fruitnerf-tree-03"];
const PAGES = [
  "/",
  "/demo",
  ...SCENES.map((s) => `/demo/${s}`),
  "/research",
  "/how-it-works",
  "/developers",
  "/status",
  "/about",
];
const VIEWPORTS = [
  { name: "1440x900", width: 1440, height: 900 },
  { name: "390x844", width: 390, height: 844 },
];

test.describe.configure({ mode: "default" });
test.setTimeout(120_000);

for (const vp of VIEWPORTS) {
  for (const url of PAGES) {
    test(`${url} @ ${vp.name}`, async ({ browser }) => {
      fs.mkdirSync(OUT, { recursive: true });
      const context = await browser.newContext({ viewport: { width: vp.width, height: vp.height } });
      const page = await context.newPage();
      const errors: string[] = [];
      page.on("console", (m) => {
        if (m.type() === "error") errors.push(m.text());
      });
      page.on("pageerror", (e) => errors.push(String(e)));
      const resp = await page.goto(url, { waitUntil: "load" });
      expect(resp?.status()).toBe(200);
      await page.waitForLoadState("networkidle").catch(() => {});
      await page.waitForTimeout(1500);

      const overflow = await page.evaluate(() => ({
        scroll: document.documentElement.scrollWidth,
        client: document.documentElement.clientWidth,
      }));
      const slug = url === "/" ? "home" : url.slice(1).replace(/\//g, "-");
      await page.screenshot({ path: path.join(OUT, `${slug}-${vp.name}.png`), fullPage: true });

      const axe = await new AxeBuilder({ page })
        .withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa", "best-practice"])
        .analyze();
      const violations = axe.violations.map((v) => ({
        id: v.id,
        impact: v.impact,
        nodes: v.nodes.slice(0, 3).map((n) => n.target.join(" ")),
      }));
      const result = {
        url,
        viewport: vp.name,
        consoleErrors: errors,
        overflow: overflow.scroll - overflow.client,
        axe: violations,
      };
      fs.writeFileSync(path.join(OUT, `${slug}-${vp.name}.json`), JSON.stringify(result, null, 2));
      await context.close();

      expect(errors, "console errors").toEqual([]);
      expect(overflow.scroll, "horizontal overflow").toBeLessThanOrEqual(overflow.client);
      expect(violations, "axe").toEqual([]);
    });
  }
}
