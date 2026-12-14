#!/usr/bin/env node
/**
 * Design-review captures of the flagship pages at 1440x900 and 390x844, plus a console / request
 * / overflow report per shot. Needs a running server (dev or `next start`):
 *
 *   BASE=http://127.0.0.1:3100 node scripts/capture-flagship.mjs [out-dir] [only-substring]
 *
 * Writes PNGs and report.json to out-dir (default ../docs/design-refs/master-<today>/).
 */
import { mkdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

import { chromium } from "@playwright/test";

const BASE = process.env.BASE ?? "http://127.0.0.1:3100";
const OUT = resolve(process.argv[2] ?? join("..", "docs", "design-refs", `master-${new Date().toISOString().slice(0, 10)}`));
const ONLY = process.argv[3] ?? "";
const VIEWPORTS = [
  { name: "1440x900", width: 1440, height: 900, mobile: false },
  { name: "390x844", width: 390, height: 844, mobile: true },
];

/** Scroll to a share of the hero runway, then let the eased playhead settle. */
const heroAt = (p) => async (page) => {
  await page.evaluate((p) => {
    const t = document.querySelector("[data-hero-track]");
    const run = t.offsetHeight - window.innerHeight;
    window.scrollTo({ top: t.offsetTop + run * p, behavior: "instant" });
  }, p);
  await page.waitForTimeout(2200);
};
const at = (selector, settle = 2500, offset = 0) => async (page) => {
  await page.locator(selector).first().scrollIntoViewIfNeeded();
  await page.evaluate(
    ([s, off]) => {
      const el = document.querySelector(s);
      if (el) window.scrollTo({ top: el.getBoundingClientRect().top + window.scrollY - off, behavior: "instant" });
    },
    [selector, offset],
  );
  await page.waitForTimeout(settle);
};

const SHOTS = [
  { slug: "home-hero-01-capture", url: "/", go: heroAt(0.08) },
  { slug: "home-hero-02-detect", url: "/", go: heroAt(0.38) },
  { slug: "home-hero-03-merge", url: "/", go: heroAt(0.66) },
  { slug: "home-hero-04-explore", url: "/", go: heroAt(0.95) },
  { slug: "home-sheet", url: "/", go: at("#sheet") },
  { slug: "home-3d-initial", url: "/", go: at("[data-testid='proof-stage']", 3500) },
  { slug: "home-3d-verify", url: "/", go: at("[data-testid='proof-stage']", 16000) },
  {
    slug: "home-3d-try",
    url: "/",
    go: async (page) => {
      await at("[data-testid='proof-stage']", 3000)(page);
      await page.getByTestId("stage-try").click();
      await at("[data-testid='proof-stage']", 3500)(page);
    },
  },
  { slug: "home-architecture", url: "/", go: at("#architecture") },
  { slug: "home-benchmark", url: "/", go: at("#benchmark") },
  { slug: "footer", url: "/", go: at("footer", 1500) },
  { slug: "how-it-works", url: "/how-it-works", go: async (page) => page.waitForTimeout(5000) },
  { slug: "how-it-works-diagrams", url: "/how-it-works", go: at("[data-testid='ring-map']", 1500) },
  { slug: "research-top", url: "/research", go: async (page) => page.waitForTimeout(1500) },
  { slug: "research-benchmarks-heatmap", url: "/research", go: at("[data-testid='pivot-heatmap']", 1500, 220) },
  { slug: "research-failure-autopsy", url: "/research", go: at("#failure-autopsy", 1500, 40) },
  { slug: "demo-fruitnerf-tree-01", url: "/demo/fruitnerf-tree-01", go: async (page) => page.waitForTimeout(9000) },
  { slug: "demo-fruitnerf-tree-01-object", url: "/demo/fruitnerf-tree-01?obj=10&rays=1", go: async (page) => page.waitForTimeout(9000) },
  { slug: "developers", url: "/developers", go: async (page) => page.waitForTimeout(1500) },
  { slug: "developers-docs", url: "/developers", go: at("#quickstart", 1500) },
];

mkdirSync(OUT, { recursive: true });
const browser = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] });
const report = [];
for (const vp of VIEWPORTS) {
  for (const shot of SHOTS) {
    if (ONLY && !shot.slug.includes(ONLY)) continue;
    const ctx = await browser.newContext({ viewport: { width: vp.width, height: vp.height }, deviceScaleFactor: 1, isMobile: vp.mobile, hasTouch: vp.mobile });
    const page = await ctx.newPage();
    const errors = [];
    const failed = [];
    page.on("console", (m) => (m.type() === "error" || m.type() === "warning") && errors.push(`${m.type()}: ${m.text()}`));
    page.on("pageerror", (e) => errors.push(String(e)));
    page.on("requestfailed", (r) => failed.push(`${r.url()} ${r.failure()?.errorText ?? ""}`));
    page.on("response", (r) => r.status() >= 400 && failed.push(`${r.status()} ${r.url()}`));
    await page.goto(BASE + shot.url, { waitUntil: "load" });
    await page.waitForLoadState("networkidle").catch(() => {});
    await shot.go(page);
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    const file = `${shot.slug}-${vp.name}.png`;
    if (shot.full) {
      // Walk the page once so lazy images (figures, thumbnails) are in before the full-page shot.
      await page.evaluate(async () => {
        for (let y = 0; y < document.documentElement.scrollHeight; y += window.innerHeight * 0.8) {
          window.scrollTo(0, y);
          await new Promise((r) => setTimeout(r, 120));
        }
        window.scrollTo(0, 0);
      });
      await page.waitForLoadState("networkidle").catch(() => {});
    }
    await page.screenshot({ path: join(OUT, file), fullPage: Boolean(shot.full) });
    report.push({ file, errors, failed, overflow });
    console.log(`${file}  errors=${errors.length} failed=${failed.length} overflow=${overflow}`);
    for (const e of [...errors, ...failed]) console.log(`   ${e.slice(0, 220)}`);
    await ctx.close();
  }
}
await browser.close();
writeFileSync(join(OUT, ONLY ? `report-${ONLY}.json` : "report.json"), JSON.stringify(report, null, 2));
