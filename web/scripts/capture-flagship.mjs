#!/usr/bin/env node
/**
 * Design-review captures of the flagship pages at 1440x900 and 390x844, plus a console / request
 * / overflow report per shot. Needs a running server (dev or `next start`):
 *
 *   BASE=http://127.0.0.1:3100 node scripts/capture-flagship.mjs [out-dir] [only-substring]
 *
 * Writes PNGs and report.json to out-dir (default ../docs/design-refs/flagship-<today>/).
 */
import { mkdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

import { chromium } from "@playwright/test";

const BASE = process.env.BASE ?? "http://127.0.0.1:3100";
const OUT = resolve(process.argv[2] ?? join("..", "docs", "design-refs", `flagship-${new Date().toISOString().slice(0, 10)}`));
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
const at = (selector, settle = 2500) => async (page) => {
  await page.locator(selector).first().scrollIntoViewIfNeeded();
  await page.evaluate((s) => document.querySelector(s)?.scrollIntoView({ block: "start", behavior: "instant" }), selector);
  await page.waitForTimeout(settle);
};

const SHOTS = [
  { slug: "home-hero-00", url: "/", go: heroAt(0) },
  { slug: "home-hero-35", url: "/", go: heroAt(0.35) },
  { slug: "home-hero-65", url: "/", go: heroAt(0.65) },
  { slug: "home-hero-90", url: "/", go: heroAt(0.92) },
  { slug: "home-stage", url: "/", go: at("[data-testid='proof-stage']", 6000) },
  { slug: "home-architecture", url: "/", go: at("#architecture") },
  { slug: "home-benchmark", url: "/", go: at("#benchmark") },
  { slug: "home-full", url: "/", full: true, go: async (page) => page.waitForTimeout(1500) },
  { slug: "demo-fruitnerf-tree-01", url: "/demo/fruitnerf-tree-01?obj=10&rays=1", go: async (page) => page.waitForTimeout(7000) },
  { slug: "research", url: "/research", full: true, go: async (page) => page.waitForTimeout(1500) },
  { slug: "benchmark", url: "/benchmark", full: true, go: async (page) => page.waitForTimeout(1500) },
  { slug: "developers", url: "/developers", full: true, go: async (page) => page.waitForTimeout(1500) },
  { slug: "status", url: "/status", full: true, go: async (page) => page.waitForTimeout(1500) },
  { slug: "demo-gallery", url: "/demo", full: true, go: async (page) => page.waitForTimeout(1500) },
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
