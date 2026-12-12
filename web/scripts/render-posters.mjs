#!/usr/bin/env node
/**
 * Render `public/demo/<scene>/poster.png` (3:2, 2x device pixels) from the live 3D viewer.
 *
 *   npm run build && npx next start -p 3100 &      # or `npm run dev`
 *   node scripts/render-posters.mjs [--base http://127.0.0.1:3100] [scene-id ...]
 *
 * With no scene ids, every scene under public/demo/ is rendered. The viewer toolbar, mode switch and
 * object navigator are hidden so the poster shows only the point cloud.
 */
import { existsSync, readdirSync } from "node:fs";
import { join } from "node:path";

import { chromium } from "@playwright/test";

const args = process.argv.slice(2);
const bi = args.indexOf("--base");
const base = bi >= 0 ? args.splice(bi, 2)[1] : "http://127.0.0.1:3100";
const root = join(process.cwd(), "public", "demo");
const scenes = args.length
  ? args
  : readdirSync(root, { withFileTypes: true })
      .filter((e) => e.isDirectory() && existsSync(join(root, e.name, "manifest.json")))
      .map((e) => e.name);

const W = 1200;
const H = 800; // 3:2
const browser = await chromium.launch({ args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
try {
  for (const id of scenes) {
    const ctx = await browser.newContext({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 2 });
    const page = await ctx.newPage();
    await page.goto(`${base}/demo/${id}`, { waitUntil: "networkidle" });
    // The viewer auto-loads when idle on desktop, so the button may already be gone.
    const load = page.getByRole("button", { name: "Load 3D view" });
    if (await load.isVisible().catch(() => false)) await load.click({ timeout: 5000 }).catch(() => {});
    const canvas = page.locator('[data-testid="viewer"] canvas');
    await canvas.waitFor({ state: "visible", timeout: 60_000 });
    await page.addStyleTag({
      content: `[role="toolbar"], [role="group"], section[aria-label="3D viewer"] .surface .glass { display: none !important; }
        [data-testid="viewer"] { width: ${W}px !important; height: ${H}px !important; }
        section[aria-label="3D viewer"] .surface { height: ${H}px !important; width: ${W}px !important; }`,
    });
    await page.waitForTimeout(4000); // let the scene settle after the resize
    const out = join(root, id, "poster.png");
    await page.locator('section[aria-label="3D viewer"] .surface').first().screenshot({ path: out });
    console.log(`poster: ${out}`);
    await ctx.close();
  }
} finally {
  await browser.close();
}
