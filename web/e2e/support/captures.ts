import fs from "node:fs";
import path from "node:path";
import type { Page } from "@playwright/test";

/**
 * Where e2e screenshots and QA reports go.
 *
 * A normal `npx playwright test` writes them under `test-results/captures/` (gitignored, wiped at the
 * start of every run), so the suite never dirties the tracked reference images. Set
 * `UPDATE_DESIGN_REFS=1` to write them into `docs/design-refs/` instead, when refreshing the
 * committed references on purpose.
 */
export const UPDATE_DESIGN_REFS = process.env.UPDATE_DESIGN_REFS === "1";

const ROOT = UPDATE_DESIGN_REFS
  ? path.resolve(process.cwd(), "../docs/design-refs")
  : path.resolve(process.cwd(), "test-results/captures");

/** Absolute path for a capture, e.g. `capturePath("qa-2026-12-14", "home-1440x900.png")`. Creates the folder. */
export function capturePath(...parts: string[]): string {
  const file = path.join(ROOT, ...parts);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  return file;
}

/**
 * Watch the page's network from now on and return a function that resolves once no HTTP request has
 * been in flight for `quietMs`, or after `timeout` (resolving `false`, never throwing).
 *
 * Unlike `waitForLoadState("networkidle")`, this ignores `blob:` and `data:` URLs. The 3D labels
 * (drei `<Text>`, troika) start a Web Worker from a blob URL, and Chromium never reports that
 * request as finished, so `networkidle` never fires on pages with the 3D stage.
 */
export function watchNetwork(page: Page) {
  const inflight = new Set<unknown>();
  let last = Date.now();
  const counts = (url: string) => !url.startsWith("blob:") && !url.startsWith("data:");
  page.on("request", (r) => {
    if (!counts(r.url())) return;
    inflight.add(r);
    last = Date.now();
  });
  const done = (r: unknown) => {
    if (inflight.delete(r)) last = Date.now();
  };
  page.on("requestfinished", done);
  page.on("requestfailed", done);

  return async ({ quietMs = 500, timeout = 15_000 } = {}): Promise<boolean> => {
    const deadline = Date.now() + timeout;
    while (Date.now() < deadline) {
      if (inflight.size === 0 && Date.now() - last >= quietMs) return true;
      await page.waitForTimeout(100);
    }
    return false;
  };
}
