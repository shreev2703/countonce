import { defineConfig, devices } from "@playwright/test";

import base from "./playwright.config";

/**
 * Records the LinkedIn demo clip (`e2e/demo/`): one 1920x1080 run of the proof workbench, saved to
 * `demo-video/countonce-demo.webm`. Not part of `npm run test:e2e`; run it with `npm run demo:record`.
 * Uses the same mocked API and production build as the default e2e run.
 */
export default defineConfig({
  testDir: "./e2e/demo",
  outputDir: "./test-results/demo",
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: 180_000,
  reporter: "list",
  use: {
    ...devices["Desktop Chrome"],
    baseURL: base.use?.baseURL,
    viewport: { width: 1920, height: 1080 },
    deviceScaleFactor: 1,
    reducedMotion: "no-preference",
    actionTimeout: 20_000,
  },
  projects: [{ name: "recording" }],
  webServer: base.webServer,
});
