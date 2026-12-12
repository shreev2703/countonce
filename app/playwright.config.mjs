import { defineConfig, devices } from "@playwright/test";

const PORT = Number(process.env.APP_PORT ?? 4200);

// Mobile e2e: the camera is mocked in-page (canvas.captureStream), so no device or flags are needed.
export default defineConfig({
  testDir: "./e2e",
  testMatch: "**/*.spec.mjs",
  workers: 1, // the mock API holds shared state
  reporter: process.env.CI ? "github" : "list",
  use: { baseURL: `http://127.0.0.1:${PORT}`, trace: "on-first-retry", serviceWorkers: "block" },
  projects: [
    { name: "android", use: { ...devices["Pixel 7"], permissions: [] } },
    { name: "iphone", use: { ...devices["iPhone 14"], defaultBrowserType: "chromium" } } // WebKit is not installed in CI images; emulate the viewport/UA on Chromium,
  ],
  webServer: {
    command: "node e2e/server.mjs",
    url: `http://127.0.0.1:${PORT}/manifest.webmanifest`,
    reuseExistingServer: !process.env.CI,
    env: { APP_PORT: String(PORT) },
  },
});
