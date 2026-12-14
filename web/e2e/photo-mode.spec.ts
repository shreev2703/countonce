import { expect, test } from "@playwright/test";

import { capturePath } from "./support/captures";

test.describe("photo mode and strip", () => {
  test("open, inspect boxes, back to 3D, Escape", async ({ page }) => {
    await page.goto("/demo/tiny");
    const mode = page.getByTestId("photo-mode");
    await expect(mode).toHaveAttribute("data-open", "false");

    await page.getByTestId("strip-1").click();
    await expect(mode).toHaveAttribute("data-open", "true");
    await expect(page.getByTestId("strip-1")).toHaveAttribute("aria-pressed", "true");
    await expect(mode.locator("img")).toBeVisible();
    expect(await mode.locator("[data-status]").count()).toBeGreaterThan(0);
    await expect(page.getByTestId("strip-1")).toHaveText(/^Photo 2 · \d+ found · \d+ new$/);

    await page.getByTestId("photo-back").click();
    await expect(mode).toHaveAttribute("data-open", "false");
    await expect(page.getByTestId("strip-1")).toHaveAttribute("aria-pressed", "false");

    await page.getByTestId("strip-2").click();
    await expect(mode).toHaveAttribute("data-open", "true");
    await page.keyboard.press("Escape");
    await expect(mode).toHaveAttribute("data-open", "false");
  });

  test("strip scrolls horizontally above 8 photos and fits a 390x844 phone", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto("/demo/fruitnerf-tree-01");
    const strip = page.getByTestId("photo-strip");
    await expect(strip).toHaveAttribute("data-scrolling", "true");
    const dims = await strip.evaluate((el) => ({ sw: el.scrollWidth, cw: el.clientWidth }));
    expect(dims.sw).toBeGreaterThan(dims.cw);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);

    await page.getByTestId("strip-5").scrollIntoViewIfNeeded();
    await page.getByTestId("strip-5").click();
    const mode = page.getByTestId("photo-mode");
    await expect(mode).toHaveAttribute("data-open", "true");
    const box = await mode.boundingBox();
    expect(box?.width).toBeLessThanOrEqual(390);
    const img = await mode.locator("img").boundingBox();
    expect(img && img.x >= 0 && img.x + img.width <= 390).toBeTruthy();
    await mode.scrollIntoViewIfNeeded();
    await page.waitForTimeout(500);
    // test-results/captures/ by default; the committed reference only with UPDATE_DESIGN_REFS=1.
    await page.screenshot({ path: capturePath("UI4-photo-mode-390x844.png") });
    await expect(page.getByTestId("photo-back")).toBeVisible();
    await page.getByTestId("photo-back").click();
    await expect(mode).toHaveAttribute("data-open", "false");
  });
});
