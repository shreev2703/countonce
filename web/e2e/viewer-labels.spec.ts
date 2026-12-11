import { expect, test } from "@playwright/test";

test.describe("viewer label level of detail", () => {
  test("few chips and small pixel size at default and close zoom", async ({ page }) => {
    await page.goto("/demo/fruitnerf-tree-01");
    const load = page.getByRole("button", { name: "Load 3D view" });
    if (await load.isVisible()) await load.click();
    const viewer = page.getByTestId("viewer");
    await expect(viewer.locator("canvas")).toBeVisible({ timeout: 20_000 });

    const read = async () => ({
      n: Number(await viewer.getAttribute("data-visible-labels")),
      px: Number(await viewer.getAttribute("data-max-label-px")),
    });
    const settle = async () => {
      await expect.poll(async () => await viewer.getAttribute("data-visible-labels"), { timeout: 15_000 }).not.toBeNull();
      await page.waitForTimeout(500);
    };

    await settle();
    const base = await read();
    expect(base.n).toBeGreaterThan(0);
    expect(base.n).toBeLessThanOrEqual(16);
    expect(base.px).toBeLessThanOrEqual(28);

    // Close zoom: scroll in over the canvas.
    const box = (await viewer.boundingBox())!;
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    for (let i = 0; i < 12; i++) await page.mouse.wheel(0, -400);
    await page.waitForTimeout(800);
    const close = await read();
    expect(close.n).toBeLessThanOrEqual(16);
    expect(close.px).toBeLessThanOrEqual(28);

    // Selecting an object still keeps the budget.
    await page.getByTestId("object-nav-next").click();
    await page.waitForTimeout(600);
    expect((await read()).n).toBeLessThanOrEqual(16);
  });
});
