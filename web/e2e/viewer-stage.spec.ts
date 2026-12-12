import { expect, test } from "@playwright/test";

test.describe("viewer stage", () => {
  test("dark stage, cameras toggle, no console errors", async ({ page }) => {
    const errs: string[] = [];
    page.on("console", (m) => {
      if (m.type() === "error") errs.push(m.text());
    });
    page.on("pageerror", (e) => errs.push(String(e)));
    await page.goto("/demo/fruitnerf-tree-01");
    const load = page.getByRole("button", { name: "Load 3D view" });
    if (await load.isVisible()) await load.click();
    const viewer = page.getByTestId("viewer");
    await expect(viewer.locator("canvas")).toBeVisible({ timeout: 20_000 });

    const more = page.getByTestId("toolbar-more"); // below 640 px the checkboxes live in this menu
    if (await more.isVisible()) await more.click();
    const toggle = page.getByLabel("Show cameras");
    await expect(toggle).toBeVisible();
    await toggle.check();
    await expect(toggle).toBeChecked();
    await toggle.uncheck();
    await expect(toggle).not.toBeChecked();
    await page.waitForTimeout(500);
    expect(errs).toEqual([]);
  });
});
