import { expect, test } from "@playwright/test";

async function open(page: import("@playwright/test").Page, scene: string) {
  await page.goto(`/demo/${scene}`);
  const load = page.getByRole("button", { name: "Load 3D view" });
  if (await load.isVisible()) await load.click();
  return page.getByTestId("viewer");
}

test.describe("object navigator", () => {
  test("more than 20 objects: Object N of M with arrows and number jump", async ({ page }) => {
    const viewer = await open(page, "fruitnerf-tree-01");
    await expect(page.getByTestId("object-nav")).toBeVisible();
    await expect(page.getByTestId("object-0")).toHaveCount(0);
    const label = page.getByTestId("object-nav-label");
    await expect(label).toHaveText("Pick one of 156");

    await page.getByTestId("object-nav-next").click();
    await expect(viewer).toHaveAttribute("data-selected", "0");
    await expect(label).toHaveText("Object 1 of 156");
    await page.getByTestId("object-nav-prev").click(); // wraps to the end
    await expect(label).toHaveText("Object 156 of 156");

    const input = page.getByTestId("object-nav-input");
    await input.fill("42");
    await input.press("Enter");
    await expect(viewer).toHaveAttribute("data-selected", "41");
    await expect(label).toHaveText("Object 42 of 156");
    await input.press("ArrowRight");
    await expect(label).toHaveText("Object 43 of 156");
    await input.press("ArrowLeft");
    await input.press("ArrowLeft");
    await expect(label).toHaveText("Object 41 of 156");

    await input.fill("999");
    await input.press("Enter");
    await expect(label).toHaveText("Object 41 of 156"); // out of range ignored
    await expect(input).toHaveValue("41");
  });

  test("20 or fewer objects keep the chip bar", async ({ page }) => {
    const viewer = await open(page, "tiny");
    await expect(page.getByTestId("object-nav")).toHaveCount(0);
    await expect(page.getByRole("group", { name: "Counted objects" })).toBeVisible();
    await page.getByTestId("object-2").click();
    await expect(viewer).toHaveAttribute("data-selected", "2");
  });
});
