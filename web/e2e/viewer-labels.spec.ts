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
    // Labels belong to the focused object only, so nothing is labelled before a pick.
    expect(base.n).toBe(0);
    expect(base.px).toBeLessThanOrEqual(28);

    // Close zoom: scroll in over the canvas.
    const box = (await viewer.boundingBox())!;
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    for (let i = 0; i < 12; i++) await page.mouse.wheel(0, -400);
    await page.waitForTimeout(800);
    const close = await read();
    expect(close.n).toBeLessThanOrEqual(16);
    expect(close.px).toBeLessThanOrEqual(28);

    // Selecting an object labels it, within the budget.
    await page.getByTestId("object-nav-next").click();
    await page.waitForTimeout(600);
    const picked = await read();
    expect(picked.n).toBeGreaterThanOrEqual(1);
    expect(picked.n).toBeLessThanOrEqual(16);
  });
});

type Rect = { id: number; x: number; y: number; w: number; h: number };
const overlaps = (a: Rect, b: Rect) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;

test.describe("viewer polish", () => {
  test("label rects never overlap and the legend is visible", async ({ page }) => {
    // WebGL load (up to 20 s), the label poll and three zoom passes do not fit the default 30 s on
    // the software-rendered phone profile; every step passes, the budget simply ran out.
    test.setTimeout(90_000);
    await page.goto("/demo/fruitnerf-tree-01");
    const load = page.getByRole("button", { name: "Load 3D view" });
    if (await load.isVisible()) await load.click();
    const viewer = page.getByTestId("viewer");
    await expect(viewer.locator("canvas")).toBeVisible({ timeout: 20_000 });
    await expect.poll(async () => await viewer.getAttribute("data-label-rects"), { timeout: 15_000 }).not.toBeNull();
    // Only the focused object is labelled, so pick one first.
    await page.getByTestId("object-nav-next").click();

    const check = async () => {
      await page.waitForTimeout(500);
      const rects = JSON.parse((await viewer.getAttribute("data-label-rects")) ?? "[]") as Rect[];
      expect(rects.length).toBeGreaterThan(0);
      for (let i = 0; i < rects.length; i++)
        for (let j = i + 1; j < rects.length; j++) expect(overlaps(rects[i]!, rects[j]!), `labels ${rects[i]!.id} and ${rects[j]!.id} overlap`).toBe(false);
    };
    await check();
    const box = (await viewer.boundingBox())!;
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    for (let i = 0; i < 6; i++) await page.mouse.wheel(0, 600); // zoom out: labels crowd together
    await check();
    for (let i = 0; i < 10; i++) await page.mouse.wheel(0, -400);
    await page.getByTestId("object-nav-next").click();
    await check();

    // Phones fold the key behind a toggle so it does not cover the stage.
    const toggle = page.getByTestId("legend-toggle");
    if (await toggle.isVisible()) await toggle.click();
    const legend = page.getByTestId("viewer-legend");
    await expect(legend).toBeVisible();
    for (const t of ["Detection in one photo", "Merged across photos", "Seen once", "Discarded", "Photo, where it was taken"]) await expect(legend).toContainText(t);
  });

  test("Explain tab uses the navigator above 20 objects, chips otherwise", async ({ page }) => {
    await page.goto("/demo/fruitnerf-tree-01");
    await expect(page.getByTestId("explain-nav")).toBeVisible();
    await expect(page.getByTestId("explain-nav-label")).toHaveText("Pick one of 156");
    await expect(page.getByRole("group", { name: "Objects", exact: true })).toHaveCount(0);
    await page.goto("/demo/tiny");
    await expect(page.getByTestId("explain-nav")).toHaveCount(0);
    await expect(page.getByRole("group", { name: "Objects", exact: true })).toBeVisible();
  });

  test("toolbar stays one row; phone collapses extras into More", async ({ page, isMobile }) => {
    await page.goto("/demo/tiny");
    const bar = page.getByRole("toolbar", { name: "Viewer controls" });
    await expect(bar).toBeVisible();
    // Measure rows with the real font: under load the fallback can still be up and wraps the bar.
    await page.evaluate(() => document.fonts.ready);
    const tops = await bar.locator(":scope > button, :scope > div > button").evaluateAll((els) => els.map((e) => Math.round(e.getBoundingClientRect().top)));
    expect(new Set(tops).size).toBe(1);
    const more = page.getByTestId("toolbar-more");
    if (isMobile) {
      await expect(more).toBeVisible();
      await expect(bar.getByRole("button", { name: "Screenshot" })).toHaveCount(0);
      await more.click();
      await expect(page.getByRole("menuitem", { name: "Fullscreen" })).toBeVisible();
      await expect(page.getByRole("menuitem", { name: "Screenshot" })).toBeVisible();
    } else {
      await expect(more).toHaveCount(0);
      await expect(bar.getByRole("button", { name: "Screenshot" })).toBeVisible();
    }
  });
});
