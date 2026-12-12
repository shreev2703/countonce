import { expect, test } from "@playwright/test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

for (const n of [1, 2, 3]) {
  test(`method bar on fruitnerf-tree-0${n} matches comparison.json`, async ({ page }) => {
    const id = `fruitnerf-tree-0${n}`;
    const c = JSON.parse(readFileSync(join(process.cwd(), "public", "demo", id, "comparison.json"), "utf8"));
    await page.goto(`/demo/${id}`);
    const bar = page.getByTestId("method-bar");
    await expect(bar).toBeVisible();
    await expect(page.getByTestId("method-true-marker")).toHaveCount(1);
    for (const m of ["sum", "max", "median", "tracking"]) {
      await expect(page.getByTestId(`method-${m}`)).toContainText(String(c.methods[m]));
    }
    await expect(page.getByTestId("method-countonce")).toContainText(String(c.countonce));
    // Honesty note: shown exactly when a baseline is nearer the hand count than CountOnce.
    const err = (v: number) => Math.abs(v - c.hand_count);
    const closer = Object.values(c.methods as Record<string, number>).some((v) => err(v) < err(c.countonce));
    await expect(page.getByTestId("method-note")).toHaveCount(closer ? 1 : 0);
    if (closer) await expect(page.getByTestId("method-note")).toContainText("closer to the hand count of " + c.hand_count);
    const markers: number[] = c.marker_photos ?? [];
    await expect(page.getByTestId("method-marker-note")).toHaveCount(markers.length ? 1 : 0);
  });
}

test("method bar is hidden on a scene without comparison data", async ({ page }) => {
  await page.goto("/demo/tiny");
  await expect(page.getByTestId("count")).toBeVisible();
  await expect(page.getByTestId("method-bar")).toHaveCount(0);
});
