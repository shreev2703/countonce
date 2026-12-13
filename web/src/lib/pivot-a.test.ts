import { describe, expect, it } from "vitest";

import { pct, pivotA, pivotRows } from "./pivot-a";

describe("pivot A data", () => {
  it("has the four verified k values, sorted", () => {
    expect(pivotRows().map((r) => r.k)).toEqual([3, 5, 10, 20]);
  });
  it("is honest: v4 beats Max at k=3 but not at k=20, and G-A part (i) fails", () => {
    const [k3, , k10, k20] = pivotRows() as [R, R, R, R];
    expect(k3.v4).toBeLessThan(k3.max);
    expect(k20.v4).toBeGreaterThan(k20.max);
    expect(k20.v4).toBeGreaterThan(k10.v4);
    expect([pct(k10.v4), pct(k20.v4)]).toEqual(["47.5%", "72.9%"]);
    expect(pivotA.n_scenes).toBe(9);
  });
});

type R = ReturnType<typeof pivotRows>[number];

import { bestMethod, trackingCell } from "./pivot-a";

describe("tracking table", () => {
  it("matches the v4 sweep: CountOnce v4 lowest on real trees at k=10, Tracking at k=20", () => {
    expect(bestMethod("real", "10")).toBe("co_v4_vggt");
    expect(bestMethod("real", "20")).toBe("tracking");
    expect(pct(trackingCell("real", "co_v4_vggt", "10")!.mape)).toBe("32.7%");
  });
});

describe("heatmap data", () => {
  it("parses per_tree.csv rows with every method", async () => {
    const { parsePerTree, heatShade } = await import("./pivot-a");
    const rows = parsePerTree("scene_id,domain,gt,k,mape_sum,mape_max,mape_median,mape_tracking,mape_co_v2_vggt,mape_co_v4_vggt\ns,real,10.0,3,0.1,0.2,0.3,0.4,0.5,0.6\n");
    expect(rows).toEqual([{ scene: "s", domain: "real", gt: 10, k: 3, mape: { sum: 0.1, max: 0.2, median: 0.3, tracking: 0.4, co_v2_vggt: 0.5, co_v4_vggt: 0.6 } }]);
    expect(heatShade(0).dark).toBe(true);
    expect(heatShade(2).dark).toBe(false);
  });
});
