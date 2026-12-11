import { describe, expect, it } from "vitest";

import { pivotA, pivotRows } from "./pivot-a";

describe("pivot A data", () => {
  it("has the four verified k values, sorted", () => {
    expect(pivotRows().map((r) => r.k)).toEqual([3, 5, 10, 20]);
  });
  it("is honest: v2 wins at k=3 and loses at k=20", () => {
    const r = pivotRows() as [ReturnType<typeof pivotRows>[number], ...ReturnType<typeof pivotRows>];
    const last = r[r.length - 1]!;
    expect(r[0].v2).toBeLessThan(r[0].max);
    expect(last.v2).toBeGreaterThan(last.max);
    expect(pivotA.pooled_mape.co_v2_vggt!).toBeGreaterThan(pivotA.pooled_mape.max!);
  });
});

import { trackingCell } from "./pivot-a";

describe("tracking table", () => {
  it("Tracking wins real pooled but not synthetic pooled", () => {
    const m = ["sum", "max", "median", "tracking", "co_v2_vggt"];
    const best = (d: string) => m.reduce((a, b) => (trackingCell(d, a, "all")!.mape <= trackingCell(d, b, "all")!.mape ? a : b));
    expect(best("real")).toBe("tracking");
    expect(best("synthetic")).not.toBe("tracking");
  });
});

describe("heatmap data", () => {
  it("parses per_tree.csv rows with every method", async () => {
    const { parsePerTree, heatShade } = await import("./pivot-a");
    const rows = parsePerTree("scene_id,domain,gt,k,mape_sum,mape_max,mape_median,mape_tracking,mape_co_v2_vggt\ns,real,10.0,3,0.1,0.2,0.3,0.4,0.5\n");
    expect(rows).toEqual([{ scene: "s", domain: "real", gt: 10, k: 3, mape: { sum: 0.1, max: 0.2, median: 0.3, tracking: 0.4, co_v2_vggt: 0.5 } }]);
    expect(heatShade(0).dark).toBe(false);
    expect(heatShade(2).dark).toBe(true);
  });
});
