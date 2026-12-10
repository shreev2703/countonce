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
