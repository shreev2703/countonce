import { describe, expect, it } from "vitest";

import { easeInOutCubic, rollingCount, sightingPlan } from "./merge";
import type { Detection } from "./model";

const det = (id: string, objectId: number | null, xyz: [number, number, number] | null): Detection => ({
  id, view: 0, uv: null, xyz, size: null, status: "new", objectId, reason: null,
});

describe("merge", () => {
  it("eases between 0 and 1", () => {
    expect(easeInOutCubic(0)).toBe(0);
    expect(easeInOutCubic(1)).toBe(1);
    expect(easeInOutCubic(0.5)).toBeCloseTo(0.5);
  });
  it("rolls the counter from Sum to the count", () => {
    expect(rollingCount(171, 156, 0)).toBe(171);
    expect(rollingCount(171, 156, 1)).toBe(156);
    expect(rollingCount(171, 156, 0.5)).toBe(164);
  });
  it("plans sightings to their object and skips unassigned ones", () => {
    const markers = [{ id: 3, xyz: [1, 1, 1] as [number, number, number], size: 1, conf: 1, n_views: 2, members: ["0:0", "1:0"], possibly_moving: false }];
    const plan = sightingPlan(markers, [det("0:0", 3, [0, 0, 0]), det("1:0", 3, [2, 2, 2]), det("2:0", null, [5, 5, 5]), det("3:0", 3, null)]);
    expect(plan.n).toBe(2);
    expect([...plan.to]).toEqual([1, 1, 1, 1, 1, 1]);
    expect([...plan.from]).toEqual([0, 0, 0, 2, 2, 2]);
  });
});
