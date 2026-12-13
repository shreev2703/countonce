import { describe, expect, it } from "vitest";

import manifest from "../../../public/hero/hero-manifest.json";

import { beatState, loadOrder } from "./cinema-hero";

describe("loadOrder", () => {
  it("visits every frame once, coarse strides first", () => {
    const order = loadOrder(145);
    expect(order).toHaveLength(145);
    expect(new Set(order).size).toBe(145);
    expect(order.slice(0, 3)).toEqual([0, 144, 8]);
    expect(loadOrder(10).slice(0, 3)).toEqual([0, 9, 8]);
    // Every 8th frame is queued before any odd frame.
    const firstOdd = order.findIndex((i) => i % 2 === 1);
    expect(order.slice(0, firstOdd).filter((i) => i % 8 === 0)).toHaveLength(19);
  });
});

describe("beatState", () => {
  const visible = (p: number) => [0, 1, 2, 3].filter((i) => beatState(i, p).opacity > 0.01);

  it("never shows two beats at once", () => {
    for (let p = 0; p <= 1; p += 0.0025) expect(visible(p).length).toBeLessThanOrEqual(1);
  });

  it("opens on the first beat and ends on the last", () => {
    expect(visible(0)).toEqual([0]);
    expect(beatState(0, 0).opacity).toBe(1);
    expect(visible(1)).toEqual([3]);
    expect(beatState(3, 1).opacity).toBe(1);
    expect(visible(0.375)).toEqual([1]);
    expect(visible(0.625)).toEqual([2]);
  });
});

describe("hero manifest", () => {
  it("matches the extracted sequences", () => {
    expect(manifest.ground).toBe("#05070D");
    expect(manifest.desktop.count).toBeGreaterThanOrEqual(120);
    expect(manifest.desktop.count).toBeLessThanOrEqual(150);
    expect(manifest.mobile.count).toBeGreaterThanOrEqual(64);
    expect(manifest.mobile.count).toBeLessThanOrEqual(75);
    expect(manifest.desktop.width).toBe(1600);
    expect(manifest.mobile.width).toBe(960);
  });
});
