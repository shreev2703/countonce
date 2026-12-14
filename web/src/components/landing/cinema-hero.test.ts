import { describe, expect, it } from "vitest";

import manifest from "../../../public/hero/hero-manifest.json";

import { DAMPING, REST, beatOf, beatState, damp, loadOrder, reticleState, telemetry } from "./cinema-hero";

describe("loadOrder", () => {
  it("visits every frame once, coarse strides first", () => {
    const order = loadOrder(145);
    expect(order).toHaveLength(145);
    expect(new Set(order).size).toBe(145);
    expect(order.slice(0, 3)).toEqual([0, 144, 4]);
    expect(loadOrder(10).slice(0, 3)).toEqual([0, 9, 4]);
    // Every 4th frame (the keyframes) is queued before any odd frame.
    const firstOdd = order.findIndex((i) => i % 2 === 1);
    expect(order.slice(0, firstOdd).filter((i) => i % 4 === 0)).toHaveLength(37);
  });
});

describe("beatState", () => {
  const visible = (p: number) => [0, 1, 2, 3].filter((i) => beatState(i, p).opacity > 0.01);

  it("never shows two beats at once", () => {
    for (let p = 0; p <= 1; p += 0.0025) expect(visible(p).length).toBeLessThanOrEqual(1);
  });

  it("only lifts the copy when motion is allowed", () => {
    expect(beatState(1, 0.26).y).not.toBe(0);
    expect(beatState(1, 0.26, true).y).toBe(0);
    expect(beatState(1, 0.26, true).opacity).toBeCloseTo(beatState(1, 0.26).opacity, 9);
    expect([0, 0.3, 0.55, 0.8, 1].map(beatOf)).toEqual([0, 1, 2, 3, 3]);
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

describe("damp", () => {
  it("eases toward the target and sleeps once it is close", () => {
    expect(DAMPING).toBe(0.14);
    expect(damp(0, 1)).toBeCloseTo(0.14, 9);
    // dt-scaled: two frames' worth in one step equals two single steps.
    expect(damp(0, 1, 2)).toBeCloseTo(damp(damp(0, 1), 1), 9);
    expect(damp(1 - REST / 2, 1)).toBe(1);
    let p = 0;
    let n = 0;
    while (p !== 1 && n < 1000) {
      p = damp(p, 1);
      n++;
    }
    expect(p).toBe(1);
    expect(n).toBeLessThan(80);
  });
});

describe("telemetry", () => {
  const facts = { photos: 12, sightings: 171, unique: 156, hand: 179 };
  it("walks the real numbers from capture to the locked count", () => {
    expect(telemetry(0.1, facts, { index: 4, count: 145 })).toMatchObject({ label: "Capture", main: "12 views · frame 005 / 145" });
    expect(telemetry(0.3, facts, { index: 0, count: 145 }).label).toBe("Detect");
    expect(telemetry(0.49, facts, { index: 0, count: 145 }).main).toBe("12 views · 171 raw sightings");
    expect(telemetry(0.6, facts, { index: 0, count: 145 }).label).toBe("Merge");
    expect(telemetry(0.74, facts, { index: 0, count: 145 }).main).toBe("171 sightings → 156 unique");
    expect(telemetry(0.9, facts, { index: 0, count: 145 })).toEqual({ label: "Locked", main: "156 unique · 179 by hand", delta: "−15 merged" });
  });
  it("marks the refusal only after the merge has started", () => {
    expect(reticleState(0.1).show).toBe(0);
    expect(reticleState(0.6).refuse).toBe(0);
    expect(reticleState(0.7).refuse).toBe(1);
  });
});

describe("hero manifest", () => {
  it("matches the extracted sequences", () => {
    expect(manifest.ground).toBe("#05070D");
    expect(manifest.desktop.count).toBeGreaterThanOrEqual(120);
    expect(manifest.desktop.count).toBeLessThanOrEqual(150);
    expect(manifest.mobile.count).toBeGreaterThanOrEqual(120);
    expect(manifest.mobile.count).toBeLessThanOrEqual(160);
    expect(manifest.desktop.width).toBe(1600);
    expect(manifest.mobile.width).toBe(800);
    expect(manifest.posterMobile.src).toBe("/hero/poster-mobile.webp");
  });
});
