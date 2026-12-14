import { describe, expect, it } from "vitest";

import manifest from "../../../public/hero/hero-manifest.json";

import { DAMPING, REST, SEQUENCES, beatOf, beatState, damp, exitOpacity, frameUrl, loadOrder, pickSequence, reticleState, telemetry } from "./cinema-hero";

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
  it("gives one plain idea-level line per beat: no run, no counts, no frame counter", () => {
    expect(telemetry(0.1)).toEqual({ label: "01 Capture", main: "A ring of photos around one tree", delta: null });
    expect(telemetry(0.3)).toEqual({ label: "02 Detect", main: "Photos overlap · same apples seen again", delta: null });
    expect(telemetry(0.6)).toEqual({ label: "03 Merge", main: "Overlaps merged · counted once", delta: null });
    expect(telemetry(0.9)).toEqual({ label: "04 Explore", main: "Each apple counted once", delta: null });
    for (let p = 0; p <= 1; p += 0.01) {
      const { label, main } = telemetry(p);
      expect(`${label} ${main}`).not.toMatch(/\b(12|27|145|156|162|171|178|179)\b|real|\brun\b|fruitnerf|frame|sighting|unique|\bviews?\b|\bV\d/i);
    }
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
  it("has a light phone set: every 2nd mobile frame, AVIF first with a WebP fallback", () => {
    const lite = SEQUENCES.lite;
    expect(lite.count).toBe(Math.ceil(manifest.mobile.count / 2));
    expect(lite.stride).toBe(2);
    expect(lite.width).toBeLessThan(manifest.mobile.width);
    expect(lite.formats).toEqual(["avif", "webp"]);
    expect(frameUrl(lite, 7, "avif")).toBe("/hero/frames-mobile-lite/frame_0007.avif");
    expect(frameUrl(lite, 7, "webp")).toBe("/hero/frames-mobile-lite/frame_0007.webp");
    expect(frameUrl(SEQUENCES.desktop, 3, "avif")).toBe("/hero/frames-desktop/frame_0003.webp");
  });
});

describe("pickSequence", () => {
  it("serves phones the light set, portrait the 10:9 crop and landscape the 16:9 film", () => {
    expect(pickSequence(true, true).seq).toBe(SEQUENCES.lite);
    expect(pickSequence(true, false).seq).toBe(SEQUENCES.lite);
    expect(pickSequence(false, true)).toEqual({ seq: SEQUENCES.mobile, hud: "mobile" });
    expect(pickSequence(false, false)).toEqual({ seq: SEQUENCES.desktop, hud: "desktop" });
  });
});

describe("exitOpacity", () => {
  const bar = 57;
  it("leaves pinned text alone", () => {
    expect(exitOpacity(10, 10, bar, false)).toBe(1);
  });
  it("is fully faded by the time text reaches the nav, and never jumps as the film starts to leave", () => {
    // Copy far below the nav fades over the last 48 px.
    expect(exitOpacity(500, 500, bar, true)).toBe(1);
    expect(exitOpacity(bar + 24, 500, bar, true)).toBeCloseTo(0.5, 9);
    expect(exitOpacity(bar, 500, bar, true)).toBe(0);
    expect(exitOpacity(bar - 30, 500, bar, true)).toBe(0);
    // The readout rests 12 px under the nav: it fades over those 12 px, starting from 1.
    expect(exitOpacity(bar + 12, bar + 12, bar, true)).toBe(1);
    expect(exitOpacity(bar + 6, bar + 12, bar, true)).toBeCloseTo(0.5, 9);
  });
});
