import { describe, expect, it } from "vitest";

import { CHAPTERS, chapterAt, chapterWithDwell, runwayProgress, stageProgress } from "./proof-stage";

describe("scroll-driven stage chapters", () => {
  const vh = 900;
  it("runs from the stage top at 65% of the viewport to its bottom at the viewport bottom", () => {
    expect(stageProgress(0.65 * vh, 1200, vh)).toBe(0);
    expect(stageProgress(vh, 1200, vh)).toBe(0);
    expect(stageProgress(vh - 1200, 1200, vh)).toBeCloseTo(1, 9);
    expect(stageProgress(-5000, 1200, vh)).toBe(1);
    const mid = stageProgress(0.65 * vh - (1200 - 0.35 * vh) / 2, 1200, vh);
    expect(mid).toBeCloseTo(0.5, 9);
  });
  it("advances 01 to 04 in four equal bands, in order", () => {
    expect([0, 0.24, 0.25, 0.5, 0.74, 0.75, 1].map(chapterAt)).toEqual([0, 0, 1, 2, 2, 3, 3]);
    let last = 0;
    for (let top = vh; top > -2000; top -= 10) {
      const c = chapterAt(stageProgress(top, 1200, vh));
      expect(c).toBeGreaterThanOrEqual(last);
      last = c;
    }
    expect(last).toBe(CHAPTERS.length - 1);
  });
  it("never divides by zero for a stage shorter than the window", () => {
    expect(Number.isFinite(stageProgress(100, 10, vh))).toBe(true);
  });
});

describe("pinned runway", () => {
  const vh = 900;
  const runway = 3.4 * vh;
  it("runs from the runway top at the window top to its bottom at the window bottom", () => {
    expect(runwayProgress(200, runway, vh)).toBe(0);
    expect(runwayProgress(0, runway, vh)).toBe(0);
    expect(runwayProgress(-(runway - vh) / 2, runway, vh)).toBeCloseTo(0.5, 9);
    expect(runwayProgress(-(runway - vh), runway, vh)).toBe(1);
    expect(runwayProgress(-10 * runway, runway, vh)).toBe(1);
    expect(Number.isFinite(runwayProgress(0, vh, vh))).toBe(true);
  });
  it("holds a chapter at a band edge, then steps once past the dead zone", () => {
    expect(chapterWithDwell(0.26, 0)).toBe(0);
    expect(chapterWithDwell(0.29, 0)).toBe(1);
    expect(chapterWithDwell(0.24, 1)).toBe(1);
    expect(chapterWithDwell(0.21, 1)).toBe(0);
    expect(chapterWithDwell(0.5, 3)).toBe(2);
    // A jump of more than one band is taken at once, edge or not.
    expect(chapterWithDwell(0.76, 1)).toBe(3);
    expect(chapterWithDwell(1, 0)).toBe(CHAPTERS.length - 1);
  });
  it("still visits every chapter in order on a slow scroll down", () => {
    let c = 0;
    const seen = [c];
    for (let p = 0; p <= 1; p += 0.005) {
      c = chapterWithDwell(p, c);
      if (c !== seen[seen.length - 1]) seen.push(c);
    }
    expect(seen).toEqual([0, 1, 2, 3]);
  });
});
