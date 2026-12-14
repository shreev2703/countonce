import { describe, expect, it } from "vitest";

import { CHAPTERS, chapterAt, stageProgress } from "./proof-stage";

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
