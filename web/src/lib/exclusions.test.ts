import { describe, expect, it } from "vitest";

import { exclusionProblem, exclusionsDropped, MAX_EXCLUSION_CHARS, MAX_EXCLUSIONS, parseExclusions } from "./exclusions";

describe("parseExclusions", () => {
  it("splits on lines and commas, tidies and de-duplicates", () => {
    expect(parseExclusions(" thermos, metal   bottle\n\nTumbler.\nThermos;")).toEqual(["thermos", "metal bottle", "Tumbler"]);
    expect(parseExclusions("  \n , ")).toEqual([]);
  });
});

describe("exclusionProblem", () => {
  it("flags lists the worker would refuse", () => {
    expect(exclusionProblem(["thermos"])).toBeNull();
    expect(exclusionProblem(Array.from({ length: MAX_EXCLUSIONS + 1 }, (_, i) => `x${i}`))).toMatch(/at most/);
    expect(exclusionProblem(["y".repeat(MAX_EXCLUSION_CHARS + 1)])).toMatch(/under/);
  });
});

describe("exclusionsDropped", () => {
  it("is true only when something was asked and nothing applied", () => {
    expect(exclusionsDropped(["thermos"], [])).toBe(true);
    expect(exclusionsDropped(["thermos"], ["thermos"])).toBe(false);
    expect(exclusionsDropped([], [])).toBe(false);
  });
});
