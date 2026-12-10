import { describe, expect, it } from "vitest";

import { groundTruthLine } from "./plain";

describe("groundTruthLine", () => {
  it("reports a match and an error against the right noun", () => {
    expect(groundTruthLine(5, 5, true)).toBe("Matches the true count (5)");
    expect(groundTruthLine(81, 84, false)).toBe("Off by 3 from the hand count (84)");
    expect(groundTruthLine(5, null, false)).toBeNull();
  });
});
