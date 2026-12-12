import { describe, expect, it } from "vitest";

import fixture from "../../../../tests/fixtures/schemas/v1.2/result.json";
import { parseResult } from "@/lib/schemas/result";

import { certaintyOf, instructionFor, liveStageIndex, objectUncertainty, sceneMap, suggestNextView } from "./live";

const base = () => parseResult(structuredClone(fixture));

describe("live stages", () => {
  it("maps worker stages onto the four steps", () => {
    expect(liveStageIndex("detecting", "running")).toBe(0);
    expect(liveStageIndex("recon", "running")).toBe(1);
    expect(liveStageIndex("matching", "running")).toBe(2);
    expect(liveStageIndex("counting", "running")).toBe(3);
    expect(liveStageIndex("done", "done")).toBe(4);
    expect(liveStageIndex(null, "queued")).toBe(0);
  });
});

describe("uncertainty", () => {
  it("matches the backend formula", () => {
    expect(objectUncertainty(1, 40)).toBe(1);
    expect(objectUncertainty(3, null)).toBe(1);
    expect(objectUncertainty(3, 30)).toBeCloseTo(0.05);
    expect(objectUncertainty(3, 15)).toBeCloseTo(0.4);
  });
  it("flags seen-once objects", () => {
    const r = base();
    r.instances[0]!.seen_once = true;
    expect(certaintyOf(r.instances[0]!)).toBe("seen_once");
    r.instances[1]!.n_views = 3;
    r.instances[1]!.tri_angle_deg = 35;
    expect(certaintyOf(r.instances[1]!)).toBe("solid");
  });
});

describe("next view", () => {
  it("is null when every object is well observed", () => {
    const r = base();
    for (const i of r.instances) Object.assign(i, { n_views: 4, tri_angle_deg: 40, seen_once: false });
    expect(suggestNextView(r)).toBeNull();
  });
  it("suggests a view that helps the seen-once object", () => {
    const r = base();
    Object.assign(r.instances[0]!, { n_views: 1, seen_once: true, members: ["0:0"] });
    for (const i of r.instances.slice(1)) Object.assign(i, { n_views: 4, tri_angle_deg: 40, seen_once: false });
    const n = suggestNextView(r)!;
    expect(n.helps).toContain(r.instances[0]!.id);
    expect(n.instruction).toMatch(/^(Step|Stay).*\.$/);
    const m = sceneMap(r, n);
    expect(m.ghost).not.toBeNull();
    expect(m.objects.find((o) => o.id === r.instances[0]!.id)!.certainty).toBe("seen_once");
  });
  it("words a move to the right as right", () => {
    const ext = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]; // at origin looking +z
    expect(instructionFor(ext, [2, 0, 0], [0, 0, 5])).toContain("to your right");
    expect(instructionFor(ext, [-2, 0, 0], [0, 0, 5])).toContain("to your left");
  });
});
