import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

import { parseResult } from "@/lib/schemas/result";
import {
  buildCameras,
  establishingView,
  buildDetections,
  cameraFovDeg,
  confidenceBadge,
  csvForResult,
  explainPair,
  frustumCorners,
  intervalText,
  labelPlan,
  pickLabels,
  depthOutliers,
  lodStride,
  stepObject,
  sceneFrame,
} from "./model";

const raw = JSON.parse(readFileSync(join(process.cwd(), "public/demo/tiny/result.json"), "utf8"));
const result = parseResult(raw);

describe("results model on the tiny demo", () => {
  const dets = buildDetections(result);
  const cams = buildCameras(result);

  it("assigns every detection to an object and 5 are NEW", () => {
    expect(dets).toHaveLength(25);
    expect(dets.every((d) => d.objectId !== null)).toBe(true);
    expect(dets.filter((d) => d.status === "new")).toHaveLength(result.count);
  });

  it("recovers camera centres at the same distance from the origin", () => {
    const r = cams.map((c) => Math.hypot(...c.center));
    for (const x of r) expect(x).toBeCloseTo(4.472136, 4);
    // cameras look at the origin
    for (const c of cams) {
      const toOrigin = c.center.map((v) => -v / Math.hypot(...c.center));
      const dot = toOrigin.reduce((s, v, k) => s + v * (c.forward[k] ?? 0), 0);
      expect(dot).toBeCloseTo(1, 4);
    }
  });

  it("frustum corners lie in front of the camera", () => {
    const c = cams[0]!;
    for (const p of frustumCorners(c, 1)) {
      const d = p.map((v, k) => v - (c.center[k] ?? 0));
      expect(d.reduce((s, v, k) => s + v * (c.forward[k] ?? 0), 0)).toBeCloseTo(1, 5);
    }
    expect(cameraFovDeg(c)).toBeGreaterThan(30);
  });

  it("explains a merged pair and a same-photo pair", () => {
    const same = explainPair(result, dets.find((d) => d.id === "0:0")!, dets.find((d) => d.id === "1:1")!);
    expect(same.decision).toBe("same");
    expect(same.matchProb).not.toBeNull();
    const diff = explainPair(result, dets.find((d) => d.id === "0:0")!, dets.find((d) => d.id === "0:1")!);
    expect(diff.decision).toBe("different");
    expect(diff.rule).toMatch(/Same photo/);
  });

  it("formats interval, confidence and CSV", () => {
    expect(intervalText(result)).toContain("likely 5–25, 80% range");
    expect(confidenceBadge(result).level).toBe("Low");
    expect(csvForResult(result).trim().split("\n")).toHaveLength(result.count + 1);
  });
});

describe("helpers", () => {
  it("steps through objects with wrap-around", () => {
    expect(stepObject([0, 1, 2], null, 1)).toBe(0);
    expect(stepObject([0, 1, 2], null, -1)).toBe(2);
    expect(stepObject([0, 1, 2], 2, 1)).toBe(0);
    expect(stepObject([0, 1, 2], 0, -1)).toBe(2);
    expect(stepObject([], null, 1)).toBeNull();
  });
  it("lod stride caps the number of drawn points", () => {
    expect(lodStride(100, 300)).toBe(1);
    const n = 1_200_000;
    expect(Math.ceil(n / lodStride(n, 300_000))).toBeLessThanOrEqual(300_000);
  });
});

describe("labelPlan", () => {
  it("keeps the focus plus the nearest k, at most k + 1 chips", () => {
    const dists = [5, 1, 9, 2, 3, 8];
    expect([...labelPlan(dists, [2], 2)].sort()).toEqual([1, 2, 3]);
    expect(labelPlan(dists, [], 10).size).toBe(6);
  });
});

describe("object navigator helpers", () => {
  it("jumpToPosition maps 1-based text to ids and rejects bad input", async () => {
    const { jumpToPosition, CHIP_BAR_MAX } = await import("./model");
    expect(CHIP_BAR_MAX).toBe(20);
    expect(jumpToPosition([10, 11, 12], "2")).toBe(11);
    expect(jumpToPosition([10, 11, 12], " 3 ")).toBe(12);
    for (const bad of ["0", "4", "", "x", "1.5", "-1"]) expect(jumpToPosition([10, 11, 12], bad)).toBeNull();
  });
});

describe("method bar rows", () => {
  it("scales all bars and the true marker on one shared axis", async () => {
    const { methodBarRows } = await import("./model");
    const { rows, truePct } = methodBarRows({
      countonce: 156,
      hand_count: 179,
      methods: { sum: 178, max: 33, median: 11.5, tracking: 54 },
    });
    expect(rows.map((r) => r.key)).toEqual(["sum", "max", "median", "tracking", "countonce"]);
    expect(truePct).toBe(100);
    expect(rows[0]!.pct).toBeCloseTo((178 / 179) * 100);
    expect(methodBarRows({ countonce: 3, hand_count: null, methods: { sum: 4, max: 2, median: 1, tracking: 3 } }).truePct).toBeNull();
  });
});

describe("method bar note", () => {
  it("explains a closer baseline and stays quiet otherwise", async () => {
    const { methodBarNote } = await import("./model");
    const m = { sum: 178, max: 33, median: 11.5, tracking: 54 };
    const sum = methodBarNote({ countonce: 156, hand_count: 179, methods: m }, 172);
    expect(sum).toContain("missed objects cancel out double counts: 172 sightings, 16 merged");
    expect(methodBarNote({ countonce: 113, hand_count: 113, methods: m }, 200)).toBeNull();
    expect(methodBarNote({ countonce: 156, hand_count: null, methods: m }, 172)).toBeNull();
    const t = methodBarNote({ countonce: 196, hand_count: 113, methods: { sum: 209, max: 30, median: 17, tracking: 70 } }, 205);
    expect(t).toContain("Tracking (70)");
  });
});

describe("sceneFrame", () => {
  const cam = (up: [number, number, number]) => ({ view: 0, center: [0, 0, 0], forward: [0, 0, 1], up, width: 1, height: 1, fx: 1, fy: 1 }) as never;
  it("uses the mean camera up-vector and returns an orthonormal frame", () => {
    const f = sceneFrame([cam([0, -1, 0]), cam([0, -1, 0.1])]);
    expect(f.up[1]).toBeLessThan(-0.99);
    const dot = (a: number[], b: number[]) => a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
    expect(Math.abs(dot(f.up, f.side))).toBeLessThan(1e-9);
    expect(Math.abs(dot(f.up, f.back))).toBeLessThan(1e-9);
  });
  it("falls back to +Z with no cameras", () => {
    expect(sceneFrame([]).up).toEqual([0, 0, 1]);
  });
});

describe("pickLabels", () => {
  it("skips overlapping rects in priority order and never keeps overlaps", () => {
    const r = (i: number, x: number) => ({ i, x, y: 0, w: 20, h: 10 });
    const kept = pickLabels([r(0, 0), r(1, 10), r(2, 40), r(3, 45), r(4, 70)], 10);
    expect(kept.map((k) => k.i)).toEqual([0, 2, 4]);
    expect(pickLabels([r(0, 0), r(1, 100), r(2, 200)], 2).length).toBe(2);
  });
});

describe("depthOutliers", () => {
  it("flags markers more than 2 widths from every point", () => {
    const xyz = new Float32Array([0, 0, 0, 0.1, 0, 0, 5, 5, 5]);
    const markers = [
      { id: 0, xyz: [0.05, 0, 0], size: 0.2 },
      { id: 1, xyz: [2, 2, 2], size: 0.2 },
    ] as never;
    expect([...depthOutliers(xyz, markers)]).toEqual([1]);
  });
});

describe("establishingView", () => {
  const cam = (x: number, y: number, z: number) => ({
    view: 0,
    center: [x, y, z] as [number, number, number],
    forward: [-x, -y, 0].map((v) => v / Math.hypot(x, y)) as [number, number, number],
    up: [0, 0, 1] as [number, number, number],
    width: 100,
    height: 100,
    fx: 100,
    fy: 100,
    cx: 50,
    cy: 50,
  });
  const markers = [
    ...Array.from({ length: 24 }, (_, i) => [0.2 * Math.cos(i), 0.2 * Math.sin(i), 0.2 * Math.sin(i * 1.7)]),
    [9, 9, 9], // a stray far object must not move the target
  ].map((xyz, id) => ({ id, xyz, size: 0.05, conf: 0.5, members: [] })) as never;
  // Cameras on one side of the scene (negative y), a little above it.
  const cams = [-60, -90, -120].map((deg) => cam(Math.cos((deg * Math.PI) / 180), Math.sin((deg * Math.PI) / 180), 0.3));

  it("looks at the objects from eye level, off the middle of the camera arc", () => {
    const v = establishingView(cams as never, markers);
    expect(Math.abs(v.target[0])).toBeLessThan(0.1);
    expect(Math.abs(v.target[2])).toBeLessThan(0.15);
    const d = v.position.map((p, k) => p - v.target[k]!);
    const len = Math.hypot(...d);
    const elevation = (Math.asin(d[2]! / len) * 180) / Math.PI;
    expect(elevation).toBeGreaterThan(4);
    expect(elevation).toBeLessThan(15);
    // On the photographed side (y < 0), turned away from straight on (x != 0).
    expect(d[1]).toBeLessThan(0);
    expect(Math.abs(d[0]!)).toBeGreaterThan(0.1 * len);
    expect(v.ring.radius).toBeGreaterThan(0.5);
  });
});
