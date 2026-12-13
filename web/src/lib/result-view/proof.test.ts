import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

import { ComparisonFile } from "@/lib/schemas/demo";
import { parseResult } from "@/lib/schemas/result";

import { buildCameras } from "./model";
import { autopsy, buildProofs, cocoJson, countsAt, formatDeepLink, objectsCsv, parseDeepLink, photoCounts } from "./proof";

const read = (scene: string, f: string) => JSON.parse(readFileSync(join(process.cwd(), "public", "demo", scene, f), "utf8"));
const tree = parseResult(read("fruitnerf-tree-01", "result.json"));
const comparison = ComparisonFile.parse(read("fruitnerf-tree-01", "comparison.json"));
const proofs = buildProofs(tree);

describe("proof workbench on the committed tree 1 run", () => {
  it("reprojects merged objects within a few pixels of their detections", () => {
    const errs = [...proofs.values()].flatMap((p) => p.observations.map((o) => o.errorPx!));
    expect(errs.length).toBe(171);
    expect(Math.max(...errs)).toBeLessThan(12);
  });

  it("has 156 objects, 15 of them seen twice, and refused candidates with recorded error", () => {
    const a = autopsy(tree, proofs);
    expect(a.ids.all).toHaveLength(156);
    expect(a.ids.merged).toHaveLength(15);
    expect(a.ids.single).toHaveLength(141);
    expect(a.ids.split.length).toBeGreaterThan(0);
    const refused = [...proofs.values()].flatMap((p) => p.refusals);
    expect(refused.every((r) => r.reprojectionPx > 0 && r.otherObject !== null)).toBe(true);
  });

  it("ends the photo scrubber at the stored count and never shrinks", () => {
    const counts = photoCounts(tree, comparison, 179);
    expect(countsAt(counts, proofs, 12)).toEqual({ countonce: 156, sum: 178, max: 33, hand: 179 });
    let prev = 0;
    for (let k = 1; k <= 12; k++) {
      const c = countsAt(counts, proofs, k);
      expect(c.countonce).toBeGreaterThanOrEqual(prev);
      expect(c.countonce).toBeLessThanOrEqual(c.sum + 12);
      prev = c.countonce;
    }
  });

  it("round-trips deep links and ignores junk", () => {
    const ids = [...proofs.keys()];
    const s = parseDeepLink("?obj=7&k=5&rays=1&lens=merged&ghost=1", 12, ids);
    expect(s).toEqual({ obj: 6, k: 5, rays: true, lens: "merged", ghost: true });
    expect(formatDeepLink(s, 12)).toBe("?obj=7&k=5&rays=1&lens=merged&ghost=1");
    expect(parseDeepLink("?obj=999&k=40&lens=nope", 12, ids)).toEqual({ obj: null, k: null, rays: true, lens: "all", ghost: false });
    expect(formatDeepLink({ ...s, rays: false, obj: null, k: 12, lens: "all", ghost: false }, 12)).toBe("?rays=0");
  });

  it("exports one CSV row per object and COCO boxes per kept sighting", () => {
    const csv = objectsCsv(proofs, tree, autopsy(tree, proofs)).trim().split("\n");
    expect(csv).toHaveLength(157);
    const coco = JSON.parse(cocoJson("fruitnerf-tree-01", tree, buildCameras(tree), []));
    expect(coco.images).toHaveLength(12);
    expect(coco.annotations).toHaveLength(171);
    expect(coco.annotations.every((a: { bbox: number[] }) => a.bbox[2]! > 0)).toBe(true);
  });
});
