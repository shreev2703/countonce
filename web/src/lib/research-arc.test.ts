import { describe, expect, it } from "vitest";

import { pct } from "./pivot-a";
import { detectorResult, finalRerun, finalRerunTable, maskLiftResult, oracleResult, v7Result } from "./research-arc";

describe("research arc (Q3-Q9), read from content/", () => {
  it("Q3: CountGD++ wins; SAM 3 fails", () => {
    const d = detectorResult();
    expect(d.winner).toBe("CountGD++");
    const [gd, cg, s3] = d.rows;
    expect(gd!.f1Diff).toBeNull();
    expect(cg!.passed).toBe(true);
    expect(s3!.passed).toBe(false);
    expect(cg!.f1).toBeGreaterThan(gd!.f1);
    expect(cg!.f1.toFixed(3)).toBe("0.554");
  });

  it("Q4: 5,701 runs, 81% of the k=5 error removed, merging still needs work", () => {
    const o = oracleResult();
    expect(o.runs).toBe(5701);
    expect(Math.round(o.removedShare * 100)).toBe(81);
    expect(o.outcome).toBe("merging still needs work");
    expect(o.v4[3]!).toBeGreaterThan(o.v4[2]!);
  });

  it("Q5: G-A part 1 not met; k=20 above k=10; fails Sum at k=5 and Max at k=20", () => {
    const q = finalRerun();
    expect(q.met).toBe(false);
    expect([pct(q.k10), pct(q.k20)]).toEqual(["45.7%", "94.5%"]);
    expect(q.thresholds).toEqual([0.4]);
    expect(q.failed.map((f) => `${f.baseline}@${f.k}`)).toEqual(["Sum@5", "Max@20"]);
    expect(q.runsOk).toBe(q.runs);
  });

  it("Q6 and Q9: neither adopted", () => {
    const m = maskLiftResult();
    expect(m.adopted).toBe(false);
    expect(m.k10.mape_mask).toBeGreaterThan(m.k10.mape_box);
    const v = v7Result();
    expect(v.adopted).toBe(false);
    expect(v.worseThanV4At).toEqual(["3", "5", "10"]);
    expect(pct(v.onFruitFrac20)).toBe("95.1%");
  });

  it("the final-rerun table has every method at every k", () => {
    const t = finalRerunTable();
    expect(t.map((r) => r.method)).toContain("co_v7_vggt");
    for (const r of t) expect(r.mape.every((x) => typeof x === "number")).toBe(true);
    expect(pct(t.find((r) => r.method === "co_v7_vggt")!.mape[3]!)).toBe("79.8%");
  });
});
