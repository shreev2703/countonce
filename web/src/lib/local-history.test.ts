import { readFileSync } from "node:fs";
import { join } from "node:path";
import { beforeEach, describe, expect, it } from "vitest";

import { parseResult } from "@/lib/schemas/result";

import { HISTORY_KEY, HISTORY_LIMIT, clearRuns, loadRuns, parseRuns, removeRun, runFromResult, runsSnapshot, saveRun, type LocalRun } from "./local-history";

const raw = JSON.parse(readFileSync(join(process.cwd(), "public/demo/tiny/result.json"), "utf8"));
const result = parseResult(raw);

const run = (id: string, at: number, extra: Partial<LocalRun> = {}): LocalRun => ({ ...runFromResult(result, at, id), ...extra });

describe("local run history", () => {
  beforeEach(() => localStorage.clear());

  it("summarises a result: label, exclusions, count, range and confidence", () => {
    const r = runFromResult({ ...result, negative_prompts: [" green apples ", ""] }, 1_700_000_000_000, "a");
    expect(r).toMatchObject({
      id: "a",
      at: 1_700_000_000_000,
      prompt: result.prompt.trim(),
      exclusions: ["green apples"],
      count: result.count,
      low: result.interval.low,
      high: result.interval.high,
      level: result.interval.level,
    });
    expect(["High", "Medium", "Low"]).toContain(r.confidence);
    expect(r.reason.length).toBeGreaterThan(0);
  });

  it("records exactly the exclusions the result says were applied", () => {
    expect(runFromResult({ ...result, negative_prompts: [] }).exclusions).toEqual([]);
    expect(runFromResult({ ...result, negative_prompts: ["thermos", "metal bottle"] }).exclusions).toEqual(["thermos", "metal bottle"]);
  });

  it("saves newest first, replaces a re-saved id and caps the list", () => {
    saveRun(localStorage, run("old", 1));
    saveRun(localStorage, run("new", 2));
    expect(loadRuns(localStorage).map((r) => r.id)).toEqual(["new", "old"]);
    saveRun(localStorage, run("old", 3, { count: 99 }));
    expect(loadRuns(localStorage).map((r) => [r.id, r.count])).toEqual([["old", 99], ["new", result.count]]);
    for (let i = 0; i < HISTORY_LIMIT + 5; i++) saveRun(localStorage, run(`r${i}`, 10 + i));
    const all = loadRuns(localStorage);
    expect(all).toHaveLength(HISTORY_LIMIT);
    expect(all[0]?.id).toBe(`r${HISTORY_LIMIT + 4}`);
  });

  it("removes one run and clears all", () => {
    saveRun(localStorage, run("a", 1));
    saveRun(localStorage, run("b", 2));
    removeRun(localStorage, "a");
    expect(loadRuns(localStorage).map((r) => r.id)).toEqual(["b"]);
    clearRuns(localStorage);
    expect(localStorage.getItem(HISTORY_KEY)).toBeNull();
    expect(loadRuns(localStorage)).toEqual([]);
  });

  it("ignores corrupt or foreign data instead of throwing", () => {
    expect(parseRuns("not json")).toEqual([]);
    expect(parseRuns('{"a":1}')).toEqual([]);
    const good = run("ok", 5);
    expect(parseRuns(JSON.stringify([{ id: "bad" }, good, null]))).toEqual([good]);
  });

  it("reports a failed write when storage refuses it", () => {
    const full = { getItem: () => null, setItem: () => { throw new Error("QuotaExceededError"); }, removeItem: () => undefined } as unknown as Storage;
    expect(saveRun(full, run("a", 1))).toBe(false);
  });

  it("returns a stable snapshot until the stored list changes", () => {
    saveRun(localStorage, run("a", 1));
    const first = runsSnapshot();
    expect(runsSnapshot()).toBe(first);
    saveRun(localStorage, run("b", 2));
    expect(runsSnapshot()).not.toBe(first);
    expect(runsSnapshot().map((r) => r.id)).toEqual(["b", "a"]);
  });
});
