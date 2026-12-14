import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { glideDuration, glideTo, gliding } from "./glide";

describe("glideDuration", () => {
  it("stays between a short nudge and a capped long jump, either direction", () => {
    expect(glideDuration(0)).toBe(320);
    expect(glideDuration(10)).toBe(320);
    expect(glideDuration(-10)).toBe(320);
    expect(glideDuration(2_000)).toBeGreaterThan(320);
    expect(glideDuration(2_000)).toBeLessThan(900);
    expect(glideDuration(1e7)).toBe(900);
    expect(glideDuration(-1e7)).toBe(900);
  });
});

describe("glideTo", () => {
  let now = 0;
  let frames = new Map<number, FrameRequestCallback>();
  let nextId = 1;
  const tick = (ms: number) => {
    now += ms;
    const run = [...frames.values()];
    frames = new Map();
    run.forEach((f) => f(now));
  };

  beforeEach(() => {
    now = 0;
    frames = new Map();
    vi.spyOn(performance, "now").mockImplementation(() => now);
    vi.stubGlobal("requestAnimationFrame", (f: FrameRequestCallback) => {
      frames.set(nextId, f);
      return nextId++;
    });
    vi.stubGlobal("cancelAnimationFrame", (id: number) => frames.delete(id));
    Object.defineProperty(document.documentElement, "scrollHeight", { configurable: true, value: 10_000 });
    window.scrollY = 0;
    vi.spyOn(window, "scrollTo").mockImplementation(((o: ScrollToOptions) => {
      window.scrollY = o.top ?? window.scrollY;
    }) as typeof window.scrollTo);
  });
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("steps the page over several frames, never with native smooth scrolling, and lands on target", async () => {
    const done = glideTo(1_000);
    expect(gliding()).toBe(true);
    const seen: number[] = [];
    for (let i = 0; i < 80 && frames.size; i++) {
      tick(16);
      seen.push(window.scrollY);
    }
    await done;
    expect(gliding()).toBe(false);
    expect(window.scrollY).toBe(1_000);
    expect(new Set(seen).size).toBeGreaterThan(5);
    for (const [o] of vi.mocked(window.scrollTo).mock.calls as unknown as [ScrollToOptions][]) expect(o.behavior).toBe("instant");
  });

  it("stops at once on a wheel", async () => {
    const done = glideTo(1_000);
    tick(16);
    tick(16);
    window.dispatchEvent(new Event("wheel"));
    await done;
    expect(gliding()).toBe(false);
    const at = window.scrollY;
    tick(16);
    expect(window.scrollY).toBe(at);
    expect(at).toBeLessThan(1_000);
  });

  it("yields to a scroll it did not make", async () => {
    const done = glideTo(1_000);
    tick(16);
    window.scrollY = 5_000;
    tick(16);
    await done;
    expect(window.scrollY).toBe(5_000);
  });

  it("is a no-op when already there", async () => {
    window.scrollY = 300;
    await glideTo(300.2);
    expect(gliding()).toBe(false);
    expect(window.scrollTo).not.toHaveBeenCalled();
  });
});
