// @vitest-environment node
import { NextRequest } from "next/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { GET } from "./route";

const call = (path: string[]) => GET(new NextRequest(`http://localhost/api/backend/${path.join("/")}`), { params: Promise.resolve({ path }) });

describe("BFF proxy: the public status poll", () => {
  beforeEach(() => {
    process.env.COUNTONCE_API_URL = "http://api.invalid";
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("answers 200 { offline: true } when the API is unreachable, so the browser logs no failed request", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("fetch failed")));
    const res = await call(["status"]);
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ offline: true });
    expect(res.headers.get("cache-control")).toBe("no-store");
  });

  it("answers 200 { offline: true } when the API itself fails with a 5xx", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("bad gateway", { status: 502 })));
    const res = await call(["status"]);
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ offline: true });
  });

  it("passes a live status through unchanged", async () => {
    const body = { workers_online: 1, processing_paused: false, queue: { queued: 0, running: 0 }, recent: [] };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json(body)));
    const res = await call(["status"]);
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual(body);
  });

  it("still reports an unreachable API as 502 on other open routes", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("fetch failed")));
    const res = await call(["health"]);
    expect(res.status).toBe(502);
    expect((await res.json()).error.code).toBe("ERR_API_UNREACHABLE");
  });
});
