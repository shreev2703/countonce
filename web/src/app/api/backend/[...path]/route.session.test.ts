// @vitest-environment node
import { NextRequest } from "next/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { newSession } from "@/lib/server/session";

let cookie: string | undefined;
vi.mock("next/headers", () => ({ cookies: async () => ({ get: () => (cookie ? { value: cookie } : undefined) }) }));

const { GET } = await import("./route");
const call = (path: string[]) => GET(new NextRequest(`http://localhost/api/backend/${path.join("/")}`), { params: Promise.resolve({ path }) });

describe("BFF proxy: signed-in requests", () => {
  beforeEach(() => {
    vi.stubEnv("COUNTONCE_SESSION_SECRET", "unit-test-session-secret");
    vi.stubEnv("COUNTONCE_API_URL", "http://api.invalid");
  });
  afterEach(() => {
    cookie = undefined;
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
  });

  it("answers 401 without a session (the browser then goes to /signin)", async () => {
    expect((await call(["jobs"])).status).toBe(401);
  });

  it("answers 403, not 401, for an identity-only session, so the browser does not loop through /signin", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    cookie = newSession({ userId: "google:1", apiKey: null, name: "Ada", email: null });
    const res = await call(["jobs"]);
    expect(res.status).toBe(403);
    expect((await res.json()).error.code).toBe("ERR_NO_API_ACCOUNT");
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("forwards the session's API key as a bearer token", async () => {
    const fetchMock = vi.fn(async () => Response.json({ jobs: [] }));
    vi.stubGlobal("fetch", fetchMock);
    cookie = newSession({ userId: "google:1", apiKey: "co_key", name: "Ada", email: null });
    const res = await call(["jobs"]);
    expect(res.status).toBe(200);
    const init = (fetchMock.mock.calls[0] as unknown as [string, RequestInit])[1];
    expect(new Headers(init.headers).get("authorization")).toBe("Bearer co_key");
  });
});
