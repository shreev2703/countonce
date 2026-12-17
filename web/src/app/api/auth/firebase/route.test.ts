// @vitest-environment node
import { NextRequest } from "next/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { readSession, SESSION_COOKIE, type Session } from "@/lib/server/session";
import { claims, jwks, mint, PROJECT } from "@/test/firebase-token-fixtures";

import { POST } from "./route";

const ORIGIN = "http://localhost:3000";
const now = () => Math.floor(Date.now() / 1000);

function post(body: unknown, headers: Record<string, string> = { origin: ORIGIN, "content-type": "application/json" }) {
  return POST(new NextRequest(`${ORIGIN}/api/auth/firebase`, { method: "POST", headers, body: typeof body === "string" ? body : JSON.stringify(body) }));
}

/** Google's JWKS, plus the CountOnce API's /auth/exchange when a test wants one. */
function stubNetwork(exchange?: (req: Request) => Response | Promise<Response>) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input instanceof Request ? input.url : input);
    if (url.startsWith("https://www.googleapis.com/")) return Response.json(jwks(), { headers: { "cache-control": "max-age=3600" } });
    if (url.endsWith("/auth/exchange") && exchange) return exchange(new Request(url, init));
    throw new TypeError(`unexpected fetch ${url}`);
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

const sessionFrom = (res: Response): Session | null => {
  const cookie = res.headers.get("set-cookie") ?? "";
  const value = new RegExp(`${SESSION_COOKIE}=([^;]+)`).exec(cookie)?.[1];
  return readSession(value);
};

describe("POST /api/auth/firebase", () => {
  beforeEach(() => {
    vi.stubEnv("NEXT_PUBLIC_FIREBASE_API_KEY", "test-api-key");
    vi.stubEnv("NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN", `${PROJECT}.firebaseapp.com`);
    vi.stubEnv("NEXT_PUBLIC_FIREBASE_PROJECT_ID", "");
    vi.stubEnv("COUNTONCE_SESSION_SECRET", "unit-test-session-secret");
    vi.stubEnv("COUNTONCE_AUTH_SECRET", "");
    vi.stubEnv("COUNTONCE_PUBLIC_URL", "");
    vi.stubEnv("COUNTONCE_API_URL", "http://api.test");
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
  });

  it("trades a fresh Google token for an httpOnly session cookie (worker-only: identity, no API key)", async () => {
    stubNetwork();
    const res = await post({ idToken: mint(claims(now())) });
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ ok: true });
    const cookie = res.headers.get("set-cookie") ?? "";
    expect(cookie).toMatch(/HttpOnly/i);
    expect(cookie).toMatch(/SameSite=lax/i);
    expect(sessionFrom(res)).toMatchObject({
      userId: "google:10987654321",
      apiKey: null,
      name: "Ada Lovelace",
      email: "ada@example.com",
      picture: "https://lh3.googleusercontent.com/a/photo",
    });
  });

  it("gets an API key from /auth/exchange when a CountOnce API is configured, keyed on the Google account", async () => {
    vi.stubEnv("COUNTONCE_AUTH_SECRET", "api-secret");
    let sent: { provider?: string; subject?: string } = {};
    let secret: string | null = null;
    stubNetwork(async (req) => {
      sent = await req.json();
      secret = req.headers.get("x-auth-secret");
      return Response.json({ user_id: "google:10987654321", api_key: "co_live_key" });
    });
    const res = await post({ idToken: mint(claims(now())) });
    expect(res.status).toBe(200);
    expect(sent).toEqual({ provider: "google", subject: "10987654321" });
    expect(secret).toBe("api-secret");
    expect(sessionFrom(res)).toMatchObject({ userId: "google:10987654321", apiKey: "co_live_key" });
  });

  it("answers 502 and sets no cookie when the API exchange fails", async () => {
    vi.stubEnv("COUNTONCE_AUTH_SECRET", "api-secret");
    stubNetwork(() => new Response("nope", { status: 500 }));
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    const res = await post({ idToken: mint(claims(now())) });
    expect(res.status).toBe(502);
    expect((await res.json()).error).toBe("api_exchange_failed");
    expect(res.headers.get("set-cookie")).toBeNull();
  });

  it("refuses posts from another origin or with no Origin (login CSRF)", async () => {
    stubNetwork();
    const token = mint(claims(now()));
    expect((await post({ idToken: token }, { origin: "https://evil.example", "content-type": "application/json" })).status).toBe(403);
    expect((await post({ idToken: token }, { "content-type": "application/json" })).status).toBe(403);
  });

  it("accepts the configured public origin behind a proxy", async () => {
    vi.stubEnv("COUNTONCE_PUBLIC_URL", "https://countonce.example");
    stubNetwork();
    const res = await post({ idToken: mint(claims(now())) }, { origin: "https://countonce.example", "content-type": "application/json" });
    expect(res.status).toBe(200);
  });

  it("refuses anything but a JSON body with a token", async () => {
    stubNetwork();
    expect((await post("idToken=x", { origin: ORIGIN, "content-type": "application/x-www-form-urlencoded" })).status).toBe(415);
    expect((await post("not json")).status).toBe(400);
    expect((await post({ idToken: 42 })).status).toBe(400);
  });

  it("answers 401 for a forged, expired or stale token", async () => {
    stubNetwork();
    const t = now();
    const bad = await post({ idToken: mint(claims(t, { aud: "another-project" })) });
    expect(bad.status).toBe(401);
    expect((await bad.json()).error).toBe("invalid_token");
    expect((await post({ idToken: mint(claims(t, { exp: t - 5 })) })).status).toBe(401);
    const stale = await post({ idToken: mint(claims(t, { auth_time: t - 3600 })) });
    expect(stale.status).toBe(401);
    expect((await stale.json()).error).toBe("stale_sign_in");
  });

  it("answers 503 when Firebase or the session secret is not configured", async () => {
    stubNetwork();
    vi.stubEnv("COUNTONCE_SESSION_SECRET", "");
    expect((await (await post({ idToken: "x" })).json()).error).toBe("session_not_configured");
    vi.stubEnv("COUNTONCE_SESSION_SECRET", "unit-test-session-secret");
    vi.stubEnv("NEXT_PUBLIC_FIREBASE_API_KEY", "");
    const res = await post({ idToken: "x" });
    expect(res.status).toBe(503);
    expect((await res.json()).error).toBe("firebase_not_configured");
  });

  it("needs an explicit project id with a custom auth domain", async () => {
    stubNetwork();
    vi.stubEnv("NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN", "auth.countonce.example");
    expect((await post({ idToken: mint(claims(now())) })).status).toBe(503);
    vi.stubEnv("NEXT_PUBLIC_FIREBASE_PROJECT_ID", PROJECT);
    expect((await post({ idToken: mint(claims(now())) })).status).toBe(200);
  });
});
