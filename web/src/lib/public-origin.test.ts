import { describe, expect, it } from "vitest";

import { publicOrigin } from "./public-origin";

describe("publicOrigin", () => {
  it("prefers COUNTONCE_PUBLIC_URL and strips trailing slashes", () => {
    expect(publicOrigin({ COUNTONCE_PUBLIC_URL: "https://a.example/", VERCEL_PROJECT_PRODUCTION_URL: "b.vercel.app" })).toBe("https://a.example");
  });
  it("falls back to the Vercel production host, then localhost", () => {
    expect(publicOrigin({ VERCEL_PROJECT_PRODUCTION_URL: "b.vercel.app" })).toBe("https://b.vercel.app");
    expect(publicOrigin({})).toBe("http://localhost:3000");
  });
});
