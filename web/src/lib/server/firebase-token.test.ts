// @vitest-environment node
import { describe, expect, it, vi } from "vitest";

import { claims, jwks, KID, mint, otherKey, PROJECT, publicKey } from "@/test/firebase-token-fixtures";

import { FirebaseTokenRejected, googleSecuretokenKeys, MAX_SIGN_IN_AGE_S, SECURETOKEN_JWKS, verifyFirebaseIdToken } from "./firebase-token";

const NOW = 1_800_000_000;
const keys = async (kid: string) => (kid === KID ? publicKey : null);
const check = (token: string, nowS = NOW) => verifyFirebaseIdToken(token, { projectId: PROJECT, keys, nowS });
const reason = async (p: Promise<unknown>) => {
  try {
    await p;
  } catch (e) {
    if (e instanceof FirebaseTokenRejected) return e.reason;
    throw e;
  }
  return "accepted";
};

describe("verifyFirebaseIdToken", () => {
  it("accepts a fresh Google sign-in and reads the Google account id and profile", async () => {
    expect(await check(mint(claims(NOW)))).toEqual({
      uid: "firebase-uid-123",
      googleSub: "10987654321",
      email: "ada@example.com",
      emailVerified: true,
      name: "Ada Lovelace",
      picture: "https://lh3.googleusercontent.com/a/photo",
    });
  });

  it("rejects a token signed by any other key, or with an unknown kid", async () => {
    expect(await reason(check(mint(claims(NOW), { key: otherKey })))).toBe("bad_signature");
    expect(await reason(check(mint(claims(NOW), { kid: "nope" })))).toBe("bad_signature");
  });

  it("rejects a tampered payload", async () => {
    const [h, , s] = mint(claims(NOW)).split(".");
    const forged = Buffer.from(JSON.stringify(claims(NOW, { sub: "someone-else" }))).toString("base64url");
    expect(await reason(check(`${h}.${forged}.${s}`))).toBe("bad_signature");
  });

  it("rejects malformed tokens and other algorithms", async () => {
    expect(await reason(check("not-a-jwt"))).toBe("malformed");
    expect(await reason(check("a.b.c"))).toBe("malformed");
    expect(await reason(check(mint(claims(NOW), { alg: "none" })))).toBe("malformed");
    expect(await reason(check(mint(claims(NOW), { alg: "HS256" })))).toBe("malformed");
    const nul = Buffer.from("null").toString("base64url");
    expect(await reason(check(`${nul}.${nul}.AAAA`))).toBe("malformed");
  });

  it("rejects another project's token (audience or issuer)", async () => {
    expect(await reason(check(mint(claims(NOW, { aud: "other-project" }))))).toBe("bad_claims");
    expect(await reason(check(mint(claims(NOW, { iss: "https://securetoken.google.com/other-project" }))))).toBe("bad_claims");
    expect(await reason(check(mint(claims(NOW, { iss: "https://accounts.google.com" }))))).toBe("bad_claims");
  });

  it("rejects missing subject, future iat or auth_time", async () => {
    expect(await reason(check(mint(claims(NOW, { sub: "" }))))).toBe("bad_claims");
    expect(await reason(check(mint(claims(NOW, { iat: NOW + 3600 }))))).toBe("bad_claims");
    expect(await reason(check(mint(claims(NOW, { auth_time: NOW + 3600 }))))).toBe("bad_claims");
  });

  it("rejects an expired token", async () => {
    expect(await reason(check(mint(claims(NOW, { exp: NOW - 1 }))))).toBe("expired");
  });

  it("rejects a valid token whose sign-in is older than the limit", async () => {
    const old = claims(NOW, { auth_time: NOW - MAX_SIGN_IN_AGE_S - 1 });
    expect(await reason(check(mint(old)))).toBe("stale");
    expect(await reason(check(mint(claims(NOW, { auth_time: NOW - MAX_SIGN_IN_AGE_S + 5 }))))).toBe("accepted");
  });

  it("accepts only the Google provider", async () => {
    const anon = claims(NOW, { firebase: { sign_in_provider: "anonymous", identities: {} } });
    expect(await reason(check(mint(anon)))).toBe("wrong_provider");
    const pw = claims(NOW, { firebase: { sign_in_provider: "password", identities: {} } });
    expect(await reason(check(mint(pw)))).toBe("wrong_provider");
  });

  it("drops a non-https picture and tolerates a missing Google identity", async () => {
    const out = await check(mint(claims(NOW, { picture: "http://example.com/p.png", firebase: { sign_in_provider: "google.com" } })));
    expect(out.picture).toBeNull();
    expect(out.googleSub).toBeNull();
  });

  it("keeps oversized profile fields out of the session", async () => {
    const out = await check(mint(claims(NOW, { name: "n".repeat(500), picture: `https://x.example/${"p".repeat(2000)}` })));
    expect(out.name).toHaveLength(120);
    expect(out.picture).toBeNull();
  });
});

describe("googleSecuretokenKeys", () => {
  const jwksResponse = () => Response.json(jwks(), { headers: { "cache-control": "public, max-age=19000, must-revalidate" } });

  it("fetches Google's JWKS once and serves known kids from the cache", async () => {
    const fetchImpl = vi.fn<(url: string) => Promise<Response>>(async () => jwksResponse());
    const lookup = googleSecuretokenKeys(fetchImpl as unknown as typeof fetch);
    expect(await lookup(KID)).not.toBeNull();
    expect(await lookup(KID)).not.toBeNull();
    expect(fetchImpl).toHaveBeenCalledTimes(1);
    expect(fetchImpl.mock.calls[0]?.[0]).toBe(SECURETOKEN_JWKS);
    // A full round trip with the fetched key.
    await expect(verifyFirebaseIdToken(mint(claims(NOW)), { projectId: PROJECT, keys: lookup, nowS: NOW })).resolves.toMatchObject({ uid: "firebase-uid-123" });
  });

  it("refetches for an unknown kid at most once a minute", async () => {
    const fetchImpl = vi.fn<(url: string) => Promise<Response>>(async () => jwksResponse());
    const lookup = googleSecuretokenKeys(fetchImpl as unknown as typeof fetch);
    await lookup(KID);
    expect(await lookup("rotated-kid")).toBeNull();
    expect(fetchImpl).toHaveBeenCalledTimes(1);
  });

  it("reports keys_unavailable when Google cannot be reached", async () => {
    const lookup = googleSecuretokenKeys((async () => new Response("down", { status: 503 })) as unknown as typeof fetch);
    expect(await reason(lookup(KID))).toBe("keys_unavailable");
  });
});
