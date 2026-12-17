/**
 * Verifies a Firebase Auth ID token the way the Admin SDK does, without the Admin SDK: an RS256
 * signature by one of Google's `securetoken` keys, then the claims Firebase documents
 * (https://firebase.google.com/docs/auth/admin/verify-id-tokens#verify_id_tokens_using_a_third-party_jwt_library).
 * Only Google-provider sign-ins that happened in the last few minutes are accepted, so a leaked
 * older token cannot be turned into a fresh session.
 */
import { createPublicKey, verify, type KeyObject } from "node:crypto";

export const SECURETOKEN_JWKS = "https://www.googleapis.com/service_accounts/v1/jwk/securetoken@system.gserviceaccount.com";
/** How recent the Google sign-in must be when its token is traded for a session. */
export const MAX_SIGN_IN_AGE_S = 5 * 60;
const CLOCK_SKEW_S = 60;

export interface FirebaseIdentity {
  uid: string;
  /** The Google account id (`sub` of Google's own id_token), when Firebase reports it. */
  googleSub: string | null;
  email: string | null;
  emailVerified: boolean;
  name: string | null;
  picture: string | null;
}

export type FirebaseTokenError = "malformed" | "bad_signature" | "bad_claims" | "expired" | "stale" | "wrong_provider" | "keys_unavailable";

export class FirebaseTokenRejected extends Error {
  constructor(public readonly reason: FirebaseTokenError) {
    super(`Firebase ID token rejected: ${reason}`);
    this.name = "FirebaseTokenRejected";
  }
}

export type KeyLookup = (kid: string) => Promise<KeyObject | null>;

interface Claims {
  iss?: unknown;
  aud?: unknown;
  sub?: unknown;
  iat?: unknown;
  exp?: unknown;
  auth_time?: unknown;
  email?: unknown;
  email_verified?: unknown;
  name?: unknown;
  picture?: unknown;
  firebase?: { sign_in_provider?: unknown; identities?: Record<string, unknown> };
}

const str = (v: unknown): string | null => (typeof v === "string" && v.length > 0 ? v : null);
/** Profile text goes into the session cookie, so keep it well inside the 4 KB cookie limit. */
const short = (v: unknown, max: number): string | null => {
  const t = str(v);
  return t && t.length <= max ? t : null;
};
const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

function decodePart<T>(part: string | undefined): T {
  if (!part) throw new FirebaseTokenRejected("malformed");
  let v: unknown;
  try {
    v = JSON.parse(Buffer.from(part, "base64url").toString("utf8"));
  } catch {
    throw new FirebaseTokenRejected("malformed");
  }
  if (typeof v !== "object" || v === null || Array.isArray(v)) throw new FirebaseTokenRejected("malformed");
  return v as T;
}

export async function verifyFirebaseIdToken(
  token: string,
  opts: { projectId: string; keys: KeyLookup; nowS?: number },
): Promise<FirebaseIdentity> {
  const now = opts.nowS ?? Date.now() / 1000;
  const parts = token.split(".");
  if (parts.length !== 3 || token.length > 8192) throw new FirebaseTokenRejected("malformed");
  const [h, p, s] = parts as [string, string, string];
  const header = decodePart<{ alg?: unknown; kid?: unknown }>(h);
  const kid = str(header.kid);
  if (header.alg !== "RS256" || !kid) throw new FirebaseTokenRejected("malformed");

  const key = await opts.keys(kid);
  if (!key) throw new FirebaseTokenRejected("bad_signature");
  const ok = verify("RSA-SHA256", Buffer.from(`${h}.${p}`), key, Buffer.from(s, "base64url"));
  if (!ok) throw new FirebaseTokenRejected("bad_signature");

  const c = decodePart<Claims>(p);
  const sub = str(c.sub);
  const exp = num(c.exp);
  const iat = num(c.iat);
  const authTime = num(c.auth_time);
  if (
    c.aud !== opts.projectId ||
    c.iss !== `https://securetoken.google.com/${opts.projectId}` ||
    !sub ||
    sub.length > 128 ||
    exp === null ||
    iat === null ||
    authTime === null ||
    iat > now + CLOCK_SKEW_S ||
    authTime > now + CLOCK_SKEW_S
  ) {
    throw new FirebaseTokenRejected("bad_claims");
  }
  if (exp <= now) throw new FirebaseTokenRejected("expired");
  if (now - authTime > MAX_SIGN_IN_AGE_S) throw new FirebaseTokenRejected("stale");
  if (c.firebase?.sign_in_provider !== "google.com") throw new FirebaseTokenRejected("wrong_provider");

  const googleIds = c.firebase.identities?.["google.com"];
  const googleSub = Array.isArray(googleIds) ? str(googleIds[0]) : null;
  const picture = short(c.picture, 1024);
  return {
    uid: sub,
    googleSub,
    email: short(c.email, 254),
    emailVerified: c.email_verified === true,
    name: str(c.name)?.slice(0, 120) ?? null,
    picture: picture?.startsWith("https://") ? picture : null,
  };
}

/** Google's published signing keys, cached for as long as Google's Cache-Control allows. */
export function googleSecuretokenKeys(fetchImpl?: typeof fetch): KeyLookup {
  let cache: { keys: Map<string, KeyObject>; until: number; at: number } | null = null;
  let inflight: Promise<Map<string, KeyObject>> | null = null;

  const load = () =>
    (inflight ??= (async () => {
      try {
        const res = await (fetchImpl ?? globalThis.fetch)(SECURETOKEN_JWKS, { cache: "no-store" });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const body = (await res.json()) as { keys?: (JsonWebKey & { kid?: string; kty?: string })[] };
        const keys = new Map<string, KeyObject>();
        for (const jwk of body.keys ?? []) {
          if (jwk.kid && jwk.kty === "RSA") keys.set(jwk.kid, createPublicKey({ key: jwk, format: "jwk" }));
        }
        const maxAge = Number(/max-age=(\d+)/.exec(res.headers.get("cache-control") ?? "")?.[1] ?? 3600);
        cache = { keys, until: Date.now() + Math.min(maxAge, 6 * 3600) * 1000, at: Date.now() };
        return keys;
      } finally {
        inflight = null;
      }
    })());

  return async (kid) => {
    try {
      if (cache && cache.until > Date.now()) {
        const hit = cache.keys.get(kid);
        if (hit) return hit;
        // An unknown kid may be a fresh rotation, but refetch at most once a minute so junk tokens cannot hammer Google.
        if (Date.now() - cache.at < 60_000) return null;
      }
      return (await load()).get(kid) ?? null;
    } catch {
      throw new FirebaseTokenRejected("keys_unavailable");
    }
  };
}
