import { NextResponse, type NextRequest } from "next/server";

import { firebaseConfig } from "@/lib/firebase/config";
import { publicOrigin, sessionConfigured } from "@/lib/server/config";
import { signInUser } from "@/lib/server/exchange";
import { FirebaseTokenRejected, googleSecuretokenKeys, verifyFirebaseIdToken } from "@/lib/server/firebase-token";
import { cookieOptions, SESSION_COOKIE } from "@/lib/server/session";

export const dynamic = "force-dynamic";

/** One key cache per server instance; Google rotates the keys every few hours. */
const keys = googleSecuretokenKeys();

type FirebaseSignInError =
  | "firebase_not_configured"
  | "session_not_configured"
  | "bad_request"
  | "bad_origin"
  | "invalid_token"
  | "stale_sign_in"
  | "keys_unavailable"
  | "api_exchange_failed";

const fail = (code: FirebaseSignInError, status: number) =>
  NextResponse.json({ ok: false, error: code }, { status, headers: { "cache-control": "no-store" } });

/**
 * Firebase Google sign-in -> server session. The browser signs in with Firebase, posts the fresh
 * ID token here, and gets the same sealed `co_session` cookie the server OAuth flow sets, so
 * `/new`, `/history` and the API proxy treat both sign-ins alike.
 */
export async function POST(req: NextRequest) {
  const cfg = firebaseConfig();
  if (!cfg?.projectId) return fail("firebase_not_configured", 503);
  if (!sessionConfigured()) return fail("session_not_configured", 503);

  // Login CSRF guard: only this site's own script may post a token (a cross-site form cannot send
  // JSON without a preflight, and browsers always send Origin on a POST).
  const origin = req.headers.get("origin");
  if (!origin || (origin !== req.nextUrl.origin && origin !== publicOrigin(req))) return fail("bad_origin", 403);
  if (!req.headers.get("content-type")?.toLowerCase().startsWith("application/json")) return fail("bad_request", 415);

  const body = (await req.json().catch(() => null)) as { idToken?: unknown } | null;
  const idToken = typeof body?.idToken === "string" ? body.idToken : null;
  if (!idToken) return fail("bad_request", 400);

  let who;
  try {
    who = await verifyFirebaseIdToken(idToken, { projectId: cfg.projectId, keys });
  } catch (err) {
    if (!(err instanceof FirebaseTokenRejected)) throw err;
    if (err.reason === "keys_unavailable") return fail("keys_unavailable", 503);
    return fail(err.reason === "stale" ? "stale_sign_in" : "invalid_token", 401);
  }

  let token: string;
  try {
    // Keyed on the Google account id, so this is the same CountOnce user as the server OAuth flow.
    token = await signInUser({
      provider: who.googleSub ? "google" : "firebase",
      subject: who.googleSub ?? who.uid,
      name: who.name ?? who.email ?? "Signed in",
      email: who.email,
      picture: who.picture,
    });
  } catch (err) {
    console.error("Firebase sign-in: API exchange failed", err);
    return fail("api_exchange_failed", 502);
  }
  const res = NextResponse.json({ ok: true }, { headers: { "cache-control": "no-store" } });
  res.cookies.set(SESSION_COOKIE, token, cookieOptions(req.nextUrl.protocol === "https:"));
  return res;
}
