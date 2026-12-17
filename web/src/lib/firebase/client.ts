/**
 * Firebase Auth in the browser, loaded on demand and used only to sign in. The SDK is imported
 * dynamically so pages that never sign in do not ship it, and nothing loads without the Firebase
 * env vars. A Google sign-in is traded at `/api/auth/firebase` for the server session cookie, then
 * the browser's Firebase state is cleared: the server session is the one source of truth for who
 * is signed in (header, `/new`, `/history`, the API proxy).
 */
import type { Auth, User } from "firebase/auth";

import { safeNext } from "@/lib/safe-next";

import { firebaseConfig } from "./config";

/** Where to go after a redirect sign-in comes back (the popup flow never leaves the page). */
const NEXT_KEY = "co_firebase_next";

let authPromise: Promise<Auth | null> | null = null;

/** The shared Auth instance, or null when Firebase is not configured or this is the server. */
export function getFirebaseAuth(): Promise<Auth | null> {
  const config = firebaseConfig();
  if (!config || typeof window === "undefined") return Promise.resolve(null);
  authPromise ??= (async () => {
    const [{ getApp, getApps, initializeApp }, fa] = await Promise.all([import("firebase/app"), import("firebase/auth")]);
    const app = getApps().length ? getApp() : initializeApp(config);
    // Tab-scoped persistence: a half-finished sign-in never outlives the tab, and the redirect
    // fallback still survives its round trip to Google.
    try {
      return fa.initializeAuth(app, { persistence: fa.browserSessionPersistence, popupRedirectResolver: fa.browserPopupRedirectResolver });
    } catch {
      return fa.getAuth(app); // already initialized (fast refresh in development)
    }
  })().catch((err: unknown) => {
    authPromise = null;
    console.error("Firebase Auth failed to load", err);
    return null;
  });
  return authPromise;
}

export class SignInError extends Error {
  constructor(public readonly code: string) {
    super(`Sign-in failed: ${code}`);
    this.name = "SignInError";
  }
}

export type GoogleSignInOutcome = { kind: "signed-in" } | { kind: "redirecting" } | { kind: "cancelled" };

/** Popups the browser will not open fall back to a full-page redirect. */
const REDIRECT_FALLBACK = new Set(["auth/popup-blocked", "auth/operation-not-supported-in-this-environment"]);
const CANCELLED = new Set(["auth/popup-closed-by-user", "auth/cancelled-popup-request", "auth/user-cancelled"]);

/**
 * Google sign-in with a popup (or a redirect when popups are blocked), then the server session.
 * Resolves "signed-in" once the session cookie is set. Throws on real failures.
 */
export async function signInWithGoogle(next: string): Promise<GoogleSignInOutcome> {
  const auth = await getFirebaseAuth();
  if (!auth) throw new SignInError("firebase_not_configured");
  const { GoogleAuthProvider, signInWithPopup, signInWithRedirect } = await import("firebase/auth");
  const provider = new GoogleAuthProvider();
  provider.setCustomParameters({ prompt: "select_account" });
  let user: User;
  try {
    user = (await signInWithPopup(auth, provider)).user;
  } catch (err) {
    const code = firebaseErrorCode(err);
    if (code && CANCELLED.has(code)) return { kind: "cancelled" };
    if (!code || !REDIRECT_FALLBACK.has(code)) throw err;
    sessionStorage.setItem(NEXT_KEY, safeNext(next));
    await signInWithRedirect(auth, provider);
    return { kind: "redirecting" };
  }
  await startServerSession(auth, user);
  return { kind: "signed-in" };
}

/** After a redirect sign-in: sets the session and gives the page to return to, else null. */
export async function completeRedirectSignIn(): Promise<string | null> {
  const stored = typeof window === "undefined" ? null : sessionStorage.getItem(NEXT_KEY);
  if (stored === null) return null;
  sessionStorage.removeItem(NEXT_KEY);
  const auth = await getFirebaseAuth();
  if (!auth) return null;
  const { getRedirectResult } = await import("firebase/auth");
  const result = await getRedirectResult(auth);
  if (!result?.user) return null;
  await startServerSession(auth, result.user);
  return safeNext(stored);
}

/** Trade the fresh ID token for the server session cookie, then forget the Firebase user. */
async function startServerSession(auth: Auth, user: User): Promise<void> {
  const { signOut } = await import("firebase/auth");
  try {
    const idToken = await user.getIdToken();
    const res = await fetch("/api/auth/firebase", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ idToken }),
      credentials: "same-origin",
    });
    if (!res.ok) {
      const body = (await res.json().catch(() => ({}))) as { error?: string };
      throw new SignInError(body.error ?? `http_${res.status}`);
    }
  } finally {
    await signOut(auth).catch(() => undefined);
  }
}

export function firebaseErrorCode(err: unknown): string | null {
  return typeof err === "object" && err !== null && "code" in err && typeof err.code === "string" ? err.code : null;
}

/** A sentence a visitor can act on, for the errors worth explaining. */
export function signInErrorMessage(err: unknown): string {
  switch (firebaseErrorCode(err)) {
    case "auth/unauthorized-domain":
      return "This site's domain is not in the Firebase project's authorized domains yet.";
    case "auth/operation-not-allowed":
      return "Google sign-in is not enabled in the Firebase project yet.";
    case "auth/network-request-failed":
      return "Could not reach Google. Check your connection and try again.";
    case "auth/invalid-api-key":
    case "auth/api-key-not-valid.-please-pass-a-valid-api-key.":
      return "The Firebase API key on this deployment is not valid.";
    case "firebase_not_configured":
      return "Firebase sign-in is not fully configured on this deployment (the project id is missing).";
    case "session_not_configured":
      return "Signed in with Google, but this server cannot keep a session yet (COUNTONCE_SESSION_SECRET is not set).";
    case "stale_sign_in":
      return "That sign-in took too long to finish. Try again.";
    case "keys_unavailable":
      return "Could not check the sign-in with Google just now. Try again in a minute.";
    case "api_exchange_failed":
      return "Signed in with Google, but the CountOnce API did not answer. Try again in a minute.";
    default:
      return "Google sign-in did not complete. Try again.";
  }
}
