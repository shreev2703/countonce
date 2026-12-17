"use client";

import { useEffect, useState } from "react";

import { Button } from "@/components/ui/button";
import { completeRedirectSignIn, getFirebaseAuth, signInErrorMessage, signInWithGoogle } from "@/lib/firebase/client";

/** A full load, so every server component and the header see the new session cookie. */
function go(next: string) {
  window.location.assign(next);
}

/** "Continue with Google" through Firebase Auth: a popup, or a redirect when popups are blocked. */
export function FirebaseSignIn({ next }: { next: string }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Coming back from the redirect fallback: finish it and go where the visitor was headed.
  useEffect(() => {
    let live = true;
    // Load the SDK now, so the click opens the popup straight away and keeps the browser's
    // user-gesture allowance (a late popup gets blocked).
    void getFirebaseAuth();
    completeRedirectSignIn().then(
      (dest) => {
        if (live && dest) go(dest);
      },
      (err: unknown) => {
        if (live) setError(signInErrorMessage(err));
      },
    );
    return () => {
      live = false;
    };
  }, []);

  async function start() {
    setBusy(true);
    setError(null);
    try {
      const out = await signInWithGoogle(next);
      if (out.kind === "signed-in") return go(next);
      if (out.kind === "cancelled") setBusy(false);
      // "redirecting": the page is leaving, so the button stays busy.
    } catch (err) {
      setError(signInErrorMessage(err));
      setBusy(false);
    }
  }

  return (
    <div className="flex flex-col gap-3" data-testid="firebase-signin">
      <Button type="button" size="lg" variant="outline" onClick={start} disabled={busy} aria-busy={busy}>
        <GoogleG />
        {busy ? "Signing in…" : "Continue with Google"}
      </Button>
      {error && (
        <p role="alert" className="rounded-md border border-status-rejected p-3 text-sm">
          {error}
        </p>
      )}
    </div>
  );
}

function GoogleG() {
  return (
    <svg aria-hidden="true" viewBox="0 0 48 48" className="size-4 shrink-0">
      <path fill="#FFC107" d="M43.6 20.5H42V20H24v8h11.3C33.7 32.7 29.2 36 24 36c-6.6 0-12-5.4-12-12s5.4-12 12-12c3.1 0 5.8 1.2 7.9 3.1l5.7-5.7C34 6.1 29.3 4 24 4 12.9 4 4 12.9 4 24s8.9 20 20 20 20-8.9 20-20c0-1.3-.1-2.4-.4-3.5z" />
      <path fill="#FF3D00" d="m6.3 14.7 6.6 4.8C14.7 15.1 19 12 24 12c3.1 0 5.8 1.2 7.9 3.1l5.7-5.7C34 6.1 29.3 4 24 4 16.3 4 9.7 8.3 6.3 14.7z" />
      <path fill="#4CAF50" d="M24 44c5.2 0 9.9-2 13.4-5.2l-6.2-5.2C29.2 35.1 26.7 36 24 36c-5.2 0-9.6-3.3-11.3-8l-6.5 5C9.5 39.6 16.2 44 24 44z" />
      <path fill="#1976D2" d="M43.6 20.5H42V20H24v8h11.3c-.8 2.2-2.2 4.2-4.1 5.6l6.2 5.2C37 39.2 44 34 44 24c0-1.3-.1-2.4-.4-3.5z" />
    </svg>
  );
}
