"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";

interface Me {
  signedIn: boolean;
  name?: string;
}

/** Header links that depend on the session. Fetched on the client so `/` and `/demo` stay static. */
export function AuthNav() {
  const q = useQuery({
    queryKey: ["me"],
    queryFn: async () => (await fetch("/api/auth/me")).json() as Promise<Me>,
    staleTime: 60_000,
  });
  const link = "rounded-full px-3 py-1.5 font-medium text-muted-foreground transition-colors hover:text-foreground";
  if (!q.data?.signedIn) {
    // Google sign-in is hidden until OAuth is configured; the /signin route and auth code stay intact.
    return null;
  }
  return (
    <>
      <Link href="/new" className={link}>
        New count
      </Link>
      <Link href="/history" className={link}>
        History
      </Link>
      <form action="/api/auth/signout" method="post">
        <button type="submit" className={link} aria-label={`Sign out ${q.data.name ?? ""}`.trim()}>
          Sign out
        </button>
      </form>
    </>
  );
}
