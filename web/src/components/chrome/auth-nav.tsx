"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";
import { usePathname } from "next/navigation";

import { safeNext } from "@/lib/safe-next";

interface Me {
  signedIn: boolean;
  name?: string;
  email?: string | null;
  picture?: string | null;
}

const link = "site-nav-link shrink-0 whitespace-nowrap";

/**
 * Header links that depend on the session. Fetched on the client so `/` and `/demo` stay static.
 * Signed in (Firebase Google, server Google OAuth or the dev sign-in, all one server session):
 * the account, New count, History and Sign out. Signed out: a Sign in link back to this page.
 */
export function AuthNav() {
  const path = usePathname() ?? "/";
  const q = useQuery({
    queryKey: ["me"],
    queryFn: async () => (await fetch("/api/auth/me")).json() as Promise<Me>,
    staleTime: 60_000,
  });
  // Hold the slot until the session is known, so a signed-in visitor never sees "Sign in" flash.
  if (q.isPending) return <span className={link} aria-hidden="true" />;
  if (!q.data?.signedIn) {
    if (path === "/signin") return null;
    return (
      <Link href={`/signin?next=${encodeURIComponent(safeNext(path, "/"))}`} className={link}>
        Sign in
      </Link>
    );
  }
  const name = q.data.name || q.data.email || "Account";
  return (
    <>
      <span className="flex min-w-0 shrink-0 items-center gap-2" title={q.data.email ?? undefined} data-testid="nav-account">
        {q.data.picture ? (
          // Google profile photos are tiny and come from googleusercontent.com; no optimizer round-trip.
          // eslint-disable-next-line @next/next/no-img-element
          <img src={q.data.picture} alt="" width={22} height={22} referrerPolicy="no-referrer" className="size-[22px] shrink-0 rounded-full" />
        ) : (
          <span aria-hidden="true" className="grid size-[22px] shrink-0 place-items-center rounded-full border border-current text-[0.625rem] font-semibold">
            {name.charAt(0).toUpperCase()}
          </span>
        )}
        <span className={`${link} max-w-[10rem] truncate max-xl:sr-only`}>{name}</span>
      </span>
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
