"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useId, useRef, useState } from "react";

import { safeNext } from "@/lib/safe-next";

export interface Me {
  signedIn: boolean;
  name?: string;
  email?: string | null;
  picture?: string | null;
}

/** The session, fetched on the client so `/` and `/demo` stay static. Shared by the header's CTA. */
export function useMe(enabled = true) {
  return useQuery({
    queryKey: ["me"],
    queryFn: async () => (await fetch("/api/auth/me")).json() as Promise<Me>,
    staleTime: 60_000,
    enabled,
  });
}

/** The name the trigger shows: the first word of the display name, else the email's local part. */
export function shortName(me: Pick<Me, "name" | "email">): string {
  const first = me.name?.trim().split(/\s+/)[0]?.replace(/^["'“‘(]+|["'”’)]+$/g, "");
  if (first) return first;
  return me.email?.split("@")[0] || "Account";
}

const link = "site-nav-link shrink-0 whitespace-nowrap";

function Avatar({ picture, initial }: { picture?: string | null; initial: string }) {
  return picture ? (
    // Google profile photos are tiny and come from googleusercontent.com; no optimizer round-trip.
    // eslint-disable-next-line @next/next/no-img-element
    <img src={picture} alt="" width={22} height={22} referrerPolicy="no-referrer" className="size-[22px] shrink-0 rounded-full" />
  ) : (
    <span aria-hidden="true" className="grid size-[22px] shrink-0 place-items-center rounded-full border border-current text-[0.625rem] font-semibold">
      {initial}
    </span>
  );
}

/**
 * The header's account control. Signed out: a Sign in link back to this page. Signed in (Firebase
 * Google, server Google OAuth or the dev sign-in, all one server session): a compact trigger, the
 * avatar and first name, that opens a small panel with the full name and email, New count, History
 * and Sign out. The panel closes on Escape, an outside click, a scroll or a page change.
 */
export function AuthNav() {
  const path = usePathname() ?? "/";
  const q = useMe();
  const [openAt, setOpenAt] = useState<string | null>(null);
  const open = openAt === path;
  const wrap = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const panelId = useId();

  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent) => {
      if (!wrap.current?.contains(e.target as Node)) setOpenAt(null);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      setOpenAt(null);
      trigger.current?.focus();
    };
    const onScroll = () => setOpenAt(null);
    document.addEventListener("pointerdown", onDown);
    document.addEventListener("keydown", onKey);
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      document.removeEventListener("pointerdown", onDown);
      document.removeEventListener("keydown", onKey);
      window.removeEventListener("scroll", onScroll);
    };
  }, [open]);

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
  const me = q.data;
  const full = me.name || me.email || "Account";
  const first = shortName(me);
  const close = () => setOpenAt(null);

  return (
    <div ref={wrap} className="account">
      <button
        ref={trigger}
        type="button"
        className="account-trigger"
        aria-expanded={open}
        aria-controls={panelId}
        aria-label={`Account: ${full}`}
        title={me.email ?? undefined}
        data-testid="nav-account"
        onClick={() => setOpenAt(open ? null : path)}
      >
        <Avatar picture={me.picture} initial={full.charAt(0).toUpperCase()} />
        <span className="account-name">{first}</span>
        <svg aria-hidden viewBox="0 0 12 12" className="account-chevron">
          <path d="M3 4.5 6 7.5l3-3" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </button>
      <div id={panelId} className="account-panel" hidden={!open} data-testid="account-panel">
        <div className="account-who">
          <Avatar picture={me.picture} initial={full.charAt(0).toUpperCase()} />
          <div className="min-w-0">
            <p className="account-full">{full}</p>
            {me.email && me.email !== full && <p className="account-email">{me.email}</p>}
          </div>
        </div>
        <nav aria-label="Account" className="account-links">
          <Link href="/new" className="account-item" onClick={close}>
            New count
          </Link>
          <Link href="/history" className="account-item" onClick={close}>
            History
          </Link>
        </nav>
        <form action="/api/auth/signout" method="post" className="account-foot">
          <button type="submit" className="account-item account-signout" aria-label={`Sign out ${me.name ?? ""}`.trim()}>
            Sign out
          </button>
        </form>
      </div>
    </div>
  );
}
