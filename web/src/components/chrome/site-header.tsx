"use client";

/**
 * The floating header, anchored left: `[mark] CountOnce` (the Home link) and the page links, then
 * the account control (Sign in, or a compact avatar-and-first-name trigger whose panel holds the
 * account links; see `AuthNav`), GitHub (only while the repository is public), LinkedIn and the
 * primary action on the right: Try demo, or New count once signed in. The account control stays
 * in the bar at every width; below `lg` the other links fold behind a Menu button.
 *
 * It reads the section under it. Over a dark opener (the home film, a page's dark intro: any
 * `[data-nav-opener]`) it is fully transparent with no border; anywhere else a thin frosted surface
 * fades in, dark or light to match the nearest `[data-nav-theme]`. Opener text marked
 * `[data-nav-text]` that scrolls up under the bar also brings the frosted surface in, so the hero's
 * last lines never run into the links. Past the opener it hides on scroll down and glides back on
 * scroll up. One passive scroll listener, work batched into a frame.
 */
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useRef, useState } from "react";

import { LINKEDIN_URL, REPO_URL, repoPublic, TRY_DEMO } from "@/lib/site";
import { cn } from "@/lib/utils";

import { AuthNav, useMe } from "./auth-nav";
import { BrandMark } from "./brand-mark";

export const NAV = [
  { href: "/", label: "Home", match: [] },
  { href: "/how-it-works", label: "How it works", match: ["/how-it-works"] },
  { href: "/research", label: "Research", match: ["/research"] },
  { href: "/developers", label: "For Developers", match: ["/developers"] },
] as const;

/** Opacity of `n` as drawn: its own times every ancestor's up to the opener. */
function drawnOpacity(n: HTMLElement): number {
  let o = 1;
  for (let e: HTMLElement | null = n; e && o > 0.05; e = e.parentElement) {
    o *= Number.parseFloat(getComputedStyle(e).opacity);
    if (e.hasAttribute("data-nav-opener")) break;
  }
  return o;
}

/** True when visible opener text (hero copy, a dark intro's title) sits under the bar. */
function textUnderBar(barBottom: number): boolean {
  for (const n of document.querySelectorAll<HTMLElement>("[data-nav-opener] [data-nav-text]")) {
    const r = n.getBoundingClientRect();
    if (r.bottom <= 0 || r.top >= barBottom || r.height === 0) continue;
    if (getComputedStyle(n).visibility !== "hidden" && drawnOpacity(n) > 0.05) return true;
  }
  return false;
}

type Surface = "clear" | "dark" | "light";

export function SiteHeader({ auth = true, base = "light", start }: { auth?: boolean; base?: "dark" | "light"; start?: Surface }) {
  const path = usePathname() ?? "";
  const ref = useRef<HTMLElement>(null);
  // Bleed pages open on a dark opener, so the first paint is already transparent.
  const [surface, setSurface] = useState<Surface>(start ?? (base === "dark" ? "dark" : "light"));
  const [hidden, setHidden] = useState(false);
  // The menu belongs to the page it was opened on, so it closes on navigation without an effect.
  const [openAt, setOpenAt] = useState<string | null>(null);
  const open = openAt === path;
  // The primary action: Try demo for visitors, New count for a signed-in user.
  const me = useMe(auth);
  const cta = auth && me.data?.signedIn ? { href: "/new", label: "New count" } : { href: TRY_DEMO, label: "Try demo" };

  useEffect(() => {
    let lastY = window.scrollY;
    let raf = 0;
    const read = () => {
      raf = 0;
      const el = ref.current;
      if (!el) return;
      const y = window.scrollY;
      // What the frosted bar actually sits on: the section behind its middle (the header itself is skipped).
      const probe = el.offsetHeight / 2;
      const under = document.elementsFromPoint(window.innerWidth / 2, probe).find((n) => !el.contains(n));
      const opener = under?.closest<HTMLElement>("[data-nav-opener]");
      const theme = under?.closest<HTMLElement>("[data-nav-theme]")?.dataset.navTheme;
      // An opener only keeps the bar clear while none of its text is scrolling under the links.
      const clear = !!opener && !textUnderBar(el.offsetHeight);
      const next: Surface = clear ? "clear" : theme === "dark" ? "dark" : theme === "light" ? "light" : base;
      setSurface(next);
      const dy = y - lastY;
      if (Math.abs(dy) > 4) {
        setHidden(!clear && dy > 0 && y > 160);
        lastY = y;
      }
    };
    const onScroll = () => {
      if (!raf) raf = requestAnimationFrame(read);
    };
    read();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", onScroll);
    };
  }, [base, path]);

  const dark = surface !== "light";
  const active = (href: string, match: readonly string[]) =>
    href === "/" ? path === "/" : match.some((m) => path === m || path.startsWith(`${m}/`));

  return (
    <header
      ref={ref}
      data-surface={surface}
      data-hidden={hidden && !open ? "true" : "false"}
      className={cn("site-nav", dark ? "theme-film" : "")}
    >
      <div className="site-nav-bar">
        <div className="site-nav-left">
          <Link href="/" aria-label="CountOnce home" className="site-wordmark">
            <BrandMark className="site-wordmark-mark" />
            CountOnce
          </Link>
          <nav aria-label="Main" className="site-nav-links">
            {NAV.map((l) => (
              <Link key={l.href} href={l.href} aria-current={active(l.href, l.match) ? "page" : undefined} className="site-nav-link">
                {l.label}
              </Link>
            ))}
          </nav>
        </div>
        <div className="site-nav-right">
          {auth && (
            <div className="site-nav-auth">
              <AuthNav />
            </div>
          )}
          {repoPublic() && (
            <a href={REPO_URL} className="site-nav-link max-lg:hidden">
              GitHub
            </a>
          )}
          <a href={LINKEDIN_URL} target="_blank" rel="noopener noreferrer" className="site-nav-link max-lg:hidden">
            LinkedIn
          </a>
          <Link href={cta.href} className="site-nav-link site-nav-cta max-lg:hidden">
            {cta.label}
          </Link>
          <button
            type="button"
            className="site-nav-link lg:hidden"
            aria-expanded={open}
            aria-controls="site-menu"
            onClick={() => setOpenAt(open ? null : path)}
          >
            {open ? "Close" : "Menu"}
          </button>
        </div>
      </div>
      {open && (
        <nav id="site-menu" aria-label="Menu" className="site-menu lg:hidden">
          {NAV.map((l) => (
            <Link key={l.href} href={l.href} aria-current={active(l.href, l.match) ? "page" : undefined}>
              {l.label}
            </Link>
          ))}
          {repoPublic() && <a href={REPO_URL}>GitHub</a>}
          <a href={LINKEDIN_URL} target="_blank" rel="noopener noreferrer">
            LinkedIn
          </a>
          <Link href={cta.href} className="site-nav-cta">
            {cta.label}
          </Link>
        </nav>
      )}
    </header>
  );
}
