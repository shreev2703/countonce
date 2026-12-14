"use client";

/**
 * The floating three-zone header: page links left, wordmark centre, GitHub and Try demo right.
 *
 * It reads the section under it. Over a dark opener (the home film, a page's dark intro: any
 * `[data-nav-opener]`) it is fully transparent with no border; anywhere else a thin frosted surface
 * fades in, dark or light to match the nearest `[data-nav-theme]`. Past the opener it hides on
 * scroll down and glides back on scroll up. One passive scroll listener, work batched into a frame.
 */
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useRef, useState } from "react";

import { cn } from "@/lib/utils";

import { AuthNav } from "./auth-nav";

export const GITHUB = "https://github.com/shreev2703/countonce";
export const TRY_DEMO = "/demo/fruitnerf-tree-01";

export const NAV = [
  { href: "/how-it-works", label: "How it works", match: ["/how-it-works"] },
  { href: "/research", label: "Research", match: ["/research"] },
  { href: "/developers", label: "Developers", match: ["/developers"] },
] as const;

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
      const next: Surface = opener ? "clear" : theme === "dark" ? "dark" : theme === "light" ? "light" : base;
      setSurface(next);
      const dy = y - lastY;
      if (Math.abs(dy) > 4) {
        setHidden(!opener && dy > 0 && y > 160);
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
  const active = (match: readonly string[]) => match.some((m) => path === m || path.startsWith(`${m}/`));

  return (
    <header
      ref={ref}
      data-surface={surface}
      data-hidden={hidden && !open ? "true" : "false"}
      className={cn("site-nav", dark ? "theme-film" : "")}
    >
      <div className="site-nav-bar">
        <nav aria-label="Main" className="site-nav-links">
          {NAV.map((l) => (
            <Link key={l.href} href={l.href} aria-current={active(l.match) ? "page" : undefined} className="site-nav-link">
              {l.label}
            </Link>
          ))}
        </nav>
        <Link href="/" aria-label="CountOnce home" className="site-wordmark">
          <span aria-hidden className="site-wordmark-dot" />
          CountOnce
        </Link>
        <div className="site-nav-right">
          {auth && (
            <div className="site-nav-auth">
              <AuthNav />
            </div>
          )}
          <a href={GITHUB} className="site-nav-link max-md:hidden">
            GitHub
          </a>
          <Link href={TRY_DEMO} className="site-nav-link site-nav-cta max-md:hidden">
            Try demo
          </Link>
          <button
            type="button"
            className="site-nav-link md:hidden"
            aria-expanded={open}
            aria-controls="site-menu"
            onClick={() => setOpenAt(open ? null : path)}
          >
            {open ? "Close" : "Menu"}
          </button>
        </div>
      </div>
      {open && (
        <nav id="site-menu" aria-label="Menu" className="site-menu md:hidden">
          {NAV.map((l) => (
            <Link key={l.href} href={l.href} aria-current={active(l.match) ? "page" : undefined}>
              {l.label}
            </Link>
          ))}
          <a href={GITHUB}>GitHub</a>
          <Link href={TRY_DEMO} className="site-nav-cta">
            Try demo
          </Link>
        </nav>
      )}
    </header>
  );
}
