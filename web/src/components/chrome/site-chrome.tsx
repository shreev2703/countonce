import Link from "next/link";
import type { ReactNode } from "react";

import { cn } from "@/lib/utils";

import { GITHUB, SiteHeader } from "./site-header";

export { SiteHeader };

/** The mark: one object, circled once. Kept for the icon and older callers. */
export function Mark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 28 28" aria-hidden className={className}>
      <circle cx="14" cy="14.5" r="4.6" fill="currentColor" />
      <path
        d="M20.6 6.2C17.4 3.6 9.9 3.9 6.3 8.4 2.9 12.6 4.4 19.9 9.6 22.6c5.4 2.8 12.6.6 14.4-4.9 1.5-4.6-.5-9.6-5.1-11.8"
        fill="none"
        stroke="var(--marker)"
        strokeWidth="2.3"
        strokeLinecap="round"
      />
    </svg>
  );
}

const FOOTER_LINKS: [string, string][] = [
  ["/how-it-works", "How it works"],
  ["/research", "Research"],
  ["/developers", "Developers"],
  ["/demo", "Demo gallery"],
  ["/status", "Status"],
  ["/about", "About"],
  ["/privacy", "Privacy"],
  [GITHUB, "GitHub"],
];

/** Light stone footer: one utility row with the film disclaimer, over a full-width embossed wordmark. */
export function SiteFooter() {
  return (
    <footer className="site-footer" data-nav-theme="light">
      <div className="mx-auto grid max-w-[80rem] gap-8 px-5 pt-14 sm:px-8 md:grid-cols-[minmax(0,1fr)_auto] md:items-start">
        <p className="max-w-[34rem] text-[0.8125rem] leading-relaxed text-ink-2" data-testid="film-disclaimer">
          An open research project. The opening film on the home page is an atmospheric intro and its reticles are decoration;
          every 3D scene, count and benchmark on this site is real pipeline output from committed runs.
        </p>
        <nav aria-label="Footer" className="flex flex-wrap gap-x-6 gap-y-2.5">
          {FOOTER_LINKS.map(([href, label]) => (
            <Link key={href} href={href} className="site-footer-link">
              {label}
            </Link>
          ))}
        </nav>
      </div>
      <p aria-hidden className="site-footer-mark">
        CountOnce
      </p>
    </footer>
  );
}

/**
 * Dark atmospheric page opener: one large regular-weight title and one sentence, with the header
 * floating transparent over it, then a soft hand-off into the light page.
 */
export function DarkIntro({ eyebrow, title, children, className }: { eyebrow?: string; title: string; children?: ReactNode; className?: string }) {
  return (
    <header data-nav-opener data-nav-theme="dark" className={cn("dark-intro theme-film", className)}>
      <div className="mx-auto max-w-[80rem] px-5 pb-20 pt-36 sm:px-8 sm:pb-24 sm:pt-44">
        {eyebrow && <p className="dark-intro-eyebrow">{eyebrow}</p>}
        <h1 className="dark-intro-title">{title}</h1>
        {children && <p className="dark-intro-lede">{children}</p>}
      </div>
    </header>
  );
}

export function PageShell({
  children,
  auth = true,
  bleed = false,
  film = false,
}: {
  children: ReactNode;
  /** Put the whole page on film (the 3D workbench): dark ground, film tokens. */
  film?: boolean;
  /** @deprecated Use a `theme-film` wrapper for dark pages; kept so existing callers compile. */
  obsidian?: boolean;
  auth?: boolean;
  /** Let the first section run under the floating header (the home film, a dark intro). */
  bleed?: boolean;
}) {
  return (
    <div className={cn(film && "theme-film bg-ground")} data-nav-theme={film ? "dark" : "light"}>
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:left-2 focus:top-2 focus:z-50 focus:rounded-md focus:bg-card focus:px-3 focus:py-2"
      >
        Skip to content
      </a>
      <SiteHeader auth={auth} base={film ? "dark" : "light"} start={bleed ? "clear" : undefined} />
      <main id="main" className={cn(!bleed && "pt-[3.25rem]")}>
        {children}
      </main>
      <SiteFooter />
    </div>
  );
}
