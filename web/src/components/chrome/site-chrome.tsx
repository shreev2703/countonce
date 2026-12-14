import Link from "next/link";
import type { ReactNode } from "react";

import { LINKEDIN_URL, REPO_URL, repoPublic } from "@/lib/site";
import { cn } from "@/lib/utils";

import { FooterWordmark } from "./footer-wordmark";
import { SiteHeader } from "./site-header";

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

/** Site sections, then the utility links (who made it, help, privacy, elsewhere). */
const FOOTER_SITE: [string, string][] = [
  ["/how-it-works", "How it works"],
  ["/research", "Research"],
  ["/developers", "For Developers"],
  ["/demo", "Demo gallery"],
  ["/status", "Status"],
];
const FOOTER_UTILITY: [string, string][] = [
  ["/about", "About & Works Cited"],
  ["/about#support", "Support"],
  ["/privacy", "Privacy"],
];

/**
 * Light brushed-stone footer: a utility row with the film caption, over a full-width wordmark
 * debossed into the surface that catches a cursor-tracked light (see FooterWordmark).
 */
export function SiteFooter() {
  return (
    <footer className="site-footer" data-nav-theme="light">
      <div className="mx-auto grid max-w-[80rem] gap-8 px-5 pt-14 sm:px-8 md:grid-cols-[minmax(0,1fr)_auto] md:items-start">
        <p className="max-w-[36rem] text-[0.8125rem] leading-relaxed text-ink-2" data-testid="film-disclaimer">
          An open research project. The opening film on the home page is an AI-rendered studio illustration of the
          multi-view idea, not pipeline output, and its reticles are drawn on. The real run on FruitNeRF tree 1 starts right
          below it; every 3D scene, count and benchmark on this site is real pipeline output from committed runs.
        </p>
        <nav aria-label="Footer" className="grid gap-3">
          <ul className="flex flex-wrap gap-x-6 gap-y-2.5">
            {FOOTER_SITE.map(([href, label]) => (
              <li key={href}>
                <Link href={href} className="site-footer-link">
                  {label}
                </Link>
              </li>
            ))}
          </ul>
          <ul className="flex flex-wrap gap-x-6 gap-y-2.5" data-testid="footer-utility">
            {FOOTER_UTILITY.map(([href, label]) => (
              <li key={href}>
                <Link href={href} className="site-footer-link">
                  {label}
                </Link>
              </li>
            ))}
            {repoPublic() && (
              <li>
                <a href={REPO_URL} className="site-footer-link">
                  GitHub
                </a>
              </li>
            )}
            <li>
              <a href={LINKEDIN_URL} target="_blank" rel="noopener noreferrer" className="site-footer-link">
                LinkedIn
              </a>
            </li>
          </ul>
        </nav>
      </div>
      <FooterWordmark />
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
      <div className="mx-auto max-w-[80rem] px-5 pb-14 pt-32 sm:px-8 sm:pb-16 sm:pt-40">
        {eyebrow && (
          <p data-nav-text className="dark-intro-eyebrow">
            {eyebrow}
          </p>
        )}
        <h1 data-nav-text className="dark-intro-title">
          {title}
        </h1>
        {children && (
          <p data-nav-text className="dark-intro-lede">
            {children}
          </p>
        )}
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
