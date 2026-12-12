import Link from "next/link";
import type { ReactNode } from "react";

import { AuthNav } from "./auth-nav";
import { NavLink } from "./nav-link";

/** The mark: three overlapping sightings resolving into one solid object. */
export function Mark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 28 28" aria-hidden className={className}>
      <circle cx="9" cy="14" r="6.5" fill="none" stroke="currentColor" strokeOpacity="0.28" strokeWidth="1.6" />
      <circle cx="19" cy="14" r="6.5" fill="none" stroke="currentColor" strokeOpacity="0.28" strokeWidth="1.6" />
      <circle cx="14" cy="14" r="6.5" fill="var(--cobalt)" />
    </svg>
  );
}

/** `auth={false}` keeps a page free of session requests (the demo works with no server APIs). */
export function SiteHeader({ auth = true }: { auth?: boolean }) {
  return (
    <header className="sticky top-0 z-40 border-b border-border/70 bg-[color-mix(in_oklab,var(--paper)_78%,transparent)] backdrop-blur-xl">
      <div className="mx-auto flex min-h-16 max-w-6xl flex-wrap items-center gap-x-4 gap-y-1 px-5 py-2">
        <Link href="/" className="flex items-center gap-2 font-display text-[1.2rem] font-semibold">
          <Mark className="h-7 w-7" />
          CountOnce
        </Link>
        {/* One row from sm up; on phones the links take a second row under the brand and the CTA. */}
        <nav aria-label="Main" className="order-last -mx-3 flex w-[calc(100%+1.5rem)] flex-wrap items-center justify-between text-sm sm:order-none sm:mx-0 sm:ml-auto sm:w-auto sm:justify-end sm:gap-1">
          <NavLink href="/demo" match={["/demo"]}>
            Demo
          </NavLink>
          <NavLink href="/research" match={["/research", "/how-it-works"]}>
            Research
          </NavLink>
          <NavLink href="/benchmark" match={["/benchmark"]}>
            Benchmark
          </NavLink>
          <NavLink href="/developers" match={["/developers"]}>
            Developers
          </NavLink>
          {auth && <AuthNav />}
        </nav>
        <a
          href="https://github.com/shreev2703/countonce"
          className="ml-auto inline-flex rounded-full bg-ink px-4 py-1.5 text-sm font-medium text-white transition-colors hover:bg-cobalt sm:ml-0"
        >
          GitHub
        </a>
      </div>
    </header>
  );
}

export function SiteFooter() {
  return (
    <footer className="mt-24 border-t border-border">
      <div className="mx-auto flex max-w-6xl flex-col gap-6 px-5 py-10 text-sm text-muted-foreground sm:flex-row sm:items-start sm:justify-between">
        <div className="max-w-md">
          <p className="flex items-center gap-2 font-display text-base font-semibold text-foreground">
            <Mark className="h-5 w-5" />
            CountOnce
          </p>
          <p className="mt-2">
            An open research project. Demo scenes are precomputed runs of the real pipeline, and every number
            on this site comes from a real run.
          </p>
        </div>
        <nav aria-label="Footer" className="flex flex-wrap gap-x-6 gap-y-2">
          {[
            ["/demo", "Demo"],
            ["/research", "Research"],
            ["/benchmark", "Benchmark"],
            ["/developers", "Developers"],
            ["/status", "Status"],
            ["/about", "About"],
            ["/privacy", "Privacy"],
            ["https://github.com/shreev2703/countonce", "GitHub"],
          ].map(([href, label]) => (
            <Link key={href} href={href!} className="hover:text-foreground">
              {label}
            </Link>
          ))}
        </nav>
      </div>
    </footer>
  );
}

export function PageShell({
  children,
  auth = true,
}: {
  children: ReactNode;
  /** @deprecated The site has one light theme; kept so existing callers compile. */
  obsidian?: boolean;
  auth?: boolean;
}) {
  return (
    <div>
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:rounded-md focus:bg-card focus:px-3 focus:py-2"
      >
        Skip to content
      </a>
      <SiteHeader auth={auth} />
      <main id="main">{children}</main>
      <SiteFooter />
    </div>
  );
}
