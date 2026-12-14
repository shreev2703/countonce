import Link from "next/link";
import type { ReactNode } from "react";

import { cn } from "@/lib/utils";

import { AuthNav } from "./auth-nav";
import { NavLink } from "./nav-link";

const GITHUB = "https://github.com/shreev2703/countonce";

/** The mark: one object, circled once in china marker. The loop overshoots its start, as a hand-drawn loop does. */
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

function GitHubIcon({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 16 16" aria-hidden className={className} fill="currentColor">
      <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z" />
    </svg>
  );
}

/** `auth={false}` keeps a page free of session requests (the demo works with no server APIs). */
export function SiteHeader({ auth = true }: { auth?: boolean }) {
  return (
    <header className="theme-film fixed inset-x-0 top-0 z-40 border-b border-border bg-ground">
      <div className="mx-auto flex h-14 max-w-[76rem] items-center gap-3 px-4 sm:h-16 sm:gap-6 sm:px-6">
        <Link href="/" aria-label="CountOnce home" className="flex shrink-0 items-center gap-2 text-[1.0625rem] font-bold tracking-[-0.02em] text-ink [font-stretch:125%]">
          <Mark className="h-6 w-6 sm:h-7 sm:w-7" />
          <span className="hidden sm:inline">CountOnce</span>
        </Link>
        <nav
          aria-label="Main"
          className="-mx-1 flex min-w-0 flex-1 items-center gap-3 overflow-x-auto px-1 text-[0.8125rem] font-medium [scrollbar-width:none] sm:ml-4 sm:gap-6 sm:text-sm"
        >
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
        <div className="flex shrink-0 items-center gap-2">
          <a href={GITHUB} aria-label="GitHub" className="btn btn-secondary btn-sm !px-2.5 sm:!px-3.5">
            <GitHubIcon className="h-4 w-4" />
            <span className="hidden md:inline">GitHub</span>
          </a>
          <Link href="/demo/fruitnerf-tree-01" className="btn btn-primary btn-sm hidden lg:inline-flex">
            Open the workbench
          </Link>
        </div>
      </div>
    </header>
  );
}

export function SiteFooter() {
  return (
    <footer className="theme-film mt-32 border-t border-border bg-ground">
      <div className="mx-auto grid max-w-[76rem] gap-10 px-5 py-14 text-sm text-muted-foreground sm:px-6 md:grid-cols-[1fr_auto]">
        <div className="max-w-md">
          <p className="flex items-center gap-2 text-lg font-bold tracking-[-0.02em] text-foreground [font-stretch:125%]">
            <Mark className="h-5 w-5" />
            CountOnce
          </p>
          <p className="mt-3 leading-relaxed">
            An open research project. Demo scenes are precomputed runs of the real pipeline, and every number on this
            site comes from a real run. The opening film on the home page is an atmospheric intro.
          </p>
        </div>
        <nav aria-label="Footer" className="grid grid-cols-2 gap-x-12 gap-y-2.5 sm:grid-cols-4">
          {[
            ["/demo", "Demo"],
            ["/research", "Research"],
            ["/benchmark", "Benchmark"],
            ["/developers", "Developers"],
            ["/status", "Status"],
            ["/about", "About"],
            ["/privacy", "Privacy"],
            [GITHUB, "GitHub"],
          ].map(([href, label]) => (
            <Link key={href} href={href!} className="transition-colors hover:text-foreground">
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
  bleed = false,
  film = false,
}: {
  children: ReactNode;
  /** Put the whole page on film (the 3D workbench): dark ground, film tokens. */
  film?: boolean;
  /** @deprecated Use a `theme-film` wrapper for dark pages; kept so existing callers compile. */
  obsidian?: boolean;
  auth?: boolean;
  /** Let the first section run under the fixed header (the home film). */
  bleed?: boolean;
}) {
  return (
    <div className={cn(film && "theme-film bg-ground")}>
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:left-2 focus:top-2 focus:z-50 focus:rounded-md focus:bg-card focus:px-3 focus:py-2"
      >
        Skip to content
      </a>
      <SiteHeader auth={auth} />
      <main id="main" className={cn(!bleed && "pt-14 sm:pt-16")}>
        {children}
      </main>
      <SiteFooter />
    </div>
  );
}
