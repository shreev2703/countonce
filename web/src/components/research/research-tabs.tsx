import Link from "next/link";

const TABS = [
  ["/research", "Overview"],
  ["/how-it-works", "Method"],
  ["/benchmark", "Benchmark"],
] as const;

/** Header shared by the research pages: title plus the Overview / Method / Benchmark tabs. */
export function ResearchHeader({ current, title, intro }: { current: (typeof TABS)[number][0]; title: string; intro: string }) {
  return (
    <header>
      <nav aria-label="Research sections" className="inline-flex gap-1 rounded-full border border-border bg-card p-1 text-sm">
        {TABS.map(([href, label]) => (
          <Link
            key={href}
            href={href}
            aria-current={href === current ? "page" : undefined}
            className={
              href === current
                ? "rounded-full bg-surface-2 px-4 py-1.5 font-medium text-ink shadow-[inset_0_0_0_1px_var(--hairline-strong)]"
                : "rounded-full px-4 py-1.5 font-medium text-muted-foreground hover:text-foreground"
            }
          >
            {label}
          </Link>
        ))}
      </nav>
      <h1 className="display-lg mt-10 max-w-4xl">{title}</h1>
      <p className="mt-5 max-w-2xl text-lg leading-relaxed text-muted-foreground">{intro}</p>
    </header>
  );
}
