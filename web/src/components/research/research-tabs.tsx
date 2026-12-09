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
      <nav aria-label="Research sections" className="inline-flex gap-1 rounded-full bg-muted p-1 text-sm">
        {TABS.map(([href, label]) => (
          <Link
            key={href}
            href={href}
            aria-current={href === current ? "page" : undefined}
            className={
              href === current
                ? "rounded-full bg-white px-4 py-1.5 font-medium shadow-sm"
                : "rounded-full px-4 py-1.5 font-medium text-muted-foreground hover:text-foreground"
            }
          >
            {label}
          </Link>
        ))}
      </nav>
      <h1 className="mt-8 font-display text-4xl font-semibold sm:text-5xl">{title}</h1>
      <p className="mt-4 max-w-2xl text-lg text-muted-foreground">{intro}</p>
    </header>
  );
}
