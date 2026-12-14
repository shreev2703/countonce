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
      <nav aria-label="Research sections" className="flex gap-7 border-b border-border text-[0.9375rem]">
        {TABS.map(([href, label]) => (
          <Link
            key={href}
            href={href}
            aria-current={href === current ? "page" : undefined}
            className={
              href === current
                ? "nav-link font-semibold text-ink"
                : "nav-link font-semibold"
            }
          >
            {label}
          </Link>
        ))}
      </nav>
      <h1 className="display-xl mt-10 max-w-4xl">{title}</h1>
      <p className="lede mt-5">{intro}</p>
    </header>
  );
}
