"use client";

import { useEffect, useState } from "react";

/** Sticky in-page navigation; marks the section currently under the bar. */
export function JumpBar({ items }: { items: readonly (readonly [id: string, label: string])[] }) {
  const [current, setCurrent] = useState<string | null>(null);
  useEffect(() => {
    const els = items.map(([id]) => document.getElementById(id)).filter((e): e is HTMLElement => e !== null);
    const io = new IntersectionObserver(
      (entries) => {
        const seen = entries.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top)[0];
        if (seen) setCurrent(seen.target.id);
      },
      { rootMargin: "-20% 0px -70% 0px" },
    );
    els.forEach((e) => io.observe(e));
    return () => io.disconnect();
  }, [items]);
  return (
    <nav aria-label="On this page" className="jumpbar" data-testid="jump-bar">
      <ol className="mx-auto flex max-w-[80rem] gap-6 overflow-x-auto px-5 sm:gap-9 sm:px-8">
        {items.map(([id, label], i) => (
          <li key={id} className="shrink-0">
            <a href={`#${id}`} aria-current={current === id ? "location" : undefined} className="jumpbar-link">
              <span aria-hidden className="jumpbar-num">{String(i + 1).padStart(2, "0")}</span>
              {label}
            </a>
          </li>
        ))}
      </ol>
    </nav>
  );
}
