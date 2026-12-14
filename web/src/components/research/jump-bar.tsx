"use client";

import { useEffect, useRef, useState, type MouseEvent } from "react";

/** The fixed site header's height (`.site-nav-bar`, 3.25rem). */
const SITE_NAV_PX = 52;
/** Room left between the sticky bars and the part heading once a jump lands. */
const GAP_PX = 24;

/** Sticky in-page navigation; marks the section currently under the bar and glides to a part on click. */
export function JumpBar({ items }: { items: readonly (readonly [id: string, label: string])[] }) {
  const [current, setCurrent] = useState<string | null>(null);
  const bar = useRef<HTMLElement>(null);
  /** While a jump glides, the observer would flick through every part it passes; hold the target. */
  const gliding = useRef<string | null>(null);

  useEffect(() => {
    const els = items.map(([id]) => document.getElementById(id)).filter((e): e is HTMLElement => e !== null);
    const io = new IntersectionObserver(
      (entries) => {
        if (gliding.current) return;
        const seen = entries.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top)[0];
        if (seen) setCurrent(seen.target.id);
      },
      { rootMargin: "-20% 0px -70% 0px" },
    );
    els.forEach((e) => io.observe(e));
    const release = () => {
      gliding.current = null;
    };
    window.addEventListener("scrollend", release);
    return () => {
      io.disconnect();
      window.removeEventListener("scrollend", release);
    };
  }, [items]);

  const jump = (e: MouseEvent<HTMLAnchorElement>, id: string) => {
    if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    const part = document.getElementById(id);
    if (!part) return;
    e.preventDefault();
    // Land the part's heading, not the top of its padded section, just under the sticky bars.
    const heading = part.querySelector<HTMLElement>(":scope > header") ?? part;
    const y = heading.getBoundingClientRect().top + window.scrollY;
    // Scrolling down tucks the site header away and the jump bar rises to the top; scrolling up brings it back.
    const down = y > window.scrollY + 1;
    const offset = (bar.current?.offsetHeight ?? 0) + (down ? 0 : SITE_NAV_PX) + GAP_PX;
    const top = Math.max(0, Math.round(y - offset));
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!reduced && Math.abs(top - window.scrollY) > 1) {
      gliding.current = id;
      window.setTimeout(() => {
        if (gliding.current === id) gliding.current = null;
      }, 1500);
    }
    setCurrent(id);
    window.scrollTo({ top, behavior: reduced ? "instant" : "smooth" });
    // Update the address without a second, native jump to the anchor.
    if (window.location.hash !== `#${id}`) window.history.pushState(null, "", `#${id}`);
  };

  return (
    <nav ref={bar} aria-label="On this page" className="jumpbar" data-testid="jump-bar">
      <ol className="mx-auto flex max-w-[80rem] gap-6 overflow-x-auto px-5 sm:gap-9 sm:px-8">
        {items.map(([id, label], i) => (
          <li key={id} className="shrink-0">
            <a href={`#${id}`} onClick={(e) => jump(e, id)} aria-current={current === id ? "location" : undefined} className="jumpbar-link">
              <span aria-hidden className="jumpbar-num">{String(i + 1).padStart(2, "0")}</span>
              {label}
            </a>
          </li>
        ))}
      </ol>
    </nav>
  );
}
