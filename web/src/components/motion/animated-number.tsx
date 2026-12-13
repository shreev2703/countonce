"use client";

import { useEffect, useRef } from "react";

const MS = 420;

/** Tabular digits that roll to a new value. Writes the DOM directly; jumps under reduced motion. */
export function AnimatedNumber({ value, className, testId }: { value: number; className?: string; testId?: string }) {
  const ref = useRef<HTMLSpanElement>(null);
  const shown = useRef(value);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const from = shown.current;
    const paint = (n: number) => {
      shown.current = n;
      el.textContent = String(Math.round(n));
    };
    if (from === value || window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) return paint(value);
    let raf = 0;
    const t0 = performance.now();
    const step = (now: number) => {
      const t = Math.min(1, Math.max(0, (now - t0) / MS));
      paint(from + (value - from) * (1 - (1 - t) ** 3));
      if (t < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [value]);
  return (
    <span ref={ref} data-testid={testId} className={`tabular-nums ${className ?? ""}`}>
      {/* The first value only; later values are painted by the effect. */}
      <Initial value={value} />
    </span>
  );
}

function Initial({ value }: { value: number }) {
  const first = useRef(value);
  // eslint-disable-next-line react-hooks/refs -- frozen on purpose so React never overwrites the tween
  return <>{first.current}</>;
}
