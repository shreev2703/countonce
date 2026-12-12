"use client";

import { useEffect, useState } from "react";

/** Counts up from 0 to `value` once when first shown; later changes (corrections) show directly. Reduced motion: no roll. */
export function CountRoll({ value, durationMs = 700, ...rest }: { value: number; durationMs?: number } & React.HTMLAttributes<HTMLParagraphElement> & { "data-testid"?: string }) {
  const [p, setP] = useState(1); // roll progress; 1 = finished
  useEffect(() => {
    if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) return;
    let raf = 0;
    let t0 = 0;
    const tick = (now: number) => {
      if (!t0) t0 = now;
      const q = Math.min(1, (now - t0) / durationMs);
      setP(q);
      if (q < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
    // Rolls once per mount: `value` is read at render time, not a dependency.
  }, [durationMs]);
  const shown = p >= 1 ? value : Math.round(value * (1 - (1 - p) ** 3));
  return (
    <p {...rest} data-rolling={p < 1}>
      {shown}
    </p>
  );
}
