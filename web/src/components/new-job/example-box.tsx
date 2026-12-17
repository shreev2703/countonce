"use client";

import { useRef, useState } from "react";

export interface Box {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

/** Corner brackets of the "draw here" cue, shown on the photo until a box exists. */
const CORNERS = [
  "left-0 top-0 border-l-2 border-t-2 rounded-tl-sm",
  "right-0 top-0 border-r-2 border-t-2 rounded-tr-sm",
  "bottom-0 left-0 border-b-2 border-l-2 rounded-bl-sm",
  "bottom-0 right-0 border-b-2 border-r-2 rounded-br-sm",
] as const;

function DragCue() {
  return (
    <div aria-hidden="true" data-testid="example-box-cue" className="pointer-events-none absolute inset-0 flex items-center justify-center bg-black/25">
      <div className="relative flex h-2/5 w-2/5 min-h-16 min-w-24 items-end justify-end rounded-sm border border-dashed border-white/70">
        {CORNERS.map((c) => (
          <span key={c} className={`absolute h-3 w-3 border-white ${c}`} />
        ))}
        {/* A cursor at the far corner, as if mid-drag. */}
        <svg viewBox="0 0 16 16" className="-mb-3 -mr-3 h-5 w-5 drop-shadow" fill="white" stroke="black" strokeWidth="1">
          <path d="M2 1.5v12l3.2-3 2.3 5 2-1-2.3-4.8h4.3z" />
        </svg>
      </div>
      <span className="absolute bottom-2 left-1/2 -translate-x-1/2 whitespace-nowrap rounded-full bg-background/90 px-3 py-1 text-xs font-medium text-foreground shadow-sm">
        Click and drag over one object
      </span>
    </div>
  );
}

/** Draw one box around an example object on the first photo; coordinates are 0-1 fractions. */
export function ExampleBox({
  src,
  value,
  onChange,
  describedBy,
}: {
  src: string;
  value: Box | null;
  onChange: (b: Box | null) => void;
  /** Id of the helper text that explains the drag, for screen readers. */
  describedBy?: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const start = useRef<{ x: number; y: number } | null>(null);
  const [draft, setDraft] = useState<Box | null>(null);

  const pt = (e: React.PointerEvent) => {
    const r = ref.current!.getBoundingClientRect();
    return { x: Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), y: Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)) };
  };
  const norm = (a: { x: number; y: number }, b: { x: number; y: number }): Box => ({
    x0: Math.min(a.x, b.x),
    y0: Math.min(a.y, b.y),
    x1: Math.max(a.x, b.x),
    y1: Math.max(a.y, b.y),
  });
  const shown = draft ?? value;

  return (
    <div className="flex flex-col gap-2">
      <div
        ref={ref}
        data-testid="example-box-canvas"
        aria-describedby={describedBy}
        className="relative w-full max-w-md cursor-crosshair touch-none select-none overflow-hidden rounded-md border border-border"
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          start.current = pt(e);
        }}
        onPointerMove={(e) => {
          if (start.current) setDraft(norm(start.current, pt(e)));
        }}
        onPointerUp={(e) => {
          if (start.current) {
            const b = norm(start.current, pt(e));
            onChange(b.x1 - b.x0 > 0.02 && b.y1 - b.y0 > 0.02 ? b : null);
          }
          start.current = null;
          setDraft(null);
        }}
      >
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={src} alt="First photo; drag to draw a box around one example object" className="block w-full" draggable={false} />
        {!shown && <DragCue />}
        {shown && (
          <div
            data-testid="example-box"
            className="pointer-events-none absolute border-2 border-accent bg-accent/20"
            style={{ left: `${shown.x0 * 100}%`, top: `${shown.y0 * 100}%`, width: `${(shown.x1 - shown.x0) * 100}%`, height: `${(shown.y1 - shown.y0) * 100}%` }}
          />
        )}
      </div>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <p aria-live="polite" className="text-sm text-muted-foreground" data-testid="example-box-status">
          {value ? "Example set. Drag again to redraw it." : "No example yet."}
        </p>
        <button type="button" className="text-sm underline underline-offset-4 disabled:opacity-40" disabled={!value} onClick={() => onChange(null)}>
          Clear box
        </button>
      </div>
    </div>
  );
}
