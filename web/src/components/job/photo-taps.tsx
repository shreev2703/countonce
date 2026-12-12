"use client";

import type { Detection, CameraPose } from "@/lib/result-view/model";
import { objectLabel } from "@/lib/result-view/model";

/** Id the API expects for a "missed one" tap: `<photo>:u<x>,<y>`, pixels in that photo (matches `added_id` in countonce/corrections.py). */
export function tapId(view: number, u: number, v: number): string {
  return `${view}:u${Number(u.toFixed(1))},${Number(v.toFixed(1))}`;
}

/** Pixel position of a tap id made by `tapId`, or null. */
export function parseTap(id: string): { view: number; u: number; v: number } | null {
  const m = /^(\d+):u(-?[\d.]+),(-?[\d.]+)$/.exec(id);
  return m ? { view: Number(m[1]), u: Number(m[2]), v: Number(m[3]) } : null;
}

const BOX = 18;

/**
 * One photo as a tap surface. Tap an existing box = "not one" (that object is not real); tap empty
 * space = "missed one" (there is an object here the count missed). Blue boxes are taps already
 * saved. The photo's pixels are not served to this page, so the surface shows only the boxes.
 */
export function PhotoTaps({
  cam,
  detections,
  objectOf,
  added,
  busy,
  onNotOne,
  onMissedOne,
}: {
  cam: CameraPose;
  detections: Detection[];
  /** Object number for a detection id (null for discarded). */
  objectOf: (detId: string) => number | null;
  added: { u: number; v: number }[];
  busy: boolean;
  onNotOne: (objectId: number) => void;
  onMissedOne: (u: number, v: number) => void;
}) {
  return (
    <figure className="m-0">
      <figcaption className="mb-1 text-xs text-muted-foreground">Photo {cam.view + 1}</figcaption>
      <svg
        viewBox={`0 0 ${cam.width} ${cam.height}`}
        role="group"
        aria-label={`Photo ${cam.view + 1}: tap an object that is not one, or tap empty space where the count missed one`}
        data-testid={`tap-photo-${cam.view}`}
        className="w-full max-w-sm touch-manipulation rounded-md border border-border bg-muted/40"
        style={{ aspectRatio: `${cam.width} / ${cam.height}` }}
        onClick={(e) => {
          if (busy) return;
          const r = e.currentTarget.getBoundingClientRect();
          onMissedOne(((e.clientX - r.left) / r.width) * cam.width, ((e.clientY - r.top) / r.height) * cam.height);
        }}
      >
        {detections
          .filter((d) => d.uv && d.status !== "rejected")
          .map((d) => {
            const [u, v] = d.uv as [number, number];
            const obj = objectOf(d.id);
            return (
              <g
                key={d.id}
                role="button"
                tabIndex={0}
                aria-label={`Not one: object ${objectLabel(obj ?? 0)} in photo ${cam.view + 1}`}
                data-testid={`tap-box-${d.id}`}
                className="cursor-pointer outline-none focus-visible:[&>rect]:stroke-[3]"
                onClick={(e) => {
                  e.stopPropagation();
                  if (!busy && obj !== null) onNotOne(obj);
                }}
                onKeyDown={(e) => {
                  if ((e.key === "Enter" || e.key === " ") && !busy && obj !== null) {
                    e.preventDefault();
                    onNotOne(obj);
                  }
                }}
              >
                <rect x={u - BOX / 2} y={v - BOX / 2} width={BOX} height={BOX} fill="transparent" stroke="var(--status-new)" strokeWidth={1.5} />
              </g>
            );
          })}
        {added.map((a, i) => (
          <rect key={i} data-testid="tap-added" x={a.u - BOX / 2} y={a.v - BOX / 2} width={BOX} height={BOX} fill="none" stroke="#2563eb" strokeWidth={2} strokeDasharray="4 2" pointerEvents="none" />
        ))}
      </svg>
    </figure>
  );
}
