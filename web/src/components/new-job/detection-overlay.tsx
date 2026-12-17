"use client";

import { useEffect, useMemo, useState } from "react";

import { MERGED_COLOR, REJECTED_COLOR } from "@/lib/result-view/palette";
import { cn } from "@/lib/utils";
import { boxesForPhoto, excludedReason, isUserExcluded, type FrameBox, type FrameBoxes } from "@/lib/worker/frame-boxes";

/** Boxes your "Do not count" list removed: dimmed, so the eye goes to what was counted. */
const EXCLUDED_COLOR = "rgb(255 255 255 / 0.75)";

function BoxMark({ b, exclusions }: { b: FrameBox; exclusions: string[] }) {
  const [x0, y0, x1, y1] = b.box;
  const yours = !b.kept && isUserExcluded(b);
  const label = b.kept && b.object != null ? `Object ${b.object + 1}` : `Left out: ${excludedReason(b, exclusions)}`;
  return (
    <div
      data-testid="overlay-box"
      data-kept={b.kept}
      data-excluded={yours || undefined}
      title={b.score != null ? `${label} (detector score ${b.score.toFixed(2)})` : label}
      className={cn("pointer-events-none absolute rounded-[2px] border-2", b.kept ? "border-solid" : yours ? "border-dotted" : "border-dashed")}
      style={{
        left: `${x0 * 100}%`,
        top: `${y0 * 100}%`,
        width: `${(x1 - x0) * 100}%`,
        height: `${(y1 - y0) * 100}%`,
        borderColor: b.kept ? MERGED_COLOR : yours ? EXCLUDED_COLOR : REJECTED_COLOR,
        background: yours ? "rgb(0 0 0 / 0.4)" : undefined,
        boxShadow: "0 0 0 1px rgb(0 0 0 / 0.55)",
      }}
    >
      {b.kept && b.object != null && (
        <span
          // Above the box, or just inside it when the box touches the top of the photo.
          className={cn("absolute left-0 top-0 rounded-sm px-1 text-[10px] font-semibold leading-4 tabular-nums text-black", y0 > 0.06 && "-translate-y-full")}
          style={{ background: MERGED_COLOR }}
          aria-hidden="true"
        >
          {b.object + 1}
        </span>
      )}
    </div>
  );
}

/**
 * The photos just counted, with the worker's per-photo detections drawn on top. Boxes are fractions
 * of each photo and positioned in percent inside a wrapper that is exactly the rendered image, so
 * they line up at any width.
 */
export function DetectionOverlay({ photos, frameBoxes, exclusions = [] }: { photos: File[]; frameBoxes: FrameBoxes; exclusions?: string[] }) {
  const [show, setShow] = useState(true);
  const [index, setIndex] = useState(0);
  const urls = useMemo(() => photos.map((p) => URL.createObjectURL(p)), [photos]);
  useEffect(() => () => urls.forEach((u) => URL.revokeObjectURL(u)), [urls]);

  const used = useMemo(() => new Set(frameBoxes.photos_used), [frameBoxes]);
  // An overlay without `photos_used` says nothing about dropped photos: treat every photo as used.
  const isUsed = (i: number) => used.size === 0 || used.has(i);
  const perPhoto = useMemo(() => photos.map((_, i) => boxesForPhoto(frameBoxes, i)), [photos, frameBoxes]);
  if (photos.length === 0) return null;

  const current = Math.min(index, photos.length - 1);
  const boxes = perPhoto[current] ?? [];
  const kept = boxes.filter((b) => b.kept).length;
  const yours = boxes.filter((b) => !b.kept && isUserExcluded(b)).length;
  const refused = boxes.length - kept - yours;
  const parts = [`${kept} counted detection${kept === 1 ? "" : "s"}`];
  if (yours) parts.push(`${yours} excluded by your list`);
  if (refused) parts.push(`${refused} left out`);
  const summary = !isUsed(current) ? "Not used for the count (too blurry, or a near-duplicate of another photo)." : `${parts.join(", ")}.`;
  const anyYours = frameBoxes.boxes.some((b) => !b.kept && isUserExcluded(b));

  return (
    <section aria-labelledby="overlay-heading" className="flex flex-col gap-3 rounded-md border border-border p-3" data-testid="detection-overlay">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 id="overlay-heading" className="text-sm font-semibold">
          What was detected
        </h3>
        <label className="inline-flex cursor-pointer items-center gap-2 text-sm">
          <input type="checkbox" checked={show} onChange={(e) => setShow(e.target.checked)} className="h-4 w-4 accent-current" data-testid="overlay-toggle" />
          Show boxes
        </label>
      </div>

      <div className="relative w-full max-w-md self-start overflow-hidden rounded-md border border-border">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={urls[current]} alt={`Photo ${current + 1} of ${photos.length}`} className="block h-auto w-full" draggable={false} />
        {show && boxes.map((b) => <BoxMark key={b.id} b={b} exclusions={exclusions} />)}
      </div>

      <p className="text-sm text-muted-foreground" aria-live="polite" data-testid="overlay-summary">
        Photo {current + 1} of {photos.length}: {summary}
      </p>

      {photos.length > 1 && (
        <div className="flex gap-2 overflow-x-auto pb-1" role="group" aria-label="Choose a photo">
          {urls.map((u, i) => {
            const n = perPhoto[i]?.filter((b) => b.kept).length ?? 0;
            return (
              <button
                key={u}
                type="button"
                onClick={() => setIndex(i)}
                aria-pressed={i === current}
                aria-label={`Photo ${i + 1}: ${isUsed(i) ? `${n} counted` : "not used"}`}
                className={cn(
                  "relative h-14 w-14 shrink-0 overflow-hidden rounded-md border-2",
                  i === current ? "border-foreground" : "border-transparent opacity-80 hover:opacity-100",
                )}
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={u} alt="" className={cn("h-full w-full object-cover", !isUsed(i) && "grayscale")} draggable={false} />
                <span className="absolute bottom-0 right-0 rounded-tl-sm bg-background/90 px-1 text-[10px] font-semibold tabular-nums">{isUsed(i) ? n : "–"}</span>
              </button>
            );
          })}
        </div>
      )}

      <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground" aria-label="Legend">
        <li className="inline-flex items-center gap-1.5">
          <span className="inline-block h-3 w-4 rounded-[2px] border-2 border-solid" style={{ borderColor: MERGED_COLOR }} aria-hidden="true" />
          Counted (number = which object; the same object keeps its number across photos)
        </li>
        <li className="inline-flex items-center gap-1.5">
          <span className="inline-block h-3 w-4 rounded-[2px] border-2 border-dashed" style={{ borderColor: REJECTED_COLOR }} aria-hidden="true" />
          Detected but left out
        </li>
        {anyYours && (
          <li className="inline-flex items-center gap-1.5">
            <span className="inline-block h-3 w-4 rounded-[2px] border-2 border-dotted bg-black/40" style={{ borderColor: "rgb(120 120 120)" }} aria-hidden="true" />
            Excluded by your list{exclusions.length ? ` (${exclusions.join(", ")})` : ""}
          </li>
        )}
      </ul>
      {frameBoxes.truncated && <p className="text-xs text-muted-foreground">Some boxes are not shown: this run had too many to send.</p>}
    </section>
  );
}
