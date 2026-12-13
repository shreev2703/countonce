"use client";

import { useState } from "react";

import {
  GHOST_COLOR,
  INLIER_COLOR,
  LOW_CONFIDENCE_COLOR,
  MERGED_COLOR,
  OUTLIER_COLOR,
  REJECTED_COLOR,
  SEEN_ONCE_COLOR,
  SIGHTING_COLOR,
} from "@/lib/result-view/palette";

/**
 * Small corner key for the 3D view: what each dot, plane and line means. `compact` (phones) folds it
 * behind a "Key" toggle so it never covers the stage.
 */
export function Legend({ hasOutliers, rays = false, ghost = false, compact = false }: { hasOutliers: boolean; rays?: boolean; ghost?: boolean; compact?: boolean }) {
  const [open, setOpen] = useState(false);
  const item = "flex items-center gap-2";
  const dot = "inline-block h-2 w-2 shrink-0 rounded-full";
  if (compact && !open)
    return (
      <button
        type="button"
        data-testid="legend-toggle"
        aria-expanded={false}
        onClick={() => setOpen(true)}
        className="glass glass-btn absolute bottom-16 left-3 z-10 rounded-full !px-3 text-xs"
      >
        Key
      </button>
    );
  return (
    <div
      role="group"
      aria-label="Legend"
      data-testid="viewer-legend"
      onClick={compact ? () => setOpen(false) : undefined}
      className={`glass absolute bottom-16 left-3 z-10 flex flex-col gap-1.5 rounded-xl px-3 py-2.5 text-[0.6875rem] text-ink/85 ${compact ? "cursor-pointer" : "pointer-events-none"}`}
    >
      <span className={item}>
        <span aria-hidden className={dot} style={{ background: SIGHTING_COLOR }} />
        Detection in one photo
      </span>
      <span className={item}>
        <span aria-hidden className={dot} style={{ background: MERGED_COLOR, boxShadow: `0 0 6px ${MERGED_COLOR}` }} />
        Merged across photos
      </span>
      <span className={item}>
        <span aria-hidden className={dot} style={{ background: SEEN_ONCE_COLOR }} />
        Seen once
      </span>
      <span className={item}>
        <span aria-hidden className={dot} style={{ background: LOW_CONFIDENCE_COLOR }} />
        Low confidence
      </span>
      <span className={item}>
        <span aria-hidden className={dot} style={{ background: REJECTED_COLOR, opacity: 0.6 }} />
        Discarded
      </span>
      <span className={item}>
        <span aria-hidden className="inline-block h-2 w-2.5 shrink-0 rounded-[2px] border border-[#8eaeff]/70 bg-[#8eaeff]/20" />
        Photo, where it was taken
      </span>
      {rays && (
        <>
          <span className={item}>
            <span aria-hidden className="inline-block h-0.5 w-2.5 shrink-0" style={{ background: INLIER_COLOR }} />
            Kept sightline (px error)
          </span>
          <span className={item}>
            <span aria-hidden className="inline-block w-2.5 shrink-0 border-t-2 border-dashed" style={{ borderColor: REJECTED_COLOR }} />
            Refused candidate
          </span>
        </>
      )}
      {ghost && (
        <span className={item}>
          <span aria-hidden className="inline-block w-2.5 shrink-0 border-t-2 border-dashed" style={{ borderColor: GHOST_COLOR }} />
          Suggested next photo
        </span>
      )}
      {hasOutliers && (
        <span className={item}>
          <span aria-hidden className={dot} style={{ background: OUTLIER_COLOR }} />
          Wrong place (depth error)
        </span>
      )}
    </div>
  );
}
