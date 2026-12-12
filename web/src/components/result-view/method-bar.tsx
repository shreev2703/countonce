import type { Comparison } from "@/lib/schemas/demo";
import { methodBarNote, methodBarRows } from "@/lib/result-view/model";
import { cn } from "@/lib/utils";

const fmt = (v: number) => (Number.isInteger(v) ? String(v) : v.toFixed(1));

/**
 * One compact row of bars: the same photos counted five ways, with the true count marked.
 * Every value comes from the scene's comparison.json (hashed in its manifest).
 */
export function MethodBar({ comparison, synthetic, sightings }: { comparison: Comparison; synthetic: boolean; sightings: number }) {
  const { rows, truePct } = methodBarRows(comparison);
  const note = methodBarNote(comparison, sightings);
  const markers = comparison.marker_photos ?? [];
  const noun = synthetic ? "True count" : "Hand count";
  return (
    <div data-testid="method-bar" className="border-t border-border pt-5 text-sm">
      <p className="font-medium">Same {comparison.n_photos} photos, counted five ways</p>
      <div className="relative mt-3 flex flex-col gap-1.5">
        {rows.map((r) => (
          <div key={r.key} data-testid={`method-${r.key}`} className="flex items-center gap-2">
            <span className={cn("w-[4.5rem] shrink-0 text-xs", r.key === "countonce" ? "font-semibold text-cobalt" : "text-muted-foreground")}>
              {r.label}
            </span>
            <div className="relative h-3 flex-1 rounded-full bg-muted">
              <div
                className={cn("h-3 rounded-full", r.key === "countonce" ? "bg-cobalt" : "bg-foreground/30")}
                style={{ width: `${r.pct}%` }}
              />
            </div>
            <span className="tabular w-10 shrink-0 text-right text-xs font-semibold">{fmt(r.value)}</span>
          </div>
        ))}
        {truePct !== null && (
          <div
            data-testid="method-true-marker"
            aria-hidden
            className="pointer-events-none absolute inset-y-0 border-l-2 border-dashed border-status-new"
            style={{ left: `calc(4.5rem + 0.5rem + (100% - 4.5rem - 0.5rem - 2.5rem - 0.5rem) * ${truePct / 100})` }}
          />
        )}
      </div>
      {truePct !== null && (
        <p className="mt-2 text-xs text-muted-foreground">
          <span className="font-semibold text-status-new">┆</span> {noun}: {comparison.hand_count}. Sum also counts
          detections that could not be placed in 3D; Tracking treats the photos as one ordered sequence.
        </p>
      )}
      {note && (
        <p data-testid="method-note" className="mt-1 text-xs text-muted-foreground">
          {note}
        </p>
      )}
      {markers.length > 0 && (
        <p data-testid="method-marker-note" className="mt-1 text-xs text-muted-foreground">
          {markers.length === 1 ? `Photo ${markers[0]! + 1} shows` : `Photos ${markers.map((m) => m + 1).join(", ")} show`} a
          calibration marker, not the tree; its detections are kept in every count above.
        </p>
      )}
    </div>
  );
}
