"use client";

import Link from "next/link";
import { useMemo } from "react";

import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { CERTAINTY_LABEL, sceneMap, suggestNextView, type Certainty } from "@/lib/result-view/live";
import type { Result } from "@/lib/schemas/result";

export const CERTAINTY_FILL: Record<Certainty, string> = {
  seen_once: "#d97706", // amber
  weak: "#ca8a04",
  solid: "#15803d",
};

/** Top-down map: objects coloured by how well they were observed, cameras, and the ghost camera for the next photo. */
export function SceneMapCard({ result }: { result: Result }) {
  const next = useMemo(() => suggestNextView(result), [result]);
  const map = useMemo(() => sceneMap(result, next), [result, next]);
  const counts = { seen_once: 0, weak: 0, solid: 0 } as Record<Certainty, number>;
  for (const o of map.objects) counts[o.certainty]++;
  if (!map.objects.length) return null;
  return (
    <Card aria-labelledby="map-heading" data-testid="scene-map" data-seen-once={counts.seen_once}>
      <h3 id="map-heading" className="font-semibold">
        How well each object was seen
      </h3>
      <div className="mt-3 flex flex-col gap-4 sm:flex-row">
        <svg viewBox="0 0 1 1" role="img" aria-label="Top-down map of the objects and camera positions" className="aspect-square w-full max-w-72 rounded-md border border-border bg-muted/40">
          {map.cameras.map((c) => (
            <rect key={c.view} x={c.x - 0.015} y={c.y - 0.015} width={0.03} height={0.03} fill="#64748b" data-testid={`map-camera-${c.view}`} />
          ))}
          {map.objects.map((o) => (
            <circle key={o.id} cx={o.x} cy={o.y} r={0.035} fill={CERTAINTY_FILL[o.certainty]} stroke="white" strokeWidth={0.008} data-testid={`map-object-${o.id}`} data-certainty={o.certainty}>
              <title>{`#${o.id + 1}: ${CERTAINTY_LABEL[o.certainty]}`}</title>
            </circle>
          ))}
          {map.ghost && (
            <g data-testid="ghost-camera" transform={`translate(${map.ghost.x} ${map.ghost.y}) rotate(${map.ghost.heading})`}>
              <path d="M0 0 L0.09 -0.04 L0.09 0.04 Z" fill="none" stroke="#2563eb" strokeWidth={0.012} strokeDasharray="0.03 0.02" />
              <circle r={0.025} fill="none" stroke="#2563eb" strokeWidth={0.012} strokeDasharray="0.03 0.02" />
            </g>
          )}
        </svg>
        <div className="flex flex-1 flex-col gap-3 text-sm">
          <ul className="flex flex-col gap-1" aria-label="Legend" data-testid="certainty-legend">
            {(Object.keys(CERTAINTY_LABEL) as Certainty[]).map((k) => (
              <li key={k} className="flex items-center gap-2">
                <span aria-hidden className="inline-block size-3 rounded-full" style={{ background: CERTAINTY_FILL[k] }} />
                {CERTAINTY_LABEL[k]} <span className="text-muted-foreground">({counts[k]})</span>
              </li>
            ))}
          </ul>
          {next ? (
            <div data-testid="next-view" className="rounded-md border border-dashed border-blue-600 p-3">
              <p className="font-medium">{next.instruction}</p>
              <p className="mt-1 text-muted-foreground">The dashed camera on the map is where to take it. That would firm up {next.helps.length || "the"} less certain object{next.helps.length === 1 ? "" : "s"}.</p>
              <Button asChild className="mt-2">
                <Link href="/new" data-testid="ghost-cta">
                  Take one more photo here
                </Link>
              </Button>
            </div>
          ) : (
            <p data-testid="no-next-view" className="text-muted-foreground">Every object was seen from several angles. No extra photo needed.</p>
          )}
        </div>
      </div>
    </Card>
  );
}
